// Package around answers "what happened around 07:26?": it gathers the job logs, Prometheus
// (DCGM GPU metrics, scrape-target health, the job's own training metrics), the kernel log
// and the process table for a window around a time, merges them into one timeline, and
// says what changed, why, and whether training recovered.
package around

import (
	"context"
	"fmt"
	"os"
	"sort"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/logs"
	"github.com/jadechip/gpudx/internal/prom"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/ui"
)

// DiscoverLogs, when set (by the job package), returns the log files of the job running on
// this node; used when no paths are given.
var DiscoverLogs func(ctx context.Context) []string

// Now is the current time; GPUDX_NOW (RFC3339) pins it, so a live investigation can be
// recorded on a node and replayed later with the same queries.
func Now() time.Time {
	if v := os.Getenv("GPUDX_NOW"); v != "" {
		if t, err := time.Parse(time.RFC3339, v); err == nil {
			return t
		}
	}
	return time.Now()
}

// Options for Investigate.
type Options struct {
	Time    string        // TIME as typed: 07:26, 07:26:40, "2026-11-20 07:26", RFC3339
	Window  time.Duration // ± around TIME (default 5m)
	Paths   []string      // log files, dirs, globs (empty: DiscoverLogs)
	PromURL string        // --prom ("" = $GPUDX_PROMETHEUS, else 127.0.0.1:9090)
	Metrics []string      // extra PromQL expressions
	Now     time.Time     // zero = time.Now() (tests pin it)
	NoProcs bool          // skip the process table (historical analysis, tests)
}

// Result is the structured outcome (also the JSON "data" of the timeline section).
type Result struct {
	At       time.Time    `json:"at"`
	From     time.Time    `json:"from"`
	To       time.Time    `json:"to"` // at+window, or now when that is earlier
	Now      time.Time    `json:"now"`
	UntilNow bool         `json:"until_now,omitempty"`
	DateFrom string       `json:"date_from,omitempty"`
	Events   []Event      `json:"timeline"`
	Logs     *LogFacts    `json:"logs,omitempty"`
	Metrics  *MetricFacts `json:"metrics,omitempty"`
}

// Investigate runs every probe and builds the report.
func Investigate(ctx context.Context, o Options) (*report.Doc, *Result, error) {
	if o.Window <= 0 {
		o.Window = 5 * time.Minute
	}
	now := o.Now
	if now.IsZero() {
		now = Now()
	}
	now = now.UTC().Truncate(time.Second)
	clock, err := ParseClock(o.Time)
	if err != nil {
		return nil, nil, err
	}
	paths := o.Paths
	if len(paths) == 0 && DiscoverLogs != nil {
		paths = DiscoverLogs(ctx)
	}
	var ls []*logs.Log
	if len(paths) > 0 {
		if ls, err = logs.Read(paths, nil); err != nil {
			return nil, nil, err
		}
	}
	var runs []*logs.Run
	if len(ls) > 0 {
		runs = logs.Analyze(ls).Runs
	}
	at, how := clock.Resolve(runs, now, o.Window)
	w := o.Window
	if at.After(now.Add(time.Minute)) {
		return nil, nil, fmt.Errorf("%s is in the future (now is %s UTC)", at.Format("2006-01-02 15:04:05"), now.Format("2006-01-02 15:04:05"))
	}
	// The window cannot reach past now: nothing has happened there yet.
	end, clamped := at.Add(w), false
	if now.Before(end) {
		end, clamped = now, true
	}
	res := &Result{At: at, From: at.Add(-w), To: end, Now: now, UntilNow: clamped, DateFrom: how}

	logSec := &report.Section{ID: "around-logs", Title: "Job logs"}
	metSec := &report.Section{ID: "around-metrics", Title: "Prometheus"}
	kerSec := &report.Section{ID: "around-kernel", Title: "Kernel log"}
	procSec := &report.Section{ID: "around-procs", Title: "Processes"}

	var events []Event
	if len(ls) > 0 {
		res.Logs = probeLogs(ls, at, w, end, now, logSec)
		events = append(events, res.Logs.Events...)
	} else {
		logSec.Skipped = "no job logs (pass log files: gpudx around " + o.Time + " LOG...)"
	}
	if c, err := prom.Discover(ctx, o.PromURL); err != nil {
		metSec.Skipped = err.Error()
	} else {
		focus, restart := at, time.Time{}
		if res.Logs != nil && res.Logs.Outage != nil {
			focus, restart = res.Logs.Outage.DropAt, res.Logs.Outage.RestartAt
		}
		res.Metrics = probeMetrics(ctx, c, at, focus, restart, res.From, end, clamped, focus != at, o.Metrics, metSec)
		events = append(events, res.Metrics.Events...)
	}
	events = append(events, probeKernel(ctx, res.From, end, kerSec)...)
	if o.NoProcs {
		procSec.Skipped = "not checked"
	} else {
		events = append(events, probeProcs(ctx, res.From, end, procSec)...)
	}
	refine(res)

	sort.SliceStable(events, func(i, j int) bool { return events[i].T.Before(events[j].T) })
	res.Events = events

	doc := report.New("What happened around " + o.Time + "?")
	doc.Command = "gpudx around " + o.Time
	doc.Subtitle = fmt.Sprintf("%s → %s UTC (±%s)", res.From.Format("2006-01-02 15:04:05"), res.To.Format("15:04:05"), ui.Dur(w))
	if clamped {
		doc.Subtitle = fmt.Sprintf("%s → now (%s) UTC (−%s, +%s)", res.From.Format("2006-01-02 15:04:05"), res.To.Format("15:04:05"), ui.Dur(w), ui.Dur(end.Sub(at)))
	}
	if how != "" {
		doc.Subtitle += " · " + how
	}
	main := &report.Section{ID: "around", Title: "Timeline", Data: res}
	answer(doc, main, res, o)
	main.AddTable(timelineTable(res, at, w))
	if clamped {
		main.Notes = append(main.Notes, fmt.Sprintf("the window ends now (%s): the %s after it have not happened yet", end.Format("15:04:05"), ui.Dur(at.Add(w).Sub(end))))
	}
	doc.Add(main, metSec, logSec, kerSec)
	if !o.NoProcs {
		doc.Add(procSec)
	}
	return doc, res, nil
}

// Sections is Investigate for `gpudx report`: the timeline (with the answer as findings and
// QA) followed by the per-source sections.
func Sections(ctx context.Context, o Options) []*report.Section {
	doc, _, err := Investigate(ctx, o)
	if err != nil {
		return []*report.Section{{ID: "around", Title: "Around " + o.Time, Skipped: err.Error()}}
	}
	doc.Sections[0].QA = doc.QA
	return doc.Sections
}

// refine uses Prometheus' every-step progress gauge to make "steps redone" exact.
func refine(res *Result) {
	if res.Logs == nil || res.Logs.Outage == nil || res.Metrics == nil || res.Metrics.PrevMax == nil {
		return
	}
	o, m := res.Logs.Outage, res.Metrics
	if m.PrevMaxCut.IsZero() || o.ResumeStep == nil {
		return
	}
	end := o.LogEnd
	if o.Recovered != nil {
		end = o.Recovered.T
	}
	if m.PrevMaxCut.Before(o.DropAt.Add(-time.Minute)) || m.PrevMaxCut.After(end.Add(time.Minute)) {
		return
	}
	if *m.PrevMax >= o.PrevMax {
		o.PrevMax, o.PrevExact = *m.PrevMax, true
		n := max(0, o.PrevMax-*o.ResumeStep)
		o.Redone = &n
	}
}

func hms(t time.Time) string { return t.Format("15:04:05") }

// answer writes the QA block and the headline findings.
func answer(doc *report.Doc, sec *report.Section, res *Result, opt Options) {
	var changed, why, recovered report.QA
	changed.Q, why.Q, recovered.Q = "What changed?", "Why?", "Recovered?"
	logRef := strings.Join(opt.Paths, " ")
	if logRef == "" {
		logRef = "LOG"
	}
	var o *Outage
	if res.Logs != nil {
		o = res.Logs.Outage
	}
	m := res.Metrics
	switch {
	case o != nil && o.Slowdown:
		changed.A, changed.Severity = fmt.Sprintf("throughput fell from %.1f to %.1f steps/s after %s", o.SlowFrom, o.SlowTo, hms(o.DropAt)), report.Warn
		why.A, why.Severity = "no error in the logs: a straggler rank, data loading, or a slower GPU/link (compare per-GPU util in the metrics panel)", report.Info
		recovered.A, recovered.Severity = "no: still slower at the end of the window", report.Warn
		sec.Add(report.Finding{Severity: report.Warn, Area: "job", Title: "Throughput " + changed.A,
			Next: []report.Step{{Text: "find the slow rank", Cmd: "gpudx logs search -p progress " + logRef}}})
	case o != nil:
		parts := []string{}
		culprit := shortCulprit(o.Culprit)
		switch {
		case culprit != "" && strings.Contains(o.Cause, "watchdog"):
			parts = append(parts, culprit)
			if strings.Contains(o.Cause, "watchdog fired") {
				parts = append(parts, "the NCCL watchdog fired"+o.Cause[strings.Index(o.Cause, "watchdog fired")+len("watchdog fired"):])
			}
		case o.Cause != "":
			parts = append(parts, trunc(o.Cause, 110))
		default:
			parts = append(parts, "no error logged")
		}
		// A stall: progress stopped and no restart followed (yet).
		stall := o.RestartAt.IsZero()
		if stall && m != nil {
			for _, gap := range m.TargetGaps {
				if gap.Focus {
					parts = append(parts, fmt.Sprintf("%s stopped answering at %s", gap.Who, hms(gap.Down)))
				}
			}
		}
		if !o.RestartAt.IsZero() {
			parts = append(parts, "torchrun restarted at "+hms(o.RestartAt))
		}
		switch {
		case !o.ResumeAt.IsZero() && o.ResumeStep != nil:
			parts = append(parts, fmt.Sprintf("training resumed from checkpoint step %d at %s", *o.ResumeStep, hms(o.ResumeAt)))
		case o.Recovered != nil && stall:
			parts = append(parts, fmt.Sprintf("steps resumed at %s after %s, no restart", hms(o.Recovered.T), durS(o.Down)))
		case o.Recovered != nil:
			parts = append(parts, fmt.Sprintf("steps advanced again at %s (step %d)", hms(o.Recovered.T), o.Recovered.Step))
		}
		lost := "~" + durS(o.Down) + " lost"
		if o.Redone != nil {
			if o.PrevExact {
				lost += fmt.Sprintf(", %s redone", plural(*o.Redone, "step"))
			} else {
				lost += fmt.Sprintf(", ≥%s redone", plural(*o.Redone, "step"))
			}
		}
		switch {
		case o.StillDown && o.Live:
			lost = fmt.Sprintf("still stalled now (%s), %s so far", hms(o.LogEnd), durS(o.Down))
		case o.StillDown:
			lost = "no recovery by the end of the log (" + hms(o.LogEnd) + ")"
		case stall:
			lost = "" // said above
		}
		if lost != "" {
			parts = append(parts, lost)
		}
		title := fmt.Sprintf("Throughput dropped to 0 at %s: %s", hms(o.DropAt), strings.Join(parts, "; "))
		if stall {
			title = fmt.Sprintf("Training stalled at %s: %s", hms(o.DropAt), strings.Join(parts, "; "))
		}
		f := report.Finding{Severity: report.Bad, Area: "job", Title: title}
		if o.CauseRef != "" {
			f.Evidence = append(f.Evidence, report.Evidence{Source: o.CauseRef, At: o.DropAt, Measured: trunc(o.Cause, 140)})
		}
		f.Evidence = append(f.Evidence, report.Evidence{Source: "step lines", At: o.LastGood.T, Measured: fmt.Sprintf("last step %d", o.LastGood.Step), Expected: "a step line every " + ui.Dur(o.Interval.Round(100*time.Millisecond))})
		if o.Redone != nil && o.PrevExact {
			f.Evidence = append(f.Evidence, report.Evidence{Source: "Prometheus *_last_step", Measured: fmt.Sprintf("step %d reached before the restart", o.PrevMax), Note: "every step, not just the logged ones"})
		}
		switch {
		case strings.Contains(o.Cause, "watchdog") || strings.Contains(o.Culprit, "Culprit"):
			f.Next = append(f.Next, report.Step{Text: "confirm the culprit and where it was stuck", Cmd: "gpudx hang " + logRef})
		case strings.Contains(o.Cause, "exited"):
			f.Next = append(f.Next, report.Step{Text: "read the failing rank's traceback", Cmd: "gpudx logs search -p errors " + logRef})
		}
		f.Next = append(f.Next, report.Step{Text: "check every restart resumed from the newest checkpoint", Cmd: "gpudx progress " + logRef})
		sec.Add(f)

		changed.A, changed.Severity = fmt.Sprintf("throughput dropped to 0 at %s (last step %d at %s)", hms(o.DropAt), o.LastGood.Step, hms(o.LastGood.T)), report.Bad
		if stall {
			changed.A = fmt.Sprintf("training stalled at %s (last step %d at %s; normally a step line every %s)", hms(o.DropAt), o.LastGood.Step, hms(o.LastGood.T), ui.Dur(o.Interval.Round(100*time.Millisecond)))
		}
		why.A, why.Severity = trunc(o.Cause, 120), report.Bad
		if o.Cause == "" {
			why.A, why.Severity = "unknown: nothing was logged as an error (see the metrics panel and kernel log)", report.Warn
		}
		if culprit != "" && strings.Contains(o.Cause, "watchdog") {
			why.A = trunc(culprit, 140)
		}
		switch {
		case o.StillDown && o.Live:
			recovered.A, recovered.Severity = fmt.Sprintf("not yet: still stalled now (%s), %s after it began; no step since %s", hms(o.LogEnd), durS(o.Down), hms(o.LastGood.T)), report.Bad
		case o.StillDown:
			recovered.A, recovered.Severity = "no: no step after "+hms(o.LastGood.T)+" by the end of the log", report.Bad
		case stall && o.Recovered != nil:
			recovered.A, recovered.Severity = fmt.Sprintf("yes: steps resumed at %s without a restart (stalled %s)", hms(o.Recovered.T), durS(o.Down)), report.OK
		case o.ResumeStep != nil:
			recovered.A = fmt.Sprintf("yes: resumed from step %d at %s, %s down", *o.ResumeStep, hms(o.ResumeAt), durS(o.Down))
			recovered.Severity = report.OK
		case o.Recovered != nil:
			recovered.A, recovered.Severity = fmt.Sprintf("yes: steps advancing again at %s", hms(o.Recovered.T)), report.OK
		}
		if o.HaveAfter && res.Logs.Before > 0 && res.Logs.BeforeN >= 2 && recovered.Severity == report.OK && !o.ResumeAt.IsZero() && o.ResumeAt.Before(res.At.Add(opt.Window/2)) {
			recovered.A += fmt.Sprintf("; %.1f steps/s after vs %.1f before", res.Logs.After, res.Logs.Before)
		}
	case res.Logs != nil && res.Logs.Covered && res.Logs.AfterN >= 2 && (res.Logs.BeforeN >= 2 || res.Logs.StartedAfter):
		rates := fmt.Sprintf("%.1f steps/s before, %.1f after", res.Logs.Before, res.Logs.After)
		if res.Logs.StartedAfter || res.Logs.BeforeN < 2 {
			rates = fmt.Sprintf("the job started at %s, after %s, and ran at %.1f steps/s", hms(res.Logs.Span[0]), hms(res.At), res.Logs.After)
		}
		changed.A, changed.Severity = "no drop in training: "+rates, report.OK
		why.A = "-"
		recovered.A = "nothing to recover from"
		if bad := firstBad(res.Events); bad != nil {
			changed.A += "; but " + lowerFirst(bad.What) + " at " + hms(bad.T)
			changed.Severity = report.Warn
		}
		sec.Add(report.Finding{Severity: changed.Severity, Area: "job", Title: "No throughput drop around " + hms(res.At) + ": " + changed.A[len("no drop in training: "):]})
	default:
		if m != nil && (m.rateDrop != "" || m.gpuDrop != nil || len(m.TargetGaps) > 0) {
			what := m.rateDrop
			if what == "" && m.gpuDrop != nil {
				what = m.gpuDropText
			}
			if what == "" {
				what = m.TargetGaps[0].Text
			}
			changed.A, changed.Severity = what, report.Warn
			why.A, why.Severity = "unknown without the job's logs: pass them (gpudx around "+opt.Time+" LOG)", report.Info
			recovered.A = "see the metrics panel"
			if rc := m.rateChange; rc != nil {
				noRestart := m.ResetAt.IsZero() || (!rc.Back.IsZero() && m.ResetAt.After(rc.Back))
				changed.A, changed.Severity = "training stalled: "+m.rateDrop, report.Bad
				switch {
				case rc.Back.IsZero() && res.UntilNow:
					recovered.A, recovered.Severity = "not yet: steps/s still ~0 now ("+hms(res.To)+")", report.Bad
				case rc.Back.IsZero():
					recovered.A, recovered.Severity = "no: steps/s still ~0 at "+hms(res.To), report.Bad
				case noRestart:
					recovered.A, recovered.Severity = "yes: steps resumed at "+hms(rc.Back)+" without a restart", report.OK
				default:
					recovered.A, recovered.Severity = "yes: steps resumed at "+hms(rc.Back)+" after a restart", report.OK
				}
				sec.Add(report.Finding{Severity: report.Bad, Area: "job", Title: "Training " + changed.A[len("training "):] + "; " + recovered.A})
			}
		} else {
			changed.A, changed.Severity = "nothing notable found", report.Info
			why.A, recovered.A = "-", "-"
		}
	}
	// Corroboration from Prometheus.
	if m != nil {
		if g := m.gpuDrop; g != nil {
			f := report.Finding{Severity: report.Info, Area: "metrics", Title: "DCGM: " + m.gpuDropText,
				Evidence: []report.Evidence{{Source: "Prometheus DCGM_FI_DEV_GPU_UTIL", At: g.firstAt, Measured: fmt.Sprintf("util %s → %s", fmtV(g.from, "%"), fmtV(g.toLo, "%")), Note: "Prometheus samples every few seconds, so times are ± one scrape"}}}
			if g.n == 1 && g.toLo < 10 && g.others != "" {
				// One GPU idle while the rest stay busy: the busy ones spin in NCCL kernels
				// waiting for it.
				f.Severity, f.Preliminary = report.Warn, true
				f.Title = fmt.Sprintf("%s went idle at %s while the other GPUs stayed busy: they spin in NCCL waiting for it, so its rank is the likely culprit", g.first, hms(g.firstAt))
				f.Detail = m.gpuDropText
			}
			sec.Add(f)
		}
		if g := m.powerDrop; g != nil && m.gpuDrop == nil && g.n > 1 {
			sec.Add(report.Finding{Severity: report.Info, Area: "metrics", Preliminary: true,
				Title:    fmt.Sprintf("GPU power fell to %s at %s while utilization stayed high: the GPUs are spinning in NCCL kernels waiting on a collective, not computing", fmtV(g.toHi, "W"), hms(g.firstAt)),
				Detail:   m.powerDropText + "\nNCCL busy-waits on the GPU, so util reads ~100% during a hang; power tells waiting from working",
				Evidence: []report.Evidence{{Source: "Prometheus DCGM_FI_DEV_POWER_USAGE, DCGM_FI_DEV_GPU_UTIL", At: g.firstAt}}})
		}
		for _, gap := range m.TargetGaps {
			if !gap.Focus {
				continue
			}
			sev := report.Warn
			if gap.Back.IsZero() {
				sev = report.Bad
			}
			sec.Add(report.Finding{Severity: sev, Area: "metrics", Title: gap.Text,
				Detail: "a metrics endpoint that stops answering belongs to a process that died, froze (SIGSTOP, stuck in the kernel) or restarted"})
		}
		if m.rateDrop != "" && o != nil {
			sec.Add(report.Finding{Severity: report.Info, Area: "metrics", Title: "Prometheus agrees: " + m.rateDrop})
		}
	}
	for _, e := range res.Events {
		if e.Source == "kernel" && e.Sev == report.Bad {
			sec.Add(report.Finding{Severity: report.Bad, Area: "health", Title: e.What + " at " + hms(e.T), Detail: e.Detail,
				Next: []report.Step{{Text: "look the Xid up and decide on reset/drain", Cmd: "gpudx health"}}})
		}
	}
	doc.QA = []report.QA{changed, why, recovered}
}

func firstChange(cs []string, label string) string {
	for _, c := range cs {
		if strings.Contains(c, " "+label+" ") {
			return c
		}
	}
	if len(cs) > 0 {
		return cs[0]
	}
	return ""
}

func firstBad(evs []Event) *Event {
	for i := range evs {
		if evs[i].Sev == report.Bad {
			return &evs[i]
		}
	}
	return nil
}

func plural(n int, w string) string {
	if n == 1 {
		return "1 " + w
	}
	return fmt.Sprintf("%d %ss", n, w)
}

// timelineTable merges every source's events, with the target time marked.
func timelineTable(res *Result, at time.Time, w time.Duration) *report.Table {
	t := report.NewTable("TIME", "SOURCE", "WHAT", "DETAIL")
	evs := res.Events
	const maxRows = 45
	if len(evs) > maxRows {
		// Keep the most severe, then the nearest to the target time.
		idx := make([]int, len(evs))
		for i := range idx {
			idx[i] = i
		}
		rank := func(s report.Severity) int {
			return map[report.Severity]int{report.Bad: 4, report.Warn: 3, report.OK: 2, report.Info: 1}[s]
		}
		sort.SliceStable(idx, func(a, b int) bool {
			ea, eb := evs[idx[a]], evs[idx[b]]
			if rank(ea.Sev) != rank(eb.Sev) {
				return rank(ea.Sev) > rank(eb.Sev)
			}
			return absDur(ea.T.Sub(at)) < absDur(eb.T.Sub(at))
		})
		keep := map[int]bool{}
		for _, i := range idx[:maxRows] {
			keep[i] = true
		}
		var kept []Event
		for i, e := range evs {
			if keep[i] {
				kept = append(kept, e)
			}
		}
		t.Caption = fmt.Sprintf("%d of %d events shown (most severe and nearest first); --json has them all", maxRows, len(evs))
		evs = kept
	}
	marked := false
	span := "window ±" + ui.Dur(w)
	if res.UntilNow {
		span = fmt.Sprintf("window −%s … now (%s)", ui.Dur(w), hms(res.To))
	}
	mark := func() {
		t.RowCells(report.C(report.Info, hms(at)), report.C(report.Info, "─────"), report.C(report.Info, "▶ the time you asked about"), report.C(report.Info, span))
		marked = true
	}
	for _, e := range evs {
		if !marked && !e.T.Before(at) {
			mark()
		}
		t.RowCells(report.C(report.None, hms(e.T)), report.C(report.None, e.Source), report.C(e.Sev, trunc(e.What, 60)), report.C(report.None, trunc(e.Detail, 90)))
	}
	if !marked {
		mark()
	}
	if t.Caption == "" {
		t.Caption = "log = job logs · torchrun = the launcher · dcgm/prom = Prometheus samples (every few seconds, so times are ± one scrape) · kernel · ps"
	}
	return t
}

func absDur(d time.Duration) time.Duration {
	if d < 0 {
		return -d
	}
	return d
}

// durS is a duration for findings: whole seconds under a minute ("6 s"), else compact.
func durS(d time.Duration) string {
	d = d.Round(time.Second)
	if d < time.Minute {
		return fmt.Sprintf("%d s", int(d.Seconds()))
	}
	return ui.Dur(d)
}

// shortCulprit trims the logs' culprit finding for a one-line answer.
func shortCulprit(c string) string {
	c = strings.TrimPrefix(c, "Culprit: ")
	if i := strings.Index(c, "; the ranks the watchdog fired on"); i > 0 {
		c = c[:i]
	}
	return c
}

// lowerFirst lowercases a title's first letter for use mid-sentence, unless the first word
// is an acronym ("FAULT", "NCCL", "GPU").
func lowerFirst(s string) string {
	w := s
	if i := strings.IndexAny(s, " ·:("); i > 0 {
		w = s[:i]
	}
	if len(w) > 1 && strings.ToUpper(w) == w {
		return s
	}
	r := []rune(s)
	if len(r) > 0 {
		r[0] = []rune(strings.ToLower(string(r[0])))[0]
	}
	return string(r)
}
