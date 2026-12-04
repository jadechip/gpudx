package around

import (
	"fmt"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/logs"
	"github.com/jadechip/gpudx/internal/progress"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/ui"
)

// Event is one row of the merged timeline.
type Event struct {
	T      time.Time       `json:"time"`
	Source string          `json:"source"` // log, torchrun, dcgm, prom, kernel, ps
	What   string          `json:"what"`
	Detail string          `json:"detail,omitempty"`
	Sev    report.Severity `json:"severity,omitempty"`
	Ref    string          `json:"ref,omitempty"` // file:line, metric
	order  int
}

// Outage is a stretch without training progress near the target time.
type Outage struct {
	LastGood   progress.Point  `json:"last_good"`              // last step before it
	DropAt     time.Time       `json:"drop_at"`                // when progress stopped (failure, or the step that never came)
	Cause      string          `json:"cause,omitempty"`        // "rank 2 exited with ValueError(...)"
	CauseRef   string          `json:"cause_ref,omitempty"`    // file:line
	Culprit    string          `json:"culprit,omitempty"`      // the logs' culprit finding, if any
	RestartAt  time.Time       `json:"restart_at,omitzero"`    // torchrun started new workers
	ResumeAt   time.Time       `json:"resume_at,omitzero"`     // "resumed from checkpoint" line
	ResumeStep *int            `json:"resume_step,omitempty"`  // checkpoint step resumed from
	Recovered  *progress.Point `json:"recovered,omitempty"`    // first step of steady progress after
	Down       time.Duration   `json:"down"`                   // DropAt → resume (or first step after)
	PrevMax    int             `json:"prev_max_step"`          // highest step before the restart
	PrevExact  bool            `json:"prev_max_exact"`         // from Prometheus (every step)
	Redone     *int            `json:"steps_redone,omitempty"` // PrevMax − ResumeStep
	Interval   time.Duration   `json:"normal_interval"`        // normal time between logged steps
	Slowdown   bool            `json:"slowdown,omitempty"`     // progress slowed rather than stopped
	SlowFrom   float64         `json:"slow_from,omitempty"`
	SlowTo     float64         `json:"slow_to,omitempty"`
	BeforeRate float64         `json:"steps_per_sec_before"`
	AfterRate  float64         `json:"steps_per_sec_after"`
	HaveAfter  bool            `json:"-"`
	StillDown  bool            `json:"still_down,omitempty"` // no recovery in the logs
	Live       bool            `json:"live,omitempty"`       // LogEnd is now: the log is still being written
	LogEnd     time.Time       `json:"-"`
}

// LogFacts is what the logs say about the window.
type LogFacts struct {
	Files   []string         `json:"files"`
	Run     *logs.Run        `json:"-"`
	Points  []progress.Point `json:"-"`
	Before  float64          `json:"steps_per_sec_before"`
	After   float64          `json:"steps_per_sec_after"`
	BeforeN int              `json:"steps_before"`
	AfterN  int              `json:"steps_after"`
	Outage  *Outage          `json:"outage,omitempty"`
	Events  []Event          `json:"-"`
	Covered bool             `json:"covered"` // the logs' time range overlaps the window
	Live    bool             `json:"live"`    // the log was written recently: silence until now counts
	// StartedAfter: the run began after the time asked about (no "before" to compare).
	StartedAfter bool         `json:"started_after"`
	Span         [2]time.Time `json:"span"`
}

var reNotable = regexp.MustCompile(`Traceback|\w+(?:Error|Exception)\b|exiting with error|exitcode|Watchdog caught|timed out|didn't (?:join|finish)|closing signal|SIG(?:TERM|KILL|ABRT|SEGV|STOP|BUS)|Restarting|restart|\battempt=\d|(?i:resum\w*.*checkpoint)|(?i:sav\w* .*checkpoint)|NCCL WARN|NVRM|Xid|(?i:out of memory)|FAILED|Root Cause|Heartbeat|heartbeat|\bFAULT\b|(?i:no checkpoint found)|Terminating|death signal`)
var reNotableSkip = regexp.MustCompile(`^frame #|^Exception raised from|NCCL INFO|Utils\.hpp|is deprecated|terminate called|^\s+what\(\)|To avoid data inconsistency|Some NCCL operations have failed|Stack trace of the failed collective`)

// liveFor is how recent a log's last line must be (relative to now) for silence after it
// to count as "no progress" rather than "the log ends here".
const liveFor = 30 * time.Minute

// probeLogs analyses the run that covers the window [at−w, end] (end is at+w, or now when
// that is earlier).
func probeLogs(ls []*logs.Log, at time.Time, w time.Duration, end, now time.Time, sec *report.Section) *LogFacts {
	from, to := at.Add(-w), end
	inc := logs.Analyze(ls)
	var run *logs.Run
	for _, r := range inc.Runs {
		if r.End.Before(from) || r.Start.After(to) {
			continue
		}
		if run == nil || len(r.Steps) > len(run.Steps) {
			run = r
		}
	}
	f := &LogFacts{}
	for _, l := range ls {
		f.Files = append(f.Files, l.Name)
		sec.Source(l.Name)
	}
	if run == nil {
		var spans []string
		for _, r := range inc.Runs {
			if !r.Start.IsZero() {
				spans = append(spans, r.Start.Format("2006-01-02 15:04:05")+" → "+r.End.Format("15:04:05"))
			}
		}
		sec.Skipped = fmt.Sprintf("the logs do not cover %s ± %s (they span %s)", at.Format("15:04:05"), ui.Dur(w), strings.Join(spans, ", "))
		if len(spans) == 0 {
			sec.Skipped = "no timestamped lines in the logs"
		}
		return f
	}
	f.Run, f.Covered, f.Span = run, true, [2]time.Time{run.Start, run.End}
	f.Points = progress.Points(run)
	interval := normalInterval(f.Points)
	// A live log's silence runs until now; an old log simply ends.
	gapEnd := run.End
	if age := now.Sub(run.End); age >= -time.Minute && age < liveFor && now.After(run.End) {
		gapEnd, f.Live = now, true
	}

	// Timeline events from the logs' incident analysis.
	for _, e := range run.Events {
		if e.Time.Before(from) || e.Time.After(to) || e.Kind == logs.KindTransport || e.Kind == logs.KindCommUp || e.Kind == logs.KindStack || e.Kind == logs.KindLastStep {
			continue
		}
		src := "log"
		if e.Agent {
			src = "torchrun"
		}
		what := e.Title
		if len(e.Ranks) > 0 && !(run.World > 0 && len(e.Ranks) == run.World && run.World > 1) {
			what += " · " + rankText(e.Ranks)
		} else if len(e.Ranks) > 1 {
			what += " · all ranks"
		}
		sev := report.FromLevel(e.Level)
		if e.Kind == logs.KindRestart {
			sev = report.Warn
		}
		f.Events = append(f.Events, Event{T: e.Time, Source: src, What: what, Detail: e.Detail, Sev: sev, Ref: fmt.Sprintf("%s:%d", e.File, e.Line)})
	}

	// Throughput before and after the target time.
	// Only compare periods when the run existed.
	f.Before, f.BeforeN = rate(f.Points, later(from, run.Start), at)
	f.After, f.AfterN = rate(f.Points, later(at, run.Start), earlier(to, gapEnd))
	f.StartedAfter = run.Start.After(at)
	f.Outage = findOutage(run, f.Points, at, w, interval, gapEnd)
	if o := f.Outage; o != nil {
		o.Live = f.Live
		o.BeforeRate, o.AfterRate, o.HaveAfter = f.Before, f.After, f.AfterN > 0
		if !o.LastGood.T.Before(from) {
			f.Events = append(f.Events, Event{T: o.LastGood.T, Source: "log", What: "Last step before the drop", Detail: fmt.Sprintf("step %d (normally a logged step every %s)", o.LastGood.Step, ui.Dur(interval.Round(100*time.Millisecond))), Sev: report.Info})
		}
		if p := o.Recovered; p != nil && !p.T.After(to) {
			f.Events = append(f.Events, Event{T: p.T, Source: "log", What: "Steps advancing again", Detail: fmt.Sprintf("step %d", p.Step), Sev: report.OK})
		}
	}
	addLogSection(sec, f, at, w, interval)
	return f
}

func rankText(rs []int) string {
	if len(rs) == 1 {
		return fmt.Sprintf("rank %d", rs[0])
	}
	return "ranks " + ui.Ranks(rs)
}

func normalInterval(pts []progress.Point) time.Duration {
	var ds []time.Duration
	for i := 1; i < len(pts); i++ {
		if pts[i].Attempt == pts[i-1].Attempt && pts[i].Step > pts[i-1].Step {
			ds = append(ds, pts[i].T.Sub(pts[i-1].T))
		}
	}
	if len(ds) == 0 {
		return 0
	}
	sort.Slice(ds, func(i, j int) bool { return ds[i] < ds[j] })
	return ds[len(ds)/2]
}

// rate is the effective steps/s in [a, b): new steps (not redone ones) over the whole
// duration, so an outage inside the range lowers it.
func rate(pts []progress.Point, a, b time.Time) (float64, int) {
	if !b.After(a) {
		return 0, 0
	}
	var in []progress.Point
	for _, p := range pts {
		if !p.T.Before(a) && p.T.Before(b) {
			in = append(in, p)
		}
	}
	if len(in) < 2 {
		return 0, len(in)
	}
	hi := in[0].Step
	gained := 0
	for _, p := range in[1:] {
		if p.Step > hi {
			gained += p.Step - hi
			hi = p.Step
		}
	}
	// The whole range counts (an outage inside it lowers the rate), less up to one normal
	// interval of slack at the edges, where steps were made but not yet logged.
	span := in[len(in)-1].T.Sub(in[0].T)
	d := max(span, b.Sub(a)-normalInterval(in))
	if d <= 0 {
		return 0, len(in)
	}
	return float64(gained) / d.Seconds(), len(in)
}

// findOutage finds the stretch without progress nearest to at.
func findOutage(run *logs.Run, pts []progress.Point, at time.Time, w time.Duration, interval time.Duration, gapEnd time.Time) *Outage {
	if len(pts) == 0 || interval <= 0 {
		return nil
	}
	from, to := at.Add(-w), at.Add(w)
	normal := func(i int) bool { // pts[i] → pts[i+1] is ordinary progress
		a, b := pts[i], pts[i+1]
		return a.Attempt == b.Attempt && b.Step > a.Step && b.T.Sub(a.T) <= interval*5/2
	}
	best, bestDist := -1, time.Duration(1<<62)
	for i := range pts {
		if pts[i].T.After(to) {
			break
		}
		disrupted := false
		var end time.Time
		if i+1 < len(pts) {
			disrupted = !normal(i)
			end = pts[i+1].T
		} else {
			end = gapEnd
			disrupted = end.Sub(pts[i].T) > 3*interval
		}
		if !disrupted || end.Before(from) {
			continue
		}
		d := time.Duration(0)
		switch {
		case at.Before(pts[i].T):
			d = pts[i].T.Sub(at)
		case at.After(end):
			d = at.Sub(end)
		}
		if d < bestDist {
			best, bestDist = i, d
		}
	}
	if best < 0 {
		return slowdown(pts, at, w, interval)
	}
	o := &Outage{LastGood: pts[best], Interval: interval, LogEnd: gapEnd, PrevMax: pts[best].Step}
	// Recovery: the first step followed by ordinary progress (or the new attempt's only step).
	k := -1
	for j := best + 1; j < len(pts); j++ {
		if (j+1 < len(pts) && normal(j)) || (j == len(pts)-1 && pts[j].Attempt != pts[best].Attempt) {
			k = j
			break
		}
	}
	// The highest step the failing attempt reached (it may log one more after an abort).
	for j := best + 1; j < len(pts) && (k < 0 || j < k); j++ {
		if pts[j].Attempt == pts[best].Attempt && pts[j].Step > o.PrevMax {
			o.PrevMax = pts[j].Step
		}
	}
	end := gapEnd
	if k >= 0 {
		p := pts[k]
		o.Recovered = &p
		end = p.T
	} else {
		o.StillDown = true
	}
	// Why: the first failure after the last good step.
	for _, e := range run.Raw {
		if e.Time.IsZero() || e.Kind == logs.KindLastStep {
			continue
		}
		t := e.Time
		if e.Kind == logs.KindTimeout && e.DurMS > 0 {
			t = e.Time.Add(-time.Duration(e.DurMS) * time.Millisecond)
		}
		if e.Time.Before(o.LastGood.T) || e.Time.After(end) {
			continue
		}
		switch {
		case e.Level == ui.Bad && o.Cause == "":
			o.Cause, o.CauseRef = causeText(&e), fmt.Sprintf("%s:%d", e.File, e.Line)
			o.DropAt = later(t, o.LastGood.T)
			// An error logged long after the last step (a stall detector, a health check) reports
			// the stall: progress stopped when the next step was due, not when it was noticed.
			if interval > 0 && o.DropAt.Sub(o.LastGood.T) > 3*interval {
				o.DropAt = o.LastGood.T.Add(interval)
			}
		case e.Kind == logs.KindRestart && o.RestartAt.IsZero():
			o.RestartAt = e.Time
		case e.Kind == logs.KindResume && o.ResumeAt.IsZero() && e.Step != nil && !o.RestartAt.IsZero():
			o.ResumeAt = e.Time
			s := *e.Step
			o.ResumeStep = &s
		}
	}
	if o.DropAt.IsZero() {
		o.DropAt = o.LastGood.T.Add(interval)
	}
	for _, f := range run.Findings {
		if strings.HasPrefix(f.Text, "Culprit:") || strings.HasPrefix(f.Text, "Collective mismatch") || strings.HasPrefix(f.Text, "Likely culprits") {
			o.Culprit = f.Text
			break
		}
	}
	switch {
	case !o.ResumeAt.IsZero():
		o.Down = o.ResumeAt.Sub(o.DropAt)
	case o.Recovered != nil:
		o.Down = o.Recovered.T.Sub(o.DropAt)
	default:
		o.Down = gapEnd.Sub(o.DropAt)
	}
	if o.ResumeStep != nil {
		n := max(0, o.PrevMax-*o.ResumeStep)
		o.Redone = &n
	}
	return o
}

// slowdown: no stop, but steps/s after at is well below before.
func slowdown(pts []progress.Point, at time.Time, w time.Duration, interval time.Duration) *Outage {
	before, nb := rate(pts, at.Add(-w), at)
	after, na := rate(pts, at, at.Add(w))
	if nb < 3 || na < 3 || before <= 0 || after >= 0.6*before {
		return nil
	}
	// The first interval more than twice the normal one, near at.
	var lastGood progress.Point
	for i := 1; i < len(pts); i++ {
		if pts[i].T.Before(at.Add(-w)) {
			continue
		}
		if pts[i].T.Sub(pts[i-1].T) > 2*interval {
			lastGood = pts[i-1]
			break
		}
	}
	if lastGood.T.IsZero() {
		return nil
	}
	return &Outage{LastGood: lastGood, DropAt: lastGood.T, Interval: interval, Slowdown: true, SlowFrom: before, SlowTo: after, PrevMax: lastGood.Step}
}

func causeText(e *logs.Event) string {
	who := ""
	if e.Rank >= 0 {
		who = fmt.Sprintf("rank %d ", e.Rank)
	}
	switch e.Kind {
	case logs.KindException:
		return who + "exited with " + e.Detail
	case logs.KindExit:
		return who + "process exited (" + strings.TrimPrefix(e.Detail, "torchrun saw it exit: ") + ")"
	case logs.KindTimeout:
		return fmt.Sprintf("collective #%d stopped completing; the NCCL watchdog fired at %s after %s", e.Seq, e.Time.Format("15:04:05"), ui.Dur(time.Duration(e.DurMS)*time.Millisecond))
	case logs.KindOOM:
		return who + "ran out of memory: " + e.Detail
	case logs.KindHeartbeat:
		return who + "was killed by the heartbeat monitor"
	case logs.KindXid:
		return who + e.Title + " " + e.Detail
	case logs.KindFault:
		return who + "logged FAULT " + e.Detail
	case logs.KindDesync:
		return e.Title + ": " + who + e.Detail
	}
	return strings.TrimSpace(who + e.Title + ": " + e.Detail)
}

// addLogSection fills the logs section: throughput and notable raw lines.
func addLogSection(sec *report.Section, f *LogFacts, at time.Time, w time.Duration, interval time.Duration) {
	run := f.Run
	sec.Summary = fmt.Sprintf("%s → %s", run.Start.Format("15:04:05"), run.End.Format("15:04:05"))
	if f.BeforeN > 0 || f.AfterN > 0 {
		t := report.NewTable("", "BEFORE "+at.Format("15:04:05"), "AFTER")
		t.Title = "Training throughput (from step lines)"
		b, a := fmt.Sprintf("%.1f steps/s", f.Before), fmt.Sprintf("%.1f steps/s", f.After)
		if f.BeforeN < 2 {
			b = "-"
		}
		if f.AfterN < 2 {
			a = "-"
		}
		as := report.None
		if f.Before > 0 && f.After < 0.6*f.Before {
			as = report.Warn
		}
		t.RowCells(report.C(report.None, "rate"), report.C(report.None, b), report.C(as, a))
		t.Row("step lines", fmt.Sprintf("%d", f.BeforeN), fmt.Sprintf("%d", f.AfterN))
		t.AlignRight = []int{1, 2}
		sec.AddTable(t)
		if interval > 0 {
			sec.Notes = append(sec.Notes, fmt.Sprintf("a step line every %s normally; rates count new steps only (redone steps after a restart are not progress)", ui.Dur(interval.Round(100*time.Millisecond))))
		}
	}
	// Notable raw lines, deduplicated across ranks.
	evLines := map[string]bool{}
	for _, e := range run.Raw {
		evLines[fmt.Sprintf("%s:%d", e.File, e.Line)] = true
	}
	type row struct {
		t     time.Time
		ref   string
		text  string
		ranks []int
	}
	var rows []row
	idx := map[string]int{}
	from, to := at.Add(-w), at.Add(w)
	for _, d := range run.Detected {
		for i := range d.Log.Lines {
			ln := &d.Log.Lines[i]
			if ln.Time.Before(from) || ln.Time.After(to) {
				continue
			}
			if !reNotable.MatchString(ln.Raw) || reNotableSkip.MatchString(ln.Msg) || reNotableSkip.MatchString(ln.Raw) {
				continue
			}
			key := normalizeLine(ln.Msg)
			if j, ok := idx[key]; ok {
				if ln.Rank >= 0 && !containsInt(rows[j].ranks, ln.Rank) {
					rows[j].ranks = append(rows[j].ranks, ln.Rank)
				}
				continue
			}
			idx[key] = len(rows)
			r := row{t: ln.Time, ref: fmt.Sprintf("%s:%d", ln.File, ln.No), text: strings.TrimSpace(ln.Msg)}
			if ln.Rank >= 0 {
				r.ranks = []int{ln.Rank}
			}
			rows = append(rows, r)
		}
	}
	sort.SliceStable(rows, func(i, j int) bool { return rows[i].t.Before(rows[j].t) })
	if len(rows) > 0 {
		t := report.NewTable("TIME", "RANK", "LINE", "WHERE")
		t.Title = "Notable log lines"
		shown := rows
		if len(shown) > 16 {
			shown = shown[:16]
		}
		for _, r := range shown {
			rk := "-"
			if len(r.ranks) > 0 {
				sort.Ints(r.ranks)
				rk = ui.Ranks(r.ranks)
			}
			t.Row(r.t.Format("15:04:05"), rk, trunc(r.text, 110), r.ref)
		}
		if len(rows) > len(shown) {
			t.Caption = fmt.Sprintf("%d more; see them with: gpudx logs search -p errors -p restarts LOGS", len(rows)-len(shown))
		}
		sec.AddTable(t)
	}
}

var reNorm = regexp.MustCompile(`\[[Rr]ank ?\d+\]:?|\bRank \d+\b|GPU-[0-9a-f-]+|0x[0-9a-f]+|\b\d{3,}\b|\b\d+(?:\.\d+)? ?ms\b`)

func normalizeLine(s string) string { return reNorm.ReplaceAllString(s, "#") }

func containsInt(s []int, x int) bool {
	for _, v := range s {
		if v == x {
			return true
		}
	}
	return false
}

func trunc(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n-1]) + "…"
}

func later(a, b time.Time) time.Time {
	if a.After(b) {
		return a
	}
	return b
}

func earlier(a, b time.Time) time.Time {
	if a.Before(b) {
		return a
	}
	return b
}
