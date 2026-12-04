// Package progress answers "is training progressing? did it restart, why, and from which
// checkpoint?" from job logs (step lines, torchrun restarts, resume lines), optional
// checkpoint files (--ckpt) and optional Prometheus progress metrics.
//
// Library use (gpudx report, gpudx around):
//
//	sec := progress.Probe(ctx, paths)            // a report.Section
//	rep := progress.Analyze(ctx, ls, progress.Options{})
//	pts := progress.Points(run)                  // one point per logged step
package progress

import (
	"context"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/logs"
	"github.com/jadechip/gpudx/internal/prom"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/ui"
)

// DiscoverLogs, when set (by the job package), returns the log files of the job running on
// this node. It is used when no paths are given.
var DiscoverLogs func(ctx context.Context) []string

// LiveJob, when set (by main), returns the log files of job pick on this node (0 = the
// first; else its number as gpudx job lists them, or a launcher or rank PID) and notes
// that say which job it is when several run here. gpudx progress prefers it to
// DiscoverLogs.
var LiveJob func(ctx context.Context, pick int) (paths, notes []string, err error)

// Options tune Analyze.
type Options struct {
	Now     time.Time    // reference "now" (zero = time.Now()); tests pin it
	CkptDir string       // --ckpt: directory with checkpoint files
	Prom    *prom.Client // Prometheus for extra evidence (nil = none)
}

// Point is one logged training step, merged across ranks.
type Point struct {
	T       time.Time     `json:"time"`
	Step    int           `json:"step"`
	Attempt int           `json:"attempt"`
	Ranks   int           `json:"ranks"`               // ranks that logged it
	Dur     time.Duration `json:"step_time,omitempty"` // median step time the ranks reported
	// Estimated: the step line has no timestamp; T is when it appeared (the next
	// timestamped line, or the log's last write). Not used for rates or cadence.
	Estimated bool `json:"estimated,omitempty"`
}

// Checkpoint is one checkpoint known to exist.
type Checkpoint struct {
	Step   int       `json:"step"`
	At     time.Time `json:"at,omitzero"` // when it was written (zero = unknown)
	Source string    `json:"source"`      // "job.log:123", a file path, or a metric name
}

// Attempt is one incarnation of the worker gang.
type Attempt struct {
	N           int             `json:"attempt"`
	Start       time.Time       `json:"start,omitzero"`
	End         time.Time       `json:"end,omitzero"`
	Resumed     *int            `json:"resumed_from,omitempty"` // checkpoint step (0 = fresh start)
	ResumedAt   time.Time       `json:"resumed_at,omitzero"`
	First       *Point          `json:"first_step,omitempty"`
	Last        *Point          `json:"last_step,omitempty"`
	StepsPerSec float64         `json:"steps_per_sec,omitempty"`
	StepTime    time.Duration   `json:"step_time,omitempty"`    // median step time the log reports
	Interval    time.Duration   `json:"log_interval,omitempty"` // median time between logged steps
	LogEvery    int             `json:"log_every,omitempty"`    // median steps between logged steps
	Ended       string          `json:"ended"`
	EndSev      report.Severity `json:"ended_severity"`
	FailedAt    time.Time       `json:"failed_at,omitzero"` // first sign of failure
	FailWhy     string          `json:"fail_why,omitempty"`
	RestartWhy  string          `json:"restart_why,omitempty"` // for attempts ≥1: why the previous one ended
	Expected    *Checkpoint     `json:"expected_checkpoint,omitempty"`
	PrevMax     *int            `json:"prev_max_step,omitempty"`  // highest step reached before this restart
	PrevExact   bool            `json:"prev_max_exact,omitempty"` // PrevMax from Prometheus (every step), not just logged steps
	Redone      *int            `json:"steps_redone,omitempty"`
}

// Report is the progress analysis of one run.
type Report struct {
	Files       []string        `json:"files"`
	Start       time.Time       `json:"start,omitzero"`
	End         time.Time       `json:"end,omitzero"` // last timestamp in the logs
	Now         time.Time       `json:"now"`
	Live        bool            `json:"live"`
	Attempts    []Attempt       `json:"attempts"`
	Checkpoints []Checkpoint    `json:"checkpoints,omitempty"`
	Verdict     string          `json:"verdict"` // progressing | stalled | slowed | finished | failed | unknown
	VerdictSev  report.Severity `json:"verdict_severity"`
	VerdictText string          `json:"verdict_text"`
	Baseline    time.Duration   `json:"normal_log_interval,omitempty"`
	Prom        *PromEvidence   `json:"prometheus,omitempty"`
	OtherRuns   int             `json:"other_runs,omitempty"`
	CkptNote    string          `json:"checkpoint_note,omitempty"`
	Points      []Point         `json:"-"`
	Run         *logs.Run       `json:"-"`
	Logs        []*logs.Log     `json:"-"`
}

// Points merges a run's per-rank step lines into one series: one point per (attempt, step),
// at the time the first rank logged it, in time order.
func Points(run *logs.Run) []Point {
	type key struct{ att, step int }
	idx := map[key]int{}
	var pts []Point
	durs := map[key][]time.Duration{}
	for _, s := range run.Steps {
		if s.Time.IsZero() {
			continue
		}
		k := key{s.Attempt, s.Step}
		if i, ok := idx[k]; ok {
			p := &pts[i]
			p.Ranks++
			if s.Time.Before(p.T) || (p.Estimated && !s.Estimated) {
				p.T, p.Estimated = s.Time, s.Estimated
			}
		} else {
			idx[k] = len(pts)
			pts = append(pts, Point{T: s.Time, Step: s.Step, Attempt: s.Attempt, Ranks: 1, Estimated: s.Estimated})
		}
		if s.Dur > 0 {
			durs[k] = append(durs[k], s.Dur)
		}
	}
	for k, ds := range durs {
		pts[idx[k]].Dur = medianDur(ds)
	}
	sort.SliceStable(pts, func(i, j int) bool {
		if pts[i].Attempt != pts[j].Attempt {
			return pts[i].Attempt < pts[j].Attempt
		}
		if !pts[i].T.Equal(pts[j].T) {
			return pts[i].T.Before(pts[j].T)
		}
		return pts[i].Step < pts[j].Step
	})
	return pts
}

// PickRun chooses the run to report on: the latest one with step lines (else the latest).
func PickRun(inc *logs.Incident) *logs.Run {
	var best *logs.Run
	for _, r := range inc.Runs {
		if len(r.Steps) > 0 && (best == nil || len(best.Steps) == 0 || r.Start.After(best.Start)) {
			best = r
		} else if best == nil {
			best = r
		}
	}
	return best
}

// Analyze reads the latest run in ls and summarises its progress.
func Analyze(ctx context.Context, ls []*logs.Log, o Options) *Report {
	now := o.Now
	if now.IsZero() {
		now = time.Now()
		if v := os.Getenv("GPUDX_NOW"); v != "" { // pinned "now" for record/replay
			if t, err := time.Parse(time.RFC3339, v); err == nil {
				now = t
			}
		}
	}
	now = now.UTC()
	inc := logs.Analyze(ls)
	rep := &Report{Now: now, Logs: ls}
	run := PickRun(inc)
	if run == nil {
		rep.Verdict, rep.VerdictSev, rep.VerdictText = "unknown", report.Info, "no log lines with timestamps"
		if o.Prom != nil { // metrics only: judge the live job by its step gauge
			rep.Live, rep.Start, rep.End = true, now.Add(-time.Hour), now
			rep.Prom = promEvidence(ctx, o.Prom, rep)
			promVerdict(rep)
		}
		return rep
	}
	for _, r := range inc.Runs { // runs with steps: not an empty stderr.log next to the stdout.log
		if r != run && len(r.Steps) > 0 {
			rep.OtherRuns++
		}
	}
	rep.Run, rep.Files, rep.Start, rep.End = run, run.Files, run.Start, run.End
	rep.Points = Points(run)
	rep.Attempts = attemptStats(run, rep.Points)
	rep.Baseline = baseline(rep.Points)
	rep.Checkpoints = logCheckpoints(run)
	if o.CkptDir != "" {
		cks, err := DirCheckpoints(o.CkptDir)
		if err != nil {
			rep.CkptNote = "--ckpt " + o.CkptDir + ": " + err.Error()
		}
		rep.Checkpoints = append(rep.Checkpoints, cks...)
	}
	rep.Live = isLive(run, rep, now)
	if o.Prom != nil {
		rep.Prom = promEvidence(ctx, o.Prom, rep)
		rep.Checkpoints = append(rep.Checkpoints, rep.Prom.Checkpoints...)
	}
	sort.SliceStable(rep.Checkpoints, func(i, j int) bool { return rep.Checkpoints[i].Step < rep.Checkpoints[j].Step })
	checkResumes(rep)
	verdict(rep)
	return rep
}

func medianDur(ds []time.Duration) time.Duration {
	if len(ds) == 0 {
		return 0
	}
	s := append([]time.Duration(nil), ds...)
	sort.Slice(s, func(i, j int) bool { return s[i] < s[j] })
	return s[len(s)/2]
}

func medianInt(xs []int) int {
	if len(xs) == 0 {
		return 0
	}
	s := append([]int(nil), xs...)
	sort.Ints(s)
	return s[len(s)/2]
}

// intervals returns the time and step differences between consecutive points of one attempt.
func intervals(pts []Point) ([]time.Duration, []int) {
	var ds []time.Duration
	var ss []int
	for i := 1; i < len(pts); i++ {
		if pts[i].Attempt != pts[i-1].Attempt || pts[i].Estimated || pts[i-1].Estimated {
			continue
		}
		ds = append(ds, pts[i].T.Sub(pts[i-1].T))
		ss = append(ss, pts[i].Step-pts[i-1].Step)
	}
	return ds, ss
}

// baseline is the normal time between logged steps across the whole run.
func baseline(pts []Point) time.Duration {
	ds, _ := intervals(pts)
	return medianDur(ds)
}

func attemptStats(run *logs.Run, pts []Point) []Attempt {
	out := make([]Attempt, len(run.Attempts))
	for i, la := range run.Attempts {
		a := &out[i]
		a.N, a.Start, a.End = la.N, la.Start, la.End
		if la.Resume != nil {
			v := *la.Resume
			a.Resumed = &v
		}
		a.Ended, a.EndSev = la.Outcome, report.FromLevel(la.Level)
		var mine []Point
		for _, p := range pts {
			if p.Attempt == la.N {
				mine = append(mine, p)
			}
		}
		if len(mine) > 0 {
			f, l := mine[0], mine[len(mine)-1]
			a.First, a.Last = &f, &l
			var exact []Point
			for _, p := range mine {
				if !p.Estimated {
					exact = append(exact, p)
				}
			}
			if len(exact) >= 2 {
				ef, el := exact[0], exact[len(exact)-1]
				if d := el.T.Sub(ef.T); d > 0 && el.Step > ef.Step {
					a.StepsPerSec = float64(el.Step-ef.Step) / d.Seconds()
				}
			}
			ds, ss := intervals(mine)
			a.Interval, a.LogEvery = medianDur(ds), medianInt(ss)
			if a.Interval > 0 && a.LogEvery > 0 { // the typical pace, not dragged down by a hang
				a.StepsPerSec = float64(a.LogEvery) / a.Interval.Seconds()
			}
			var durs []time.Duration
			for _, p := range mine {
				if p.Dur > 0 {
					durs = append(durs, p.Dur)
				}
			}
			a.StepTime = medianDur(durs)
		}
	}
	for _, e := range run.Raw {
		if e.Attempt >= len(out) {
			continue
		}
		a := &out[e.Attempt]
		switch {
		case e.Kind == logs.KindResume && a.ResumedAt.IsZero():
			a.ResumedAt = e.Time
		case e.Level == ui.Bad && e.Kind != logs.KindLastStep && a.FailedAt.IsZero() && !e.Time.IsZero():
			a.FailedAt = e.Time
			a.FailWhy = e.Title
			if e.Detail != "" {
				a.FailWhy += ": " + e.Detail
			}
		}
	}
	// A hang: the failure began when the stuck collective started, not when the watchdog fired.
	for _, e := range run.Raw {
		if e.Kind == logs.KindTimeout && e.Attempt < len(out) && e.DurMS > 0 {
			began := e.Time.Add(-time.Duration(e.DurMS) * time.Millisecond)
			if a := &out[e.Attempt]; began.Before(a.FailedAt) {
				a.FailedAt = began
				a.FailWhy = fmt.Sprintf("collective #%d began then and never finished (the NCCL watchdog fired at %s)", e.Seq, e.Time.Format("15:04:05"))
			}
		}
	}
	if run.Culprit != nil {
		for i := range out {
			if out[i].EndSev == report.Bad && strings.Contains(out[i].Ended, "watchdog") {
				out[i].Ended += fmt.Sprintf("; culprit rank %d", *run.Culprit)
				break
			}
		}
	}
	for i := 1; i < len(out); i++ {
		out[i].RestartWhy = out[i-1].Ended
		for _, e := range run.Raw {
			if e.Kind == logs.KindRestart && e.Attempt == out[i].N {
				if j := strings.Index(e.Detail, "("); j >= 0 {
					out[i].RestartWhy += " " + e.Detail[j:] // "(2/3 attempts left)"
				}
			}
		}
	}
	return out
}

var (
	reCkptSave = regexp.MustCompile(`(?i)\b(?:sav(?:e|ed|ing)|wr(?:ote|ite|iting|itten)|stor(?:ed|ing)|dump(?:ed|ing))\b.{0,80}\bcheckpoint|\bcheckpoint\b.{0,80}\b(?:saved|written|stored|dumped)\b`)
	reCkptStep = regexp.MustCompile(`(?i)\b(?:global_step|step|iter(?:ation)?)[ =:_-]*0*(\d+)\b`)
	reCkptFile = regexp.MustCompile(`(?i)(?:global_step|step|iter(?:ation)?|ckpt|checkpoint)[-_=]?0*(\d+)`)
	reNoSave   = regexp.MustCompile(`(?i)\b(?:resum|load|restor|no checkpoint|fail)`)
)

// logCheckpoints finds "saved checkpoint ... step N" lines.
func logCheckpoints(run *logs.Run) []Checkpoint {
	var out []Checkpoint
	seen := map[int]bool{}
	for _, d := range run.Detected {
		for i := range d.Log.Lines {
			ln := &d.Log.Lines[i]
			if !strings.Contains(strings.ToLower(ln.Msg), "checkpoint") || !reCkptSave.MatchString(ln.Msg) || reNoSave.MatchString(ln.Msg) {
				continue
			}
			m := reCkptStep.FindStringSubmatch(ln.Msg)
			if m == nil {
				continue
			}
			step, _ := strconv.Atoi(m[1])
			if seen[step] {
				continue
			}
			seen[step] = true
			out = append(out, Checkpoint{Step: step, At: ln.Time, Source: fmt.Sprintf("%s:%d", ln.File, ln.No)})
		}
	}
	return out
}

// DirCheckpoints lists checkpoint files under dir whose names carry a step number
// (step-00001500.pt, checkpoint-1500/, global_step1500), one per step with the newest
// modification time (with per-rank copies, the time the last copy was written).
func DirCheckpoints(dir string) ([]Checkpoint, error) {
	if _, err := os.Stat(dir); err != nil {
		return nil, err
	}
	by := map[int]Checkpoint{}
	err := filepath.WalkDir(dir, func(p string, de fs.DirEntry, err error) error {
		if err != nil || de.IsDir() || strings.HasSuffix(p, ".tmp") || strings.HasSuffix(p, ".partial") {
			return nil
		}
		rel, _ := filepath.Rel(dir, p)
		ms := reCkptFile.FindAllStringSubmatch(rel, -1)
		if len(ms) == 0 {
			return nil
		}
		step, _ := strconv.Atoi(ms[len(ms)-1][1])
		info, err := de.Info()
		if err != nil {
			return nil
		}
		c, ok := by[step]
		if !ok || info.ModTime().After(c.At) {
			by[step] = Checkpoint{Step: step, At: info.ModTime().UTC(), Source: p}
		}
		return nil
	})
	var out []Checkpoint
	for _, c := range by {
		out = append(out, c)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Step < out[j].Step })
	if len(out) == 0 && err == nil {
		return nil, fmt.Errorf("no files with a step number in their name")
	}
	return out, err
}

// isLive: the logs were written recently (relative to now) and the job has not ended.
func isLive(run *logs.Run, rep *Report, now time.Time) bool {
	if run.End.IsZero() {
		return false
	}
	for _, e := range run.Raw {
		if e.Kind == logs.KindJobOK || e.Kind == logs.KindJobFailed {
			return false
		}
	}
	// Recent enough that silence means a stall rather than an old log: half an hour (NCCL
	// timeouts alone are often 10 minutes), or ten log intervals for slow jobs.
	fresh := max(30*time.Minute, 10*rep.Baseline)
	if age := now.Sub(run.End); age >= -time.Minute && age < fresh {
		return true
	}
	// Clock-only logs (no date at all, not even glog's month/day) have no usable age;
	// trust a file that is still being written.
	if run.End.Year() < 1971 {
		for _, l := range rep.Logs {
			if l.Path == "" {
				continue
			}
			if st, err := os.Stat(l.Path); err == nil && now.Sub(st.ModTime()) < fresh {
				return true
			}
		}
	}
	return false
}

// checkResumes compares each restart's resume step with the newest checkpoint known before
// the failure, and counts the steps redone.
func checkResumes(rep *Report) {
	for i := 1; i < len(rep.Attempts); i++ {
		a, prev := &rep.Attempts[i], &rep.Attempts[i-1]
		cut := prev.FailedAt
		if cut.IsZero() {
			cut = a.Start
		}
		var exp *Checkpoint
		for j := range rep.Checkpoints {
			c := rep.Checkpoints[j]
			if !c.At.IsZero() && c.At.After(cut.Add(2*time.Second)) { // log times are whole seconds
				continue
			}
			if c.At.IsZero() && c.Step > highest(rep.Attempts[:i]) {
				continue
			}
			if exp == nil || c.Step > exp.Step || (c.Step == exp.Step && c.At.Before(exp.At) && !c.At.IsZero()) {
				cc := c
				exp = &cc
			}
		}
		a.Expected = exp
		if a.PrevMax == nil {
			if h := highest(rep.Attempts[:i]); h >= 0 {
				a.PrevMax = &h
			}
		}
		if a.Resumed != nil && a.PrevMax != nil {
			n := max(0, *a.PrevMax-*a.Resumed)
			a.Redone = &n
		}
	}
}

// highest is the highest step logged by any of the attempts (-1 if none).
func highest(as []Attempt) int {
	h := -1
	for _, a := range as {
		if a.Last != nil && a.Last.Step > h {
			h = a.Last.Step
		}
	}
	return h
}

// verdict decides: finished, failed, stalled, slowed or progressing.
// unknownCadenceStall is how long without a step counts as stalled when the cadence is
// unknown (one logged step, or step lines without timestamps).
const unknownCadenceStall = 2 * time.Minute

func verdict(rep *Report) {
	run := rep.Run
	if len(rep.Attempts) == 0 {
		rep.Verdict, rep.VerdictSev, rep.VerdictText = "unknown", report.Info, "no attempts found"
		return
	}
	last := rep.Attempts[len(rep.Attempts)-1]
	hist := ""
	if !rep.Live {
		hist = fmt.Sprintf(" (historical log: it ends at %s, %s ago)", stamp(rep.End, rep.Now), ui.Dur(rep.Now.Sub(rep.End).Round(time.Second)))
	}
	if t, ok := appFinished(run, last.N); ok {
		step := ""
		if last.Last != nil {
			step = fmt.Sprintf(" at step %d", last.Last.Step)
		}
		rep.Verdict, rep.VerdictSev = "finished", report.OK
		rep.VerdictText = "finished" + step + " (" + hms(t) + ")"
		return
	}
	for _, e := range run.Raw {
		if e.Kind == logs.KindJobOK {
			step := ""
			if last.Last != nil {
				step = fmt.Sprintf(" at step %d", last.Last.Step)
			}
			rep.Verdict, rep.VerdictSev = "finished", report.OK
			rep.VerdictText = "finished" + step + " (" + hms(e.Time) + ")"
			return
		}
	}
	for _, e := range run.Raw {
		if e.Kind == logs.KindJobFailed {
			rep.Verdict, rep.VerdictSev = "failed", report.Bad
			rep.VerdictText = fmt.Sprintf("failed: torchrun gave up at %s after %s; last attempt: %s", hms(e.Time), plural(len(rep.Attempts)-1, "restart"), last.Ended)
			return
		}
	}
	if last.Last == nil {
		if last.EndSev == report.Bad {
			rep.Verdict, rep.VerdictSev, rep.VerdictText = "failed", report.Bad, "failed before logging a step: "+last.Ended+hist
			return
		}
		rep.Verdict, rep.VerdictSev = "unknown", report.Info
		rep.VerdictText = "no training steps logged yet in attempt " + strconv.Itoa(last.N) + hist
		if rep.Prom != nil && rep.Prom.LastStep != nil {
			rep.VerdictText += fmt.Sprintf("; Prometheus says step %d", *rep.Prom.LastStep)
		}
		return
	}
	ref := rep.Now
	if !rep.Live {
		ref = rep.End
	}
	normal := last.Interval
	if normal <= 0 {
		normal = rep.Baseline
	}
	gap := ref.Sub(last.Last.T)
	stepTxt := fmt.Sprintf("step %d at %s", last.Last.Step, hms(last.Last.T))
	if last.Last.Estimated {
		stepTxt += ", dated by the log's last write: its step lines have no timestamps"
	}
	if normal <= 0 && gap > unknownCadenceStall { // no cadence to compare with (as gpudx hang)
		rep.Verdict, rep.VerdictSev = "stalled", report.Bad
		rep.VerdictText = fmt.Sprintf("stalled: no step for %s (last: %s)", ui.Dur(gap.Round(time.Second)), stepTxt)
		return
	}
	if normal > 0 && gap > 3*normal && gap > 15*time.Second {
		rep.Verdict, rep.VerdictSev = "stalled", report.Bad
		where := "no step for " + ui.Dur(gap.Round(time.Second))
		if !rep.Live {
			where = "no step in the last " + ui.Dur(gap.Round(time.Second)) + " of the log"
		}
		rep.VerdictText = fmt.Sprintf("stalled: %s, normally every %s (last: %s)", where, ui.Dur(normal.Round(100*time.Millisecond)), stepTxt)
		if last.EndSev == report.Bad && !last.FailedAt.IsZero() {
			rep.VerdictText += "; " + last.Ended
		}
		rep.VerdictText += hist
		return
	}
	if last.EndSev == report.Bad && !last.FailedAt.IsZero() && !last.FailedAt.Before(last.Last.T) {
		rep.Verdict, rep.VerdictSev = "failed", report.Bad
		rep.VerdictText = "failed: " + last.Ended + " (after " + stepTxt + ")" + hist
		return
	}
	// Slowed: the last few log intervals are much longer than this attempt's normal.
	var mine []Point
	for _, p := range rep.Points {
		if p.Attempt == last.N {
			mine = append(mine, p)
		}
	}
	ds, _ := intervals(mine)
	if len(ds) >= 6 {
		recent := medianDur(ds[len(ds)-3:])
		base := medianDur(ds[:len(ds)-3])
		if base > 0 && recent > 2*base {
			rep.Verdict, rep.VerdictSev = "slowed", report.Warn
			rep.VerdictText = fmt.Sprintf("slowed: a logged step every %s lately, normally every %s (%s)%s", ui.Dur(recent.Round(100*time.Millisecond)), ui.Dur(base.Round(100*time.Millisecond)), stepTxt, hist)
			return
		}
	}
	rep.Verdict, rep.VerdictSev = "progressing", report.OK
	rate := ""
	if last.StepsPerSec > 0 {
		rate = fmt.Sprintf(", %.1f steps/s", last.StepsPerSec)
	}
	if rep.Live {
		rep.VerdictText = fmt.Sprintf("progressing: %s (%s ago)%s", stepTxt, ui.Dur(gap.Round(time.Second)), rate)
	} else {
		rep.Verdict, rep.VerdictSev = "progressing", report.Info
		rep.VerdictText = fmt.Sprintf("was progressing when the log ends: %s%s%s", stepTxt, rate, hist)
	}
}

func hms(t time.Time) string {
	if t.IsZero() {
		return "?"
	}
	return t.Format("15:04:05")
}

// stamp prints a time with its date when it is not the same day as now.
func stamp(t, now time.Time) string {
	if t.IsZero() {
		return "?"
	}
	if t.Year() == now.Year() && t.YearDay() == now.YearDay() {
		return t.Format("15:04:05")
	}
	return t.Format("2006-01-02 15:04:05")
}

func plural(n int, word string) string {
	if n == 1 {
		return "1 " + word
	}
	return strconv.Itoa(n) + " " + word + "s"
}

var reAppDone = regexp.MustCompile(`(?i)\btraining (?:complete|completed|finished|done)\b`)

// appFinished finds the application's own "training finished" line in attempt att.
func appFinished(run *logs.Run, att int) (time.Time, bool) {
	for _, d := range run.Detected {
		for i := len(d.Log.Lines) - 1; i >= 0; i-- {
			ln := &d.Log.Lines[i]
			if d.LineAtt[i] == att && ln.Rank >= 0 && reAppDone.MatchString(ln.Msg) {
				return ln.Time, true
			}
		}
	}
	return time.Time{}, false
}

// promVerdict judges progress from Prometheus alone: the newest step's age.
func promVerdict(rep *Report) {
	pe := rep.Prom
	switch {
	case pe == nil || pe.LastStep == nil:
		rep.VerdictText = "no logs, and no *_last_step metric in Prometheus"
		if pe != nil && pe.Note != "" {
			rep.VerdictText = "no logs; " + pe.Note
		}
	case pe.LastStepAge == nil:
		rep.Verdict, rep.VerdictSev = "unknown", report.Info
		rep.VerdictText = fmt.Sprintf("Prometheus %s is at step %d (no *_last_step_timestamp metric to tell how fresh)", pe.Metric, *pe.LastStep)
	case *pe.LastStepAge > time.Minute:
		rep.Verdict, rep.VerdictSev = "stalled", report.Bad
		rep.VerdictText = fmt.Sprintf("stalled: no step for %s (Prometheus %s at %d)", ui.Dur(*pe.LastStepAge), pe.Metric, *pe.LastStep)
	default:
		rep.Verdict, rep.VerdictSev = "progressing", report.OK
		rep.VerdictText = fmt.Sprintf("progressing: step %d, %s ago (Prometheus %s)", *pe.LastStep, ui.Dur(*pe.LastStepAge), pe.Metric)
	}
}
