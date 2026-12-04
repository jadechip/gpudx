package jobview

import (
	"context"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/job"
	"github.com/jadechip/gpudx/internal/logs"
	"github.com/jadechip/gpudx/internal/progress"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/ui"
)

// What a live view knows that one snapshot does not, so the header never cries wolf and
// never contradicts itself (found on a real 4× A100 box):
//
//   - A job, or a new attempt after a torchrun restart, that has not logged a step yet and
//     whose ranks are young is starting: CUDA init puts ranks in D state inside the
//     NVIDIA driver for seconds. Not stuck, no Who?/Where?/Back?, no noise in Changed.
//   - A rank in D state counts once it held for two refreshes, as the events do.
//   - Stuck? never says "no" next to a Who? that names a frozen rank, and turns to
//     "probably" once no step came for max(10 s, 5× the usual cadence).
//   - Between two torchrun attempts the ranks are gone but the agent lives: the job is
//     restarting, not ended.
//   - A job whose log says it finished is finished, not ended.

// reFinished is a trainer's own "training finished" (as gpudx logs knows torchrun's).
var reFinished = regexp.MustCompile(`(?i)\btraining (?:complete[d]?|finished|done)\b|worker group successfully finished`)

func trunc(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n-1]) + "…"
}

// realOdd is hang's odd one out (hang already drops start-up noise: job.Starting),
// unless it is a D state that did not hold: gone by the end of the CPU sample, or seen on
// one refresh only (a moment in the kernel, not a hang yet).
func (w *watcher) realOdd(v *View) *job.OddOneOut {
	odd := v.Rep.Odd
	if odd == nil || len(odd.Reasons) == 0 {
		return nil
	}
	if odd.Reasons[0].Kind != "io" {
		return odd
	}
	if r := v.Job.Rank(odd.Rank); r != nil && !r.Blocked() {
		return nil
	}
	if w.prev != nil && w.prev.job == jobKey(v.Job) && w.prev.ranks[obsKey(v.Job, odd.Rank)].state != "D" {
		return nil
	}
	return odd
}

// probablyAfter is how long without a step makes a job "probably" stuck: five usual
// steps, at least 10 s (hang says "yes" after 30 s).
func probablyAfter(p *job.Progress) time.Duration {
	if p == nil || p.Interval <= 0 {
		return 0
	}
	return max(10*time.Second, 5*p.Interval)
}

// liveStuck is the header's Stuck? and its verdict: yes | probably | slow | no |
// unknown | starting.
func (w *watcher) liveStuck(v *View, hang report.QA) (string, report.QA) {
	rep := v.Rep
	p := rep.Progress
	odd := w.realOdd(v)
	known := p != nil && !p.LastStepAt.IsZero()
	norm := ""
	if known && p.Interval > 0 {
		norm = fmt.Sprintf(" (normally every %s)", job.Secs(p.Interval))
	}
	q := report.QA{Q: "Stuck?", Evidence: hang.Evidence}
	switch {
	case rep.Starting && odd == nil:
		if strings.HasPrefix(hang.A, "probably:") { // about an odd one out we discounted
			hang.A, hang.Severity = "starting: no step logged yet in this attempt", report.Info
		}
		return "starting", hang // hang's words: "starting: CUDA is initialising the GPUs …"
	case rep.Starting:
		return "probably", hang // a rank stopped or exited while starting
	case rep.Stuck == "yes":
		return "yes", hang
	case known && probablyAfter(p) > 0 && p.Since > probablyAfter(p):
		q.A = fmt.Sprintf("probably: no step for %s%s; last step %s at %s", job.Ago(p.Since), norm, commas(p.LastStep), p.LastStepAt.UTC().Format("15:04:05"))
		q.Severity = report.Bad
		return "probably", q
	case odd != nil:
		q.A = "probably: " + odd.Reasons[0].Text
		if known {
			q.A += fmt.Sprintf("; last step %s %s ago", commas(p.LastStep), job.Ago(p.Since))
		} else {
			q.A += " (no step counter to confirm)"
		}
		q.Severity = report.Bad
		return "probably", q
	case rep.Stuck == "slow":
		return "slow", hang
	case rep.Stuck == "no":
		s := "no: step " + commas(p.LastStep)
		if v.Rate > 0 {
			s += fmt.Sprintf(" · %s steps/s", rateText(v.Rate))
		}
		s += fmt.Sprintf(" · last step %s ago", job.Ago(p.Since))
		if p.Interval > 0 {
			s += fmt.Sprintf(" (logged every %s)", job.Secs(p.Interval))
		}
		q.A, q.Severity = s, report.OK
		return "no", q
	}
	if strings.HasPrefix(hang.A, "probably:") { // hang's guess from an odd one out we discounted
		q.A, q.Severity = "unknown: no step counter (no step lines in the log, no metrics endpoint with one)", report.Warn
		return "unknown", q
	}
	return "unknown", hang
}

// agentAlive reports whether the job's launcher (torchrun's agent) still runs: between
// two attempts it has no ranks, and the job has not ended.
func agentAlive(j *job.Job) bool {
	if j == nil || j.Agent == nil || j.Agent.PID <= 0 {
		return false
	}
	pid := strconv.Itoa(j.Agent.PID)
	names, err := runx.ProcReadDir("/proc")
	if err != nil {
		return false
	}
	found := false
	for _, n := range names {
		if n == pid {
			found = true
			break
		}
	}
	if !found {
		return false
	}
	b, err := runx.ProcRead("/proc/" + pid + "/stat")
	if err != nil {
		return false
	}
	s := string(b)
	i := strings.LastIndexByte(s, ')')
	if i < 0 {
		return false
	}
	f := strings.Fields(s[i+1:])
	return len(f) > 0 && f[0] != "Z" && f[0] != "X"
}

// restarting is the last frame while the launcher starts new ranks.
func (w *watcher) restarting(v *View) *View {
	old := *w.last
	j := old.Job
	if w.gapSince.IsZero() {
		w.gapSince = v.At
	}
	gap := v.At.Sub(w.gapSince)
	old.Restarting = fmt.Sprintf("%s (PID %d) is starting new ranks", j.Launcher, j.Agent.PID)
	a := "restarting: " + old.Restarting
	if gap >= time.Second {
		a += " (for " + job.Ago(gap) + ")"
	}
	if gap > time.Minute {
		a += "; still no ranks: it may be waiting for the other nodes to rendezvous"
	}
	old.QA = []report.QA{{Q: "Stuck?", A: a, Severity: report.Info}}
	for _, q := range w.last.QA {
		if q.Q == "Sick?" {
			old.QA = append(old.QA, q)
		}
	}
	old.Verdict = "restarting"
	old.Events, old.EventsTotal = append([]Event(nil), w.events...), w.total
	return &old
}

// endedText says how the job ended, from the end of its log (re-read now: torchrun
// writes the verdict as the ranks go): finished, failed, or just gone.
func (w *watcher) endedText(at time.Time) (string, report.Severity, bool) {
	j := w.last.Job
	path := ""
	if len(j.Logs) > 0 {
		path = j.Logs[0]
	}
	when := at.UTC().Format("15:04:05") + " UTC"
	step := -1
	if w.last.Rep != nil && w.last.Rep.Progress != nil {
		step = w.last.Rep.Progress.LastStep
	}
	failed := "" // torchrun's "<script> FAILED": progress words it (Root Cause, exit code)
	finished := func(said string) (string, report.Severity, bool) {
		s := "✓ finished at " + when
		if step >= 0 {
			s += " after step " + commas(step)
		}
		return s + " (the log says: " + said + ")", report.OK, true
	}
	if path != "" {
		if f, err := job.ReadLogTail(path, w.o.LogTail); err == nil {
			if f.Detected != nil {
				for i := len(f.Detected.Events) - 1; i >= 0; i-- {
					e := f.Detected.Events[i]
					switch e.Kind {
					case logs.KindJobOK:
						return finished(strings.TrimSpace(e.Title))
					case logs.KindJobFailed:
						if failed == "" {
							failed = strings.TrimSpace(orStr(e.Detail, e.Title))
						}
					}
				}
			}
			// A trainer's own last words (torchrun's verdict is above; a plain script has
			// only these): the last few lines.
			for i := len(f.Lines) - 1; i >= 0 && i >= len(f.Lines)-20; i-- {
				if msg := strings.TrimSpace(orStr(f.Lines[i].Msg, f.Lines[i].Raw)); reFinished.MatchString(msg) {
					return finished(trunc(msg, 60))
				}
			}
		}
	}
	// What gpudx progress says (it reads the whole 4 MiB tail): the same words as
	// everywhere else.
	if path != "" {
		if lf, err := job.ReadLog(path); err == nil && lf.Detected != nil && lf.Detected.Log != nil {
			pr := progress.Analyze(context.Background(), []*logs.Log{lf.Detected.Log}, progress.Options{Now: at})
			switch pr.Verdict {
			case "failed":
				return fmt.Sprintf("✗ failed at %s: %s", when, strings.TrimPrefix(pr.VerdictText, "failed: ")), report.Bad, false
			case "finished":
				return finished(strings.TrimPrefix(pr.VerdictText, "finished: "))
			}
		}
	}
	if failed != "" {
		return fmt.Sprintf("✗ failed at %s: %s (gpudx progress %s says why)", when, failed, path), report.Bad, false
	}
	s := "ended at " + when + ": no process of it is left"
	if path != "" {
		s += " (gpudx progress " + path + " says how it finished)"
	}
	return s, report.Warn, false
}

// ended keeps the last frame on screen, marked as ended (or finished), without the live
// answers that no longer hold (a "Stuck? no … 0s ago" or "Sick? checking…" forever).
func (w *watcher) ended(v *View) *View {
	if w.last == nil {
		v.Waiting = true
		return v
	}
	old := *w.last
	if old.Ended == "" {
		text, sev, fin := w.endedText(v.At)
		text = cleanText(text) // it quotes the log's last words
		old.Ended, old.EndedSev, old.Finished = text, sev, fin
		ev := Event{At: v.At, Sev: report.Warn, Kind: "job", Text: "the job ended: no process of it is left"}
		switch {
		case fin:
			ev = Event{At: v.At, Sev: report.OK, Kind: "job", Text: "the job " + strings.TrimPrefix(text, "✓ ")}
		case sev == report.Bad:
			ev = Event{At: v.At, Sev: report.Bad, Kind: "job", Text: "the job " + strings.TrimPrefix(text, "✗ ")}
		}
		w.emit(ev)
	}
	old.QA, old.Verdict, old.Restarting = nil, "ended", ""
	old.Events, old.EventsTotal = append([]Event(nil), w.events...), w.total
	w.last = &old
	w.announceOthers(v)
	return &old
}

// announceOthers says once which jobs run on the node after the watched one ended.
func (w *watcher) announceOthers(v *View) {
	var fresh []string
	for i, j := range v.Scan.Jobs {
		if w.told[jobKey(j)] {
			continue
		}
		w.told[jobKey(j)] = true
		fresh = append(fresh, fmt.Sprintf("job %d: %s %s (gpudx job %d)", i+1, j.Launcher, whereText(j), i+1))
	}
	if len(fresh) == 0 {
		return
	}
	w.emitNode(Event{At: v.At, Sev: report.Info, Kind: "job", Text: "now on this node: " + strings.Join(fresh, "; ")})
}

// whereText is "on GPUs 0-3, launcher PID 15548".
func whereText(j *job.Job) string {
	var gpus []int
	for _, r := range j.Ranks {
		if r.GPU != nil {
			gpus = append(gpus, r.GPU.Index)
		}
	}
	var parts []string
	if len(gpus) > 0 {
		parts = append(parts, "on "+gpuWordList(uniqInts(gpus)))
	}
	switch {
	case j.Agent != nil:
		parts = append(parts, fmt.Sprintf("launcher PID %d", j.Agent.PID))
	case len(j.Ranks) > 0:
		parts = append(parts, fmt.Sprintf("PID %d", j.Ranks[0].PID))
	}
	return strings.Join(parts, ", ")
}

func gpuWordList(gs []int) string {
	if len(gs) == 1 {
		return "GPU " + strconv.Itoa(gs[0])
	}
	return "GPUs " + ui.Ranks(gs)
}

// describe is job.Describe without torchrun's default run ID ("run none").
func describe(j *job.Job) string {
	return cleanText(strings.Replace(job.Describe(j), " · run none", "", 1))
}
