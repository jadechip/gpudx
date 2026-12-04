package progress

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/logs"
	"github.com/jadechip/gpudx/internal/prom"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/ui"
)

// Probe is the progress investigation as one report section, for `gpudx report`: it reads
// paths (or the running job's logs via DiscoverLogs) and uses Prometheus when one answers
// ($GPUDX_PROMETHEUS or 127.0.0.1:9090). Without logs it returns a skipped section.
func Probe(ctx context.Context, paths []string) *report.Section {
	if len(paths) == 0 && DiscoverLogs != nil {
		paths = DiscoverLogs(ctx)
	}
	if len(paths) == 0 {
		return &report.Section{ID: "progress", Title: "Training progress", Skipped: "no job logs (pass log files, or run where a job is running)"}
	}
	ls, err := logs.Read(paths, nil)
	if err != nil {
		return &report.Section{ID: "progress", Title: "Training progress", Skipped: err.Error()}
	}
	o := Options{}
	if c, err := prom.Discover(ctx, ""); err == nil {
		o.Prom = c
	}
	return Section(Analyze(ctx, ls, o))
}

// QA is the question-shaped summary: Progressing? Restarted? Why? Resumed from?
func (r *Report) QA() []report.QA {
	var qs []report.QA
	prog := report.QA{Q: "Progressing?", A: r.VerdictText, Severity: r.VerdictSev}
	if p := r.lastPoint(); p != nil {
		prog.Evidence = append(prog.Evidence, report.Evidence{Source: r.stepSource(*p), At: p.T, Measured: fmt.Sprintf("step %d", p.Step)})
	}
	if pe := r.Prom; pe != nil && pe.LastStep != nil {
		e := report.Evidence{Source: "Prometheus " + pe.Metric, At: pe.At, Measured: fmt.Sprintf("step %d", *pe.LastStep)}
		if pe.LastStepAge != nil {
			e.Note = "its last step was " + ui.Dur(max(*pe.LastStepAge, time.Second)) + " before this time"
		}
		prog.Evidence = append(prog.Evidence, e)
	}
	qs = append(qs, prog)
	n := len(r.Attempts) - 1
	if n <= 0 {
		qs = append(qs, report.QA{Q: "Restarted?", A: "no", Severity: report.OK})
		if r.VerdictSev == report.Bad && len(r.Attempts) == 1 && r.Attempts[0].FailWhy != "" {
			qs = append(qs, report.QA{Q: "Why?", A: r.Attempts[0].FailWhy, Severity: report.Bad})
		}
		if len(r.Attempts) == 1 && r.Attempts[0].Resumed != nil {
			qs = append(qs, report.QA{Q: "Resumed from?", A: resumeText(r.Attempts[0], r), Severity: report.Info})
		}
		return qs
	}
	var when []string
	for _, a := range r.Attempts[1:] {
		when = append(when, hms(a.Start))
	}
	qs = append(qs, report.QA{Q: "Restarted?", A: fmt.Sprintf("yes, %s (%s)", times(n), strings.Join(when, ", ")), Severity: report.Warn})
	last := r.Attempts[len(r.Attempts)-1]
	qs = append(qs, report.QA{Q: "Why?", A: last.RestartWhy, Severity: report.Bad})
	sev := report.Info
	if last.Expected != nil && last.Resumed != nil {
		sev = report.OK
		if *last.Resumed < last.Expected.Step {
			sev = report.Warn
		}
	}
	qs = append(qs, report.QA{Q: "Resumed from?", A: resumeText(last, r), Severity: sev})
	return qs
}

func times(n int) string {
	if n == 1 {
		return "1 time"
	}
	return strconv.Itoa(n) + " times"
}

// resumeText: "step 1500 (newest checkpoint ✓; 0 steps redone)".
func resumeText(a Attempt, r *Report) string {
	if a.Resumed == nil {
		return "not logged (no \"resumed from checkpoint step N\" line)"
	}
	if *a.Resumed == 0 && a.N == 0 {
		return "a fresh start (step 0)"
	}
	s := fmt.Sprintf("step %d", *a.Resumed)
	if *a.Resumed == 0 {
		s = "step 0 (no checkpoint: started over)"
	}
	var parts []string
	switch e := a.Expected; {
	case e == nil && a.N > 0:
		parts = append(parts, "newest checkpoint unknown: pass --ckpt DIR")
	case e != nil && *a.Resumed == e.Step:
		parts = append(parts, "newest checkpoint ✓")
	case e != nil && *a.Resumed < e.Step:
		parts = append(parts, fmt.Sprintf("✗ step %d was the newest checkpoint", e.Step))
	case e != nil:
		parts = append(parts, fmt.Sprintf("newer than the newest checkpoint seen (%d; Prometheus scrapes every few seconds)", e.Step))
	}
	if a.Redone != nil {
		if a.PrevExact {
			parts = append(parts, fmt.Sprintf("%s redone", plural(*a.Redone, "step")))
		} else {
			parts = append(parts, fmt.Sprintf("≥%s redone", plural(*a.Redone, "step")))
		}
	}
	if len(parts) > 0 {
		s += " — " + strings.Join(parts, "; ")
	}
	return s
}

func (r *Report) lastPoint() *Point {
	if len(r.Points) == 0 {
		return nil
	}
	p := r.Points[len(r.Points)-1]
	return &p
}

// stepSource finds the file:line of a point's first step line.
func (r *Report) stepSource(p Point) string {
	if r.Run == nil {
		return ""
	}
	for _, s := range r.Run.Steps {
		if s.Attempt == p.Attempt && s.Step == p.Step && s.Time.Equal(p.T) {
			return fmt.Sprintf("%s:%d", s.File, s.Line)
		}
	}
	return strings.Join(r.Files, ", ")
}

// Section renders the report as a report.Section (QA included).
func Section(r *Report) *report.Section {
	sec := &report.Section{ID: "progress", Title: "Training progress", Data: r}
	if r.Run == nil {
		if r.Prom == nil || r.Prom.LastStep == nil {
			sec.Skipped = r.VerdictText
			return sec
		}
		sec.Summary = "from Prometheus only (no logs)"
		sec.QA = []report.QA{{Q: "Progressing?", A: r.VerdictText, Severity: r.VerdictSev}}
		sec.Source("Prometheus " + r.Prom.URL)
		return sec
	}
	var sum []string
	sum = append(sum, strings.Join(r.Files, ", "))
	if !r.Start.IsZero() {
		sum = append(sum, stamp(r.Start, r.Now)+" → "+hms(r.End))
	}
	if r.Live {
		sum = append(sum, "live")
	} else {
		sum = append(sum, "historical")
	}
	sec.Summary = strings.Join(sum, " · ")
	sec.QA = r.QA()
	sec.Source(r.Files...)

	// Restarts and checkpoints.
	for i := 1; i < len(r.Attempts); i++ {
		a, prev := r.Attempts[i], r.Attempts[i-1]
		f := report.Finding{Severity: report.Warn, Area: "job", Title: fmt.Sprintf("Restart %d at %s: %s", i, hms(a.Start), a.RestartWhy)}
		if !prev.FailedAt.IsZero() {
			f.Evidence = append(f.Evidence, report.Evidence{Source: "logs", At: prev.FailedAt, Measured: prev.FailWhy})
		}
		if prev.Last != nil {
			f.Detail = fmt.Sprintf("attempt %d reached step %d at %s", prev.N, prev.Last.Step, hms(prev.Last.T))
		}
		sec.Add(f)
		if a.Resumed != nil {
			cf := report.Finding{Severity: report.Info, Area: "job", Title: fmt.Sprintf("Attempt %d resumed from %s", a.N, resumeText(a, r))}
			if !a.ResumedAt.IsZero() {
				cf.Title = fmt.Sprintf("Attempt %d resumed at %s from %s", a.N, hms(a.ResumedAt), resumeText(a, r))
			}
			if e := a.Expected; e != nil {
				cf.Severity = report.OK
				ev := report.Evidence{Source: e.Source, At: e.At, Measured: fmt.Sprintf("checkpoint step %d", e.Step), Note: "newest checkpoint known before the failure"}
				if *a.Resumed < e.Step {
					cf.Severity = report.Warn
					cf.Detail = "the restart did not load the newest checkpoint: a missing/corrupt file on some rank, ranks agreeing on an older common step, or a resume path that ignores it"
				}
				cf.Evidence = append(cf.Evidence, ev)
			}
			if a.PrevMax != nil {
				src := "last logged step"
				if a.PrevExact {
					src = "Prometheus " + r.Prom.Metric + " (every step)"
				}
				cf.Evidence = append(cf.Evidence, report.Evidence{Source: src, Measured: fmt.Sprintf("step %d reached before the restart", *a.PrevMax)})
			}
			sec.Add(cf)
		}
	}
	// Prometheus cross-check.
	if pe := r.Prom; pe != nil {
		sec.Source("Prometheus " + pe.URL)
		switch {
		case pe.LastStep != nil && len(pe.Lagging) > 0:
			sec.Add(report.Finding{Severity: report.Warn, Area: "metrics", Title: fmt.Sprintf("Prometheus: %s behind the others (%s %d..%d at %s)", strings.Join(pe.Lagging, ", "), pe.Metric, *pe.MinStep, *pe.LastStep, hms(pe.At)),
				Detail: "a rank whose step stops advancing while the others wait is the usual culprit of a hang"})
		case pe.LastStep != nil:
			t := fmt.Sprintf("Prometheus %s: step %d on %d series at %s", pe.Metric, *pe.LastStep, pe.Series, hms(pe.At))
			if pe.LastStepAge != nil {
				t += " (last step " + ui.Dur(*pe.LastStepAge) + " earlier)"
			}
			sec.Add(report.Finding{Severity: report.Info, Area: "metrics", Title: t})
		case pe.Note != "":
			sec.Notes = append(sec.Notes, pe.Note)
		}
	}
	sec.AddTable(attemptsTable(r))
	if len(r.Checkpoints) > 0 {
		t := report.NewTable("STEP", "WRITTEN", "SOURCE")
		t.Title = "Checkpoints known"
		cks := r.Checkpoints
		if len(cks) > 8 {
			cks = cks[len(cks)-8:]
		}
		for _, c := range cks {
			t.Row(strconv.Itoa(c.Step), stamp(c.At, r.Now), c.Source)
		}
		t.AlignRight = []int{0}
		sec.AddTable(t)
	}
	if r.CkptNote != "" {
		sec.Notes = append(sec.Notes, r.CkptNote)
	}
	if r.OtherRuns > 0 {
		sec.Notes = append(sec.Notes, fmt.Sprintf("these logs hold %d more run(s); this is the latest (pass one run's log to see another)", r.OtherRuns))
	}
	if every := r.logEvery(); every > 1 {
		sec.Notes = append(sec.Notes, fmt.Sprintf("steps are logged every %d steps, so \"≥N steps redone\" from logs is a lower bound; Prometheus *_last_step makes it exact", every))
	}
	if r.VerdictSev == report.Bad && r.Verdict == "stalled" {
		sec.Findings = append([]report.Finding{{Severity: report.Bad, Area: "job", Title: "Training is " + r.VerdictText,
			Next: []report.Step{{Text: "find the stuck rank and what it waits for", Cmd: "gpudx hang"}}}}, sec.Findings...)
	}
	return sec
}

func (r *Report) logEvery() int {
	for i := len(r.Attempts) - 1; i >= 0; i-- {
		if r.Attempts[i].LogEvery > 0 {
			return r.Attempts[i].LogEvery
		}
	}
	return 0
}

func attemptsTable(r *Report) *report.Table {
	t := report.NewTable("ATTEMPT", "START", "RESUMED FROM", "STEPS", "STEPS/S", "STEP TIME", "ENDED")
	t.AlignRight = []int{0, 4, 5}
	for _, a := range r.Attempts {
		res := "-"
		switch {
		case a.Resumed != nil && *a.Resumed == 0:
			res = "fresh (0)"
		case a.Resumed != nil:
			res = strconv.Itoa(*a.Resumed)
		}
		resCell := report.C(report.None, res)
		if a.Expected != nil && a.Resumed != nil {
			if *a.Resumed == a.Expected.Step {
				resCell = report.C(report.OK, res+" ✓ newest")
			} else if *a.Resumed < a.Expected.Step {
				resCell = report.C(report.Warn, fmt.Sprintf("%s ✗ (newest %d)", res, a.Expected.Step))
			}
		}
		steps := "-"
		if a.First != nil {
			steps = fmt.Sprintf("%d → %d", a.First.Step, a.Last.Step)
		}
		rate, st := "-", "-"
		if a.StepsPerSec > 0 {
			rate = fmt.Sprintf("%.1f", a.StepsPerSec)
		}
		if a.StepTime > 0 {
			st = ui.Dur(a.StepTime)
		} else if a.StepsPerSec > 0 {
			st = ui.Dur(time.Duration(float64(time.Second) / a.StepsPerSec))
		}
		ended := a.Ended
		if ended == "still running when the log ends" && r.Live && a.N == len(r.Attempts)-1 {
			ended = "running"
		}
		t.RowCells(report.C(report.None, strconv.Itoa(a.N)), report.C(report.None, hms(a.Start)), resCell,
			report.C(report.None, steps), report.C(report.None, rate), report.C(report.None, st), report.C(a.EndSev, short(ended, 90)))
	}
	return t
}

func short(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n-1]) + "…"
}
