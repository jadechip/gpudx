package hang

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"os"
	"strings"
	"syscall"
	"time"

	"golang.org/x/term"

	"github.com/jadechip/gpudx/internal/insight"
	"github.com/jadechip/gpudx/internal/job"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/ui"
)

// Stacks gets every rank's Python stack: py-spy when possible, else SIGUSR1 only where
// a handler exists (faulthandler), read back from the log. Returns the section and the
// signals sent (as actions).
func Stacks(ctx context.Context, rep *Report) (*report.Section, []report.Action) {
	s := &report.Section{ID: "stacks", Title: "Stacks"}
	if rep.Job == nil {
		s.Skipped = "no running job on this node"
		return s, nil
	}
	rep.Stacks = map[int]*job.Stack{}
	t := report.NewTable("RANK", "HOW", "MAIN THREAD", "NOTE")
	var acts []report.Action
	for _, r := range rep.Job.Ranks {
		st := job.GetStack(ctx, r, job.StackOptions{Signal: true})
		rep.Stacks[r.Rank] = &st
		how, main, note := st.Source, st.Summary, ""
		sev := report.None
		if st.Source == "" {
			how, main, note = "-", "-", st.Why
			sev = report.Warn
		}
		if st.Signal && runx.Replaying() {
			acts = append(acts, report.Action{At: runx.ProcNow(), What: fmt.Sprintf("SIGUSR1 stack dump of rank %d (replayed: no signal sent)", r.Rank), Cmd: st.Cmd})
		} else if st.Signal {
			acts = append(acts, report.Action{At: runx.ProcNow(), What: fmt.Sprintf("sent SIGUSR1 to rank %d (faulthandler stack dump)", r.Rank), Cmd: st.Cmd, Result: "stack read from " + r.Log.Path})
		}
		t.RowCells(report.C(report.None, fmt.Sprint(r.Rank)), report.C(report.None, how), report.C(report.Info, main), report.C(sev, note))
	}
	s.AddTable(t)
	s.Data = rep.Stacks
	// Group identical main-thread positions: the odd one out stands out.
	same := map[string][]int{}
	for r, st := range rep.Stacks {
		if st.Summary != "" {
			same[st.Summary] = append(same[st.Summary], r)
		}
	}
	if len(same) > 1 {
		for where, rs := range same {
			if len(rs) == 1 && len(rep.Stacks) > 2 {
				s.Add(report.Finding{Severity: report.Warn, Area: "job", Title: fmt.Sprintf("rank %d's main thread is somewhere else: %s", rs[0], where)})
			}
		}
	}
	s.Notes = append(s.Notes, "SIGUSR1 is only sent to ranks with a SIGUSR1 handler (SigCgt in /proc/<pid>/status); without one it would kill the process")
	for _, st := range rep.Stacks {
		if st.PySpy != "" {
			s.Notes = append(s.Notes, "py-spy: "+st.PySpy)
			break
		}
	}
	return s, acts
}

// ResumeOptions control --resume.
type ResumeOptions struct {
	Yes    bool          // don't ask
	Verify time.Duration // how long to watch for progress afterwards
	In     io.Reader     // where to read the answer (default stdin)
	Out    io.Writer     // where to print the plan (default ui.Out)
}

// Resume sends SIGCONT to ranks in state T after showing the plan and asking (unless
// Yes), then watches up to Verify for steps to advance and the GPUs to work again.
// It never kills anything.
func Resume(ctx context.Context, rep *Report, o ResumeOptions) []report.Action {
	if o.In == nil {
		o.In = os.Stdin
	}
	if o.Out == nil {
		o.Out = ui.Out
	}
	if o.Verify <= 0 {
		o.Verify = 2 * time.Minute
	}
	j := rep.Job
	if j == nil {
		return nil
	}
	var stopped []*job.Rank
	for _, r := range j.Ranks {
		if r.State == "T" {
			stopped = append(stopped, r)
		}
	}
	now := runx.ProcNow()
	if len(stopped) == 0 {
		return []report.Action{{At: now, What: "resume: nothing to do", Result: "no rank is stopped (state T); --resume only sends SIGCONT to stopped ranks"}}
	}
	var cmds []string
	for _, r := range stopped {
		cmds = append(cmds, fmt.Sprintf("kill -CONT %d", r.PID))
	}
	fmt.Fprintln(o.Out, ui.Bold("Plan:")+" resume the stopped rank(s) with SIGCONT (it only un-freezes them; nothing is killed):")
	for i, r := range stopped {
		fmt.Fprintf(o.Out, "  rank %d (PID %d): %s\n", r.Rank, r.PID, ui.Accent(cmds[i]))
	}
	fmt.Fprintf(o.Out, "  then watch for up to %s that steps advance and the GPUs work again\n", o.Verify)
	if runx.Replaying() {
		return []report.Action{{At: now, What: "resume (replay)", Cmd: strings.Join(cmds, "; "), Result: "replaying fixtures: no signal sent"}}
	}
	if !o.Yes {
		f, isFile := o.In.(*os.File)
		if !isFile || !term.IsTerminal(int(f.Fd())) {
			return []report.Action{{At: now, What: "resume: not confirmed", Cmd: strings.Join(cmds, "; "), Result: "no terminal to ask on: rerun with --yes to send SIGCONT"}}
		}
		fmt.Fprint(o.Out, "Send SIGCONT? [y/N] ")
		ans, _ := bufio.NewReader(o.In).ReadString('\n')
		if a := strings.ToLower(strings.TrimSpace(ans)); a != "y" && a != "yes" {
			return []report.Action{{At: now, What: "resume: declined", Cmd: strings.Join(cmds, "; "), Result: "nothing sent"}}
		}
	}
	before := job.StepProgress(j, rep.Log, j.At)
	var acts []report.Action
	for i, r := range stopped {
		a := report.Action{At: runx.ProcNow(), What: fmt.Sprintf("sent SIGCONT to rank %d (PID %d)", r.Rank, r.PID), Cmd: cmds[i]}
		if err := syscall.Kill(r.PID, syscall.SIGCONT); err != nil {
			f := false
			a.Result, a.Resolved = "failed: "+err.Error(), &f
		}
		acts = append(acts, a)
	}
	res, ok := verify(ctx, rep, stopped, before, o)
	for i := range acts {
		if acts[i].Resolved == nil {
			acts[i].Result = res
			acts[i].Resolved = &ok
		}
	}
	return acts
}

// verify re-discovers the job every few seconds until the stopped ranks run, steps
// advance past what they were, and their GPUs leave idle; or until o.Verify elapses.
func verify(ctx context.Context, rep *Report, stopped []*job.Rank, before job.Progress, o ResumeOptions) (string, bool) {
	start := time.Now()
	deadline := start.Add(o.Verify)
	want := map[int]bool{}
	for _, r := range stopped {
		want[r.Rank] = true
	}
	last := "no change seen"
	for time.Now().Before(deadline) {
		runx.ProcSleep(ctx, 3*time.Second)
		if ctx.Err() != nil {
			break
		}
		j, err := job.DiscoverWith(ctx, job.Options{CPUSample: -1, Key: rep.Job.Key}) // the same job, whatever exited since
		if err != nil {
			last = "job gone: " + err.Error()
			break
		}
		var lf *job.LogFacts
		if len(j.Logs) > 0 {
			lf, _ = job.ReadLog(j.Logs[0])
		}
		p := job.StepProgress(j, lf, j.At)
		var states, gpus []string
		running, gpuBack := true, true
		for _, r := range j.Ranks {
			if !want[r.Rank] {
				continue
			}
			states = append(states, fmt.Sprintf("rank %d %s", r.Rank, r.State))
			if r.State == "T" || r.State == "t" {
				running = false
			}
			if r.GPU != nil {
				gpus = append(gpus, fmt.Sprintf("GPU %d %s", r.GPU.Index, job.ActivityText(r.GPU)))
				if r.GPU.Activity.Activity == insight.Idle {
					gpuBack = false
				}
			}
		}
		advanced := p.LastStep > before.LastStep && p.LastStepAt.After(before.LastStepAt)
		last = strings.Join(states, ", ")
		if advanced {
			last += fmt.Sprintf("; steps advance: %d → %d", before.LastStep, p.LastStep)
		} else {
			last += fmt.Sprintf("; no new step yet (last %d)", before.LastStep)
		}
		if len(gpus) > 0 {
			last += "; " + strings.Join(gpus, ", ")
		}
		if running && advanced && gpuBack {
			return last + fmt.Sprintf(" (after %s)", job.Ago(time.Since(start))), true
		}
	}
	return last + fmt.Sprintf(" (watched %s)", job.Ago(time.Since(start))), false
}
