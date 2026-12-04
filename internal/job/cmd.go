package job

import (
	"context"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/spf13/cobra"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/ui"
)

// Overview, when set (by main, to gpudx job's snapshot), is what `gpudx rank` prints
// without a rank number.
var Overview func(ctx context.Context, out report.Output) error

// NewRankCommand is `gpudx rank [N]`.
func NewRankCommand() *cobra.Command {
	var out report.Output
	var stack bool
	var pick int
	cmd := &cobra.Command{
		Use:     "rank [N]",
		Aliases: []string{"ranks"},
		GroupID: app.GroupAsk,
		Short:   "Rank ↔ PID ↔ GPU ↔ log map; everything about one rank: state, stack, GPU, last log lines",
		Long: `Without an argument: the job on this node at a glance, the same as gpudx job --once
(every rank's PID, process state, CPU, GPU and what it is doing, its last step, the log
files), with the odd one out marked.

With a rank number: everything about that rank. Who it is (PID, torchrun agent, GPU,
endpoint, pidfile, log file, Flight Recorder dump), its state now (process state and what
it means, the kernel function its threads wait in, CPU, signal handlers), its GPU, its
last step and last log lines, and its Python stack.

How gpudx finds things: ranks by RANK/LOCAL_RANK/WORLD_SIZE in /proc/<pid>/environ (only
those and a few other launcher variables are ever read); the GPU from nvidia-smi, the
/dev/nvidiaN files the process holds open, or CUDA_VISIBLE_DEVICES/LOCAL_RANK; the log by
following its stdout through pipes (torchrun, tee) to the file; endpoints from its
listening sockets (/proc/net/tcp), probed with an HTTP GET that waits at most 0.4 s
(not at all for a stopped process).

Stacks: py-spy when installed and permitted. Otherwise --stack sends SIGUSR1, but only
if the process has a SIGUSR1 handler (faulthandler.register) — without one SIGUSR1 would
kill it — and reads the dump the handler writes to the rank's log. Nothing else ever
signals a process.`,
		Example: `  gpudx rank                 # every rank on this node; the odd one out is marked
  gpudx rank 2               # everything about rank 2
  gpudx rank 2 --stack       # + its Python stack via SIGUSR1 (faulthandler) if py-spy is missing
  gpudx rank 1 --job 2       # two jobs on this node: rank 1 of the second (as gpudx job numbers them)
  gpudx rank --json | jq '.sections[0].data.ranks[] | {rank, pid, state}'`,
		Args: cobra.MaximumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			ctx := cmd.Context()
			if len(args) == 0 && Overview != nil && pick == 0 {
				return Overview(ctx, out)
			}
			j, err := DiscoverWith(ctx, Options{Pick: pick})
			if len(args) == 0 {
				doc := report.New("Ranks")
				doc.Command = "gpudx rank"
				sec := Section(j, err)
				if err == nil {
					doc.Subtitle, sec.Summary = Describe(j)+JobOf(j), ""
				}
				doc.Add(sec)
				return report.Emit(doc, out)
			}
			n, perr := strconv.Atoi(args[0])
			if perr != nil {
				return fmt.Errorf("rank must be a number, got %q", args[0])
			}
			if err != nil {
				if errors.Is(err, ErrNoJob) {
					return fmt.Errorf("%v; for a finished job use: gpudx logs search --rank %d LOGS", err, n)
				}
				return err
			}
			doc, err := RankDoc(ctx, j, n, stack)
			if err != nil {
				return err
			}
			return report.Emit(doc, out)
		},
	}
	cmd.Flags().BoolVar(&stack, "stack", false, "if py-spy is missing, send SIGUSR1 (only when the rank handles it) and read the faulthandler dump from its log")
	AddJobFlag(cmd, &pick)
	out.AddFlags(cmd)
	return cmd
}

// AddJobFlag registers --job N: which job to look at when several run on this node (its
// number as gpudx job lists them, or the PID of its launcher or of a rank).
func AddJobFlag(cmd *cobra.Command, pick *int) {
	cmd.Flags().IntVar(pick, "job", 0, "with several jobs on this node: which one (its number in gpudx job, or a launcher or rank PID)")
}

// JobOf is " · job 1 of 2" when several jobs run on this node, else "".
func JobOf(j *Job) string {
	if j == nil || j.JobsOnNode < 2 {
		return ""
	}
	return fmt.Sprintf(" · job %d of %d", j.Index, j.JobsOnNode)
}

// RankDoc is everything about one rank.
func RankDoc(ctx context.Context, j *Job, n int, signal bool) (*report.Doc, error) {
	r := j.Rank(n)
	if r == nil {
		var have []int
		for _, x := range j.Ranks {
			have = append(have, x.Rank)
		}
		for _, m := range j.Missing {
			if m.Rank == n {
				return nil, fmt.Errorf("rank %d should run on this node (local rank %d) but has no process: it exited; see its last lines with gpudx logs search --rank %d %s", n, m.LocalRank, n, strings.Join(j.Logs, " "))
			}
		}
		if j.JobsOnNode > 1 {
			return nil, fmt.Errorf("rank %d is not in job %d of %d on this node (its ranks: %s); --job N picks another (gpudx job lists them)", n, j.Index, j.JobsOnNode, ui.Ranks(have))
		}
		return nil, fmt.Errorf("rank %d is not on this node (ranks here: %s)", n, ui.Ranks(have))
	}
	doc := report.New(fmt.Sprintf("Rank %d", n))
	doc.Command = fmt.Sprintf("gpudx rank %d", n)
	sub := []string{fmt.Sprintf("PID %d", r.PID)}
	if j.Host != "" {
		sub = append(sub, "on "+j.Host)
	}
	if r.GPU != nil {
		sub = append(sub, fmt.Sprintf("GPU %d", r.GPU.Index))
	}
	doc.Subtitle = strings.Join(sub, " · ") + JobOf(j)

	var lf *LogFacts
	if r.Log != nil && r.Log.Path != "" {
		lf, _ = ReadLog(r.Log.Path)
	}

	// Verdict: what sets this rank apart, and its progress.
	v := &report.Section{ID: "verdict", Title: "Verdict"}
	anoms := Anomalies(j)
	for _, a := range anoms {
		if a.Rank == n {
			v.Add(report.Finding{Severity: a.Severity, Area: "job", Title: a.Text, Detail: a.Detail, Evidence: []report.Evidence{a.Evidence}})
		}
	}
	if odd := Odd(anoms); odd != nil && odd.Rank != n {
		v.Add(report.Finding{Severity: report.Info, Area: "job", Title: fmt.Sprintf("rank %s is the odd one out, not this one", intOr(odd.Rank)),
			Detail: odd.Reasons[0].Text, Next: []report.Step{{Text: "look at it", Cmd: "gpudx rank " + intOr(odd.Rank)}}})
	}
	if len(v.Findings) == 0 {
		v.Add(report.Finding{Severity: report.OK, Area: "job", Title: fmt.Sprintf("rank %d looks like the others", n)})
	}
	v.Notes = append(v.Notes, j.Notes...) // which job of several (--job N picks another), stray contexts, leftovers

	// Identity.
	id := &report.Section{ID: "identity", Title: "Identity"}
	world := "?"
	if r.World > 0 {
		world = strconv.Itoa(r.World)
	}
	id.QA = append(id.QA, report.QA{Q: "rank", A: fmt.Sprintf("%d (local %s) of %s", r.Rank, intOr(r.LocalRank), world)})
	pid := fmt.Sprintf("%d", r.PID)
	if len(r.NSpid) > 1 {
		pid += fmt.Sprintf(" (in its container: %d)", r.NSpid[len(r.NSpid)-1])
	}
	if r.HostPID > 0 && r.HostPID != r.PID {
		pid += fmt.Sprintf(" · nvidia-smi shows host PID %d", r.HostPID)
	}
	if len(r.Workers) > 0 {
		pid += fmt.Sprintf(" · %d worker process(es) %s", len(r.Workers), ui.Ranks(r.Workers))
	}
	id.QA = append(id.QA, report.QA{Q: "PID", A: pid})
	if j.Agent != nil {
		id.QA = append(id.QA, report.QA{Q: "agent", A: fmt.Sprintf("PID %d %s", j.Agent.PID, trunc(j.Agent.Cmd, 70))})
	}
	id.QA = append(id.QA, report.QA{Q: "command", A: trunc(r.Cmd, 90)})
	if j.Host != "" {
		id.QA = append(id.QA, report.QA{Q: "host", A: j.Host})
	}
	if r.GPU != nil {
		g := r.GPU
		a := fmt.Sprintf("GPU %d · %s · bus %s", g.Index, g.UUID, g.BusID)
		if cvd := r.Env["CUDA_VISIBLE_DEVICES"]; cvd != "" {
			a += " · CUDA_VISIBLE_DEVICES=" + cvd
		}
		id.QA = append(id.QA, report.QA{Q: "GPU", A: a, Evidence: []report.Evidence{{Source: r.GPUSource, Note: gpuHow(r)}}})
	} else {
		id.QA = append(id.QA, report.QA{Q: "GPU", A: "unknown", Severity: report.Warn})
	}
	if len(r.Endpoints) > 0 {
		var es []string
		other := 0
		for _, e := range r.Endpoints {
			if !e.Probed && e.Name == "" {
				other++
				continue
			}
			es = append(es, endpointText(e))
		}
		if other > 0 {
			es = append(es, fmt.Sprintf("+%d other listening port(s), not probed (NCCL bootstrap and the like)", other))
		}
		sev := report.None
		if e := r.Endpoint(); e != nil && !e.Answers() {
			sev = report.Bad
		}
		id.QA = append(id.QA, report.QA{Q: "endpoints", A: strings.Join(es, " · "), Severity: sev})
	}
	if r.Pidfile != "" {
		id.QA = append(id.QA, report.QA{Q: "pidfile", A: r.Pidfile})
	}
	if r.Log != nil {
		a := r.Log.Via
		if r.Log.Path != "" {
			a = r.Log.Path + "  (" + r.Log.Via + ")"
		}
		id.QA = append(id.QA, report.QA{Q: "log", A: a})
	}
	if r.FRDump != "" {
		a := r.FRDump
		if r.FRDumpExists {
			a += " (written)"
		} else {
			a += " (not written yet: the dump is written when a collective times out)"
		}
		id.QA = append(id.QA, report.QA{Q: "FR dump", A: a})
	}

	// State now.
	st := &report.Section{ID: "state", Title: "State now"}
	sev := report.None
	if c := StateCell(r); c.Severity != report.None {
		sev = c.Severity
	}
	st.QA = append(st.QA, report.QA{Q: "state", A: r.State + ": " + r.StateMeaning, Severity: sev,
		Evidence: []report.Evidence{{Source: fmt.Sprintf("/proc/%d/stat", r.PID), At: j.At}}})
	if r.Wchan != "" {
		st.QA = append(st.QA, report.QA{Q: "waits in", A: wchanText(r.Wchan, r.State) + " (main thread)"})
	}
	st.QA = append(st.QA, report.QA{Q: "CPU", A: CPUText(r.CPU) + " of one core (sampled over 0.5 s)"})
	threads := ThreadSummary(r)
	var waits []string
	for i, w := range r.ThreadWaits {
		if i >= 4 {
			waits = append(waits, fmt.Sprintf("+%d more", len(r.ThreadWaits)-4))
			break
		}
		s := fmt.Sprintf("%d× %s", w.Count, orRunning(w.Wchan))
		if w.Meaning != "" {
			s += " (" + w.Meaning + ")"
		}
		waits = append(waits, s)
	}
	st.QA = append(st.QA, report.QA{Q: "threads", A: threads})
	if len(waits) > 0 {
		st.QA = append(st.QA, report.QA{Q: "thread waits", A: strings.Join(waits, " · ")})
	}
	sig := "no SIGUSR1 handler: `kill -USR1` would kill it (use py-spy)"
	sigSev := report.None
	if r.SigUSR1 {
		sig = fmt.Sprintf("SIGUSR1 is handled (faulthandler?): `kill -USR1 %d` dumps its stacks to its log without stopping it", r.PID)
		if r.State == "T" {
			sig += " (once it runs again)"
		}
	} else if r.SigUSR1Ign {
		sig = "SIGUSR1 is ignored"
	}
	st.QA = append(st.QA, report.QA{Q: "signals", A: sig, Severity: sigSev})
	if !r.Started.IsZero() {
		st.QA = append(st.QA, report.QA{Q: "started", A: fmt.Sprintf("%s UTC (%s ago) · RSS %s", r.Started.UTC().Format("15:04:05"), Ago(j.At.Sub(r.Started)), ui.Bytes(r.RSSBytes))})
	}

	// GPU now.
	gs := &report.Section{ID: "gpu", Title: "GPU now"}
	if g := r.GPU; g != nil {
		a := ActivityText(g)
		if !math.IsNaN(g.LimitW) {
			a += fmt.Sprintf(" of %.0f W", g.LimitW)
		}
		if !math.IsNaN(g.MemMiB) {
			a += " · " + ui.Bytes(g.MemMiB*1024*1024) + " used"
		}
		gs.QA = append(gs.QA, report.QA{Q: fmt.Sprintf("GPU %d", g.Index), A: a, Severity: report.FromLevel(g.Activity.Level),
			Evidence: []report.Evidence{{Source: "nvidia-smi -q -x", At: j.At, Note: g.Activity.Reason}}})
	} else {
		gs.Skipped = "no GPU mapped to this rank"
	}

	// Log.
	ls := &report.Section{ID: "log", Title: "Log"}
	switch {
	case lf == nil && (r.Log == nil || r.Log.Path == ""):
		ls.Skipped = "no log file found for this rank"
		if r.Log != nil {
			ls.Skipped += ": its output goes to " + r.Log.Via
		}
	case lf == nil:
		ls.Skipped = "could not read " + r.Log.Path
	default:
		ls.Source(lf.Path)
		rl := lf.Ranks[n]
		prog := StepProgress(j, lf, j.At)
		if rl != nil && rl.LastStep >= 0 {
			a := fmt.Sprintf("step %d at %s UTC, %s ago", rl.LastStep, rl.LastStepAt.UTC().Format("15:04:05"), Ago(j.At.Sub(rl.LastStepAt)))
			if rl.Interval > 0 {
				a += fmt.Sprintf(" (logged every %s", Secs(rl.Interval))
				if rl.StepsPer > 0 {
					a += fmt.Sprintf(", every %d steps", rl.StepsPer)
				}
				a += ")"
			}
			sev := report.None
			if rl.Interval > 0 && j.At.Sub(rl.LastStepAt) > 5*rl.Interval && j.At.Sub(rl.LastStepAt) > 30*time.Second {
				sev = report.Bad
			}
			ls.QA = append(ls.QA, report.QA{Q: "last step", A: a, Severity: sev,
				Evidence: []report.Evidence{{Source: fmt.Sprintf("%s:%d", filepath.Base(lf.Path), rl.LastLine)}}})
		} else {
			ls.QA = append(ls.QA, report.QA{Q: "last step", A: "no step lines for this rank in the log tail"})
		}
		if e := r.Endpoint(); e != nil && e.Metrics != nil && !math.IsNaN(e.Metrics.LastStep) {
			a := fmt.Sprintf("step %.0f", e.Metrics.LastStep)
			if !math.IsNaN(e.Metrics.LastStepAt) {
				at := time.Unix(0, int64(e.Metrics.LastStepAt*1e9))
				a += fmt.Sprintf(" at %s UTC, %s ago", at.UTC().Format("15:04:05"), Ago(j.At.Sub(at)))
			}
			if e.Metrics.Phase != "" {
				a += " · phase " + e.Metrics.Phase
			}
			ls.QA = append(ls.QA, report.QA{Q: "metrics", A: a, Evidence: []report.Evidence{{Source: fmt.Sprintf("GET :%d/metrics", e.Port)}}})
		}
		if prog.LastStep >= 0 && rl != nil && rl.LastStep >= 0 && rl.LastStep < prog.PerRank[maxRank(prog.PerRank)] {
			ls.QA = append(ls.QA, report.QA{Q: "the others", A: fmt.Sprintf("up to step %d", prog.PerRank[maxRank(prog.PerRank)]), Severity: report.Warn})
		}
		if lf.Timeout > 0 {
			ls.QA = append(ls.QA, report.QA{Q: "NCCL timeout", A: fmt.Sprintf("%s (%s)", Ago(lf.Timeout), lf.TimeoutSrc)})
		}
		if rl != nil && len(rl.Tail) > 0 {
			ls.Notes = append(ls.Notes, fmt.Sprintf("last %d line(s) of rank %d:", len(rl.Tail), n))
			for _, l := range rl.Tail {
				ls.Notes = append(ls.Notes, "  "+trunc(l, 160))
			}
		}
	}

	// Stack.
	ss := &report.Section{ID: "stack", Title: "Stack"}
	stk := GetStack(ctx, r, StackOptions{Signal: signal})
	ss.Data = stk
	if stk.Source == "" {
		f := report.Finding{Severity: report.Info, Area: "job", Title: "no stack: " + stk.Why, Detail: "py-spy: " + stk.PySpy}
		if r.SigUSR1 && !signal && r.State != "T" {
			f.Next = append(f.Next, report.Step{Text: "dump its Python stacks to its log (faulthandler, does not stop it)", Cmd: fmt.Sprintf("gpudx rank %d --stack", n), Changes: true})
		}
		if r.State == "T" {
			f.Next = append(f.Next, report.Step{Text: "it is frozen: resume it (then its stack and steps come back)", Cmd: fmt.Sprintf("kill -CONT %d", r.PID), Changes: true})
		}
		ss.Add(f)
	} else {
		ss.Summary = stk.Source
		if stk.Signal {
			doc.Actions = append(doc.Actions, report.Action{At: j.At, What: fmt.Sprintf("sent SIGUSR1 to rank %d (faulthandler stack dump)", n), Cmd: stk.Cmd, Result: "stack read from " + r.Log.Path})
		}
		ss.Add(report.Finding{Severity: report.Info, Area: "job", Title: "main thread in " + stk.Summary})
		ss.AddTable(StackTable(stk, 12))
	}

	doc.Add(v, id, st, gs, ls, ss)
	return doc, nil
}

// StackTable lists the main thread's frames, innermost first, then one line per other thread.
func StackTable(s Stack, maxFrames int) *report.Table {
	t := report.NewTable("THREAD", "FRAME", "WHERE")
	main := MainThread(s.Threads)
	if main != nil {
		for i, f := range main.Frames {
			if i >= maxFrames {
				t.Row("", fmt.Sprintf("… %d more", len(main.Frames)-maxFrames), "")
				break
			}
			th := ""
			if i == 0 {
				th = threadName(*main)
			}
			c := report.C(report.None, f.Func)
			if !isLib(f.File) {
				c.Severity = report.Info
			}
			t.RowCells(report.C(report.None, th), c, report.C(report.None, fmt.Sprintf("%s:%d", shortPath(f.File), f.Line)))
		}
	}
	for _, th := range s.Threads {
		if main != nil && th.ID == main.ID {
			continue
		}
		top := "-"
		if len(th.Frames) > 0 {
			top = fmt.Sprintf("%s (%s:%d)", th.Frames[0].Func, filepath.Base(th.Frames[0].File), th.Frames[0].Line)
		}
		t.Row(threadName(th), top, "")
	}
	return t
}

func threadName(t Thread) string {
	n := t.Name
	if n == "" {
		n = t.ID
	}
	if t.Current {
		n += " (current)"
	}
	return n
}

func shortPath(p string) string {
	if i := strings.Index(p, "site-packages/"); i >= 0 {
		return p[i+len("site-packages/"):]
	}
	if i := strings.LastIndex(p, "/lib/python3"); i >= 0 {
		if j := strings.Index(p[i+1:], "/"); j >= 0 {
			if k := strings.Index(p[i+1+j+1:], "/"); k >= 0 {
				return p[i+1+j+1:]
			}
		}
	}
	return filepath.Base(p)
}

func gpuHow(r *Rank) string {
	switch {
	case r.GPUSource == "nvidia-smi":
		return "nvidia-smi lists this PID on the GPU"
	case strings.HasPrefix(r.GPUSource, "/dev/nvidia") && r.GPUNote != "":
		return r.GPUNote + " (the minor number is nvidia-smi's minor_number)"
	case strings.HasPrefix(r.GPUSource, "/dev/nvidia"):
		return "the process holds " + r.GPUSource + " open (the minor number is nvidia-smi's minor_number)"
	case r.GPUSource == "CUDA_VISIBLE_DEVICES":
		return "inferred from CUDA_VISIBLE_DEVICES and LOCAL_RANK"
	case r.GPUSource == "LOCAL_RANK":
		return "inferred from LOCAL_RANK (torchrun's cuda:LOCAL_RANK convention)"
	}
	return ""
}

func endpointText(e Endpoint) string {
	s := fmt.Sprintf(":%d", e.Port)
	switch {
	case e.Name != "":
		s += " " + e.Name
	case !e.Probed:
		s += " (not probed)"
	case e.Answers():
		s += fmt.Sprintf(" answers (HTTP %d", e.Probe.Status)
		if e.Probe.Latency > 0 {
			s += fmt.Sprintf(", %d ms", e.Probe.Latency.Milliseconds())
		}
		s += ")"
		if e.Metrics != nil {
			s += " metrics"
		}
	default:
		s += " ✗ " + e.Probe.Err
	}
	return s
}

func orRunning(w string) string {
	if w == "" {
		return "running"
	}
	return w
}

func maxRank(m map[int]int) int {
	best, v := -1, -1
	for r, s := range m {
		if s > v || (s == v && r < best) {
			best, v = r, s
		}
	}
	return best
}

func trunc(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n-1]) + "…"
}
