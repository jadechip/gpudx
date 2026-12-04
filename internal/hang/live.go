package hang

import (
	"context"
	"fmt"
	"math"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/health"
	"github.com/jadechip/gpudx/internal/insight"
	"github.com/jadechip/gpudx/internal/job"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/ui"
)

// QAItem is one of the five questions (Stuck? Who? Where? Sick? Back?).
type QAItem = report.QA

func jobRanks(j *job.Job) []int {
	var out []int
	for _, r := range j.Ranks {
		out = append(out, r.Rank)
	}
	for _, m := range j.Missing {
		if m.Rank >= 0 {
			out = append(out, m.Rank)
		}
	}
	sort.Ints(out)
	return out
}

// fillLive copies a rank's live process state into its signature.
func fillLive(s *RankSig, j *job.Job, gpus []GPUState) {
	s.Live = true
	r := j.Rank(s.Rank)
	if r == nil {
		for _, m := range j.Missing {
			if m.Rank == s.Rank {
				s.Missing, s.State = true, "missing"
			}
		}
		return
	}
	s.PID, s.State, s.CPU, s.Wchan, s.Host = r.PID, r.State, r.CPU, r.Wchan, j.Host
	s.InDriver = r.InDriver()
	if e := r.Endpoint(); e != nil {
		s.Endpoint = fmt.Sprintf(":%d", e.Port)
		s.Silent = !e.Answers()
		if m := e.Metrics; m != nil {
			if !math.IsNaN(m.LastStep) {
				s.LastStep = int(m.LastStep)
			}
			s.Phase = m.Phase
		}
	}
	if r.GPU != nil {
		for i := range gpus {
			if gpus[i].Index == r.GPU.Index {
				s.GPU = &gpus[i]
			}
		}
		s.GPUUUID, s.BusID = r.GPU.UUID, r.GPU.BusID
		s.MapSource = r.GPUSource
	}
}

// live adds what only a running job can tell: progress (steps), process states, the
// odd one out, and the five questions.
func live(ctx context.Context, rep *Report, in Inputs) {
	j := in.Job
	rep.Notes = append(append([]string(nil), j.Notes...), rep.Notes...) // which job of several, leftovers, stray contexts
	rep.Sources = append(rep.Sources, fmt.Sprintf("/proc: %d rank process(es)", len(j.Ranks)))
	lf := in.Log
	if lf == nil && len(j.Logs) > 0 {
		lf, _ = job.ReadLog(j.Logs[0])
	}
	if lf != nil {
		rep.Log = lf
		rep.Sources = append(rep.Sources, "log "+lf.Path+" (found by following the ranks' stdout)")
		for _, s := range rep.Ranks {
			if rl := lf.Ranks[s.Rank]; rl != nil && s.LastStep < 0 {
				s.LastStep = rl.LastStep
			}
		}
	}
	if j.FRStale {
		rep.Notes = append(rep.Notes, fmt.Sprintf("Flight Recorder dumps in %s predate these processes (an earlier attempt): not used; read them with gpudx fr %s", filepath.Dir(j.FRPrefix), filepath.Dir(j.FRPrefix)))
	}
	prog := job.StepProgress(j, rep.Log, j.At)
	rep.Progress = &prog
	rep.Stuck = stuckness(prog)
	rep.Starting = job.Starting(j, prog)
	if rep.Starting {
		rep.Stuck = "starting"
	}
	// A rank in D state inside the NVIDIA driver: CUDA init while the job starts up (no
	// step in this attempt yet), else a wedged GPU or driver. The log decides here.
	rep.Anoms = nil
	for _, a := range job.Anomalies(j) {
		if r := j.Rank(a.Rank); r != nil && r.State == "D" && r.InDriver() && (a.Kind == "io" || a.Kind == "starting") {
			a = job.DriverAnomaly(j, r, rep.Starting)
		}
		rep.Anoms = append(rep.Anoms, a)
	}
	sort.SliceStable(rep.Anoms, func(a, b int) bool { return rep.Anoms[a].Priority > rep.Anoms[b].Priority })
	rep.Odd = job.Odd(rep.Anoms)
	switch {
	case rep.Odd == nil:
	case rep.Starting && !gone(rep.Odd) && rep.Odd.Reasons[0].Kind != "cpu-idle":
		// Start-up noise: a quiet endpoint or GPU, storage I/O while loading. Ranks that
		// are idle while the others spin (NCCL connect retries) are no noise.
		rep.Odd = nil
	case rep.Stuck == "no" && !strongOdd(rep.Odd):
		rep.Odd = nil // a healthy job with some variance between ranks
	}

	frDecides := rep.PGRep != nil && (rep.PGRep.Culprit != nil || rep.PGRep.Desync != nil || rep.PGRep.Stuck != nil)
	if !frDecides {
		for _, s := range rep.Ranks {
			switch {
			case rep.Odd != nil && contains(rep.Odd.Ranks(), s.Rank):
				s.Role = "culprit"
			case s.Missing || s.State == "Z" || s.State == "X":
				s.Role = "gone"
			case rep.Odd != nil:
				s.Role = "victim"
			case rep.Stuck == "yes":
				s.Role = "stuck"
			default:
				s.Role = "ok"
			}
		}
	}
	rep.QA = answers(ctx, rep, in)
}

func strongOdd(o *job.OddOneOut) bool {
	for _, a := range o.Reasons {
		switch a.Kind {
		case "missing", "exited", "stopped", "io", "no-answer":
			return true
		}
	}
	return false
}

// gone: the odd one out has no running process (missing, exited, stopped), which no
// start-up explains.
func gone(o *job.OddOneOut) bool {
	switch o.Reasons[0].Kind {
	case "missing", "exited", "stopped":
		return true
	}
	return false
}

// stuckness: yes (no step for much longer than usual), slow, no, or unknown.
func stuckness(p job.Progress) string {
	if p.LastStepAt.IsZero() {
		return "unknown"
	}
	thr := 2 * time.Minute
	if p.Interval > 0 {
		thr = max(5*p.Interval, 30*time.Second)
	}
	switch {
	case p.Since > thr:
		return "yes"
	case p.Interval > 0 && p.LastGap > 2*p.Interval && p.LastGap > 10*time.Second:
		return "slow"
	}
	return "no"
}

// liveVerdict names a culprit class from its process state; false when the GPU
// activity rules should decide instead.
func liveVerdict(c *Class) bool {
	s := c.Rep
	switch {
	case s.Missing:
		c.Verdict, c.Level = "CULPRIT, missing", ui.Bad
		c.Explanation = "no process on this node: it exited or crashed, and the others wait for it"
	case s.State == "T" || s.State == "t":
		c.Verdict, c.Level = "CULPRIT, stopped", ui.Bad
		c.Explanation = "frozen by a signal (state T): it never reached the next collective, so the others wait in theirs"
	case s.State == "Z" || s.State == "X":
		c.Verdict, c.Level = "CULPRIT, exited", ui.Bad
		c.Explanation = "the process has exited (zombie)"
	case s.State == "D" && s.InDriver:
		c.Verdict, c.Level = "CULPRIT, stuck in the driver", ui.Bad
		c.Explanation = "blocked inside the NVIDIA driver (state D): the GPU or driver is wedged (check gpudx xid / dmesg)"
	case s.State == "D":
		c.Verdict, c.Level = "CULPRIT, blocked on I/O", ui.Bad
		c.Explanation = "blocked in the kernel (state D), usually storage or a network filesystem"
	default:
		return false
	}
	return true
}

// liveHeadlines adds the culprit headline when Flight Recorder did not decide.
func liveHeadlines(rep *Report, culprits []*Class) {
	if rep.Job == nil {
		return
	}
	pg := rep.PGRep
	if pg != nil && (pg.Culprit != nil || pg.Desync != nil || pg.Stuck != nil) {
		return
	}
	if rep.Odd == nil {
		switch rep.Stuck {
		case "yes":
			allSpin := len(rep.Classes) > 0
			for _, c := range rep.Classes {
				if c.Rep.GPU == nil || c.Rep.GPU.Verdict.Activity != insight.Spin {
					allSpin = false
				}
			}
			if allSpin && soloRank(rep) {
				rep.add(ui.Bad, "Stuck on the GPU: a kernel that never finishes",
					"the only rank's GPU is busy at low power (spinning), and with world size 1 there is no peer to wait for: not a collective, not the fabric",
					"check `gpudx health` and `gpudx xid`; restart the job (it resumes from its latest checkpoint); `gpudx hang --stacks` shows where the CPU side waits")
				break
			}
			d := "no rank stands out (same process state, GPU activity and endpoint health)"
			if allSpin {
				d = "every GPU spins inside a collective and nobody is missing: either a mismatched collective (a desync bug) or the fabric (NCCL transport, a link, a GPU)"
				if fr := frWhen(rep); fr != "" {
					d += "\n" + fr
				}
			}
			rep.add(ui.Bad, "Stuck, and every rank looks the same", d, "check `gpudx health` and `gpudx comm`; `gpudx hang --stacks` shows where each rank waits")
		case "no":
			rep.Findings = append([]Finding{{Level: ui.Good, Severity: ui.Good.String(), Text: "Training is progressing: no hang"}}, rep.Findings...)
		case "starting":
			rep.Findings = append([]Finding{{Level: ui.Info, Severity: ui.Info.String(), Text: "Starting up: no step logged yet in this attempt, not a hang",
				Detail: "CUDA init, rendezvous and data loading come first; ranks in D state inside the NVIDIA driver, idle GPUs and quiet endpoints are normal now",
				Hint:   "gpudx progress --wait follows the first steps"}}, rep.Findings...)
		}
		return
	}
	o := rep.Odd
	var s *RankSig
	for _, x := range rep.Ranks {
		if x.Rank == o.Rank {
			s = x
		}
	}
	head := "Culprit: " + o.Reasons[0].Text
	if s != nil && s.GPU != nil && !s.Missing {
		head += fmt.Sprintf(", and its GPU %d is %s (%s, %.0f W)", s.GPU.Index, s.GPU.Verdict.Activity, ui.Pct(s.GPU.UtilPct), s.GPU.PowerW)
	}
	var det []string
	for _, a := range o.Reasons[1:] {
		det = append(det, a.Text)
	}
	if len(culprits) > 0 && culprits[0].Explanation != "" {
		det = append(det, culprits[0].Explanation)
	}
	f := Finding{Level: ui.Bad, Severity: ui.Bad.String(), Text: head, Detail: strings.Join(det, "\n")}
	for _, a := range o.Reasons {
		f.Evidence = append(f.Evidence, a.Evidence)
	}
	others := false // a survivor to resume the job with
	for _, x := range rep.Ranks {
		others = others || (x.Rank != o.Rank && !x.Missing && x.State != "Z" && x.State != "X")
	}
	if s != nil && (s.State == "T" || s.State == "t") && s.PID > 0 && others {
		f.Steps = append(f.Steps,
			report.Step{Text: "resume the stopped rank, then check that steps come back", Cmd: "gpudx hang --resume", Changes: true},
			report.Step{Text: "or by hand", Cmd: fmt.Sprintf("kill -CONT %d", s.PID), Changes: true})
	} else if s != nil && s.PID > 0 && s.State != "T" && s.State != "t" {
		f.Steps = append(f.Steps, report.Step{Text: "see where it is stuck (py-spy, or SIGUSR1 where a faulthandler is installed)", Cmd: "gpudx hang --stacks", Changes: true})
	}
	f.Steps = append(f.Steps, report.Step{Text: "check that training steps again", Cmd: "gpudx progress --wait"})
	rep.Findings = append([]Finding{f}, rep.Findings...)
}

// answers computes the five questions.
func answers(ctx context.Context, rep *Report, in Inputs) []report.QA {
	return []report.QA{qStuck(rep), qWho(rep), qWhere(rep), qSick(ctx, rep, in), qBack(rep)}
}

func at(t time.Time) string { return t.UTC().Format("15:04:05") }

func qStuck(rep *Report) report.QA {
	p := rep.Progress
	q := report.QA{Q: "Stuck?"}
	if rep.Stuck == "starting" {
		return startingQA(rep)
	}
	if p == nil || p.LastStepAt.IsZero() {
		q.A, q.Severity = "unknown: no step lines in the log and no metrics endpoint with a step counter", report.Warn
		if rep.Odd != nil && strongOdd(rep.Odd) {
			q.A = "probably: " + rep.Odd.Reasons[0].Text + " (no step counter to confirm)"
		}
		return q
	}
	if rep.Stuck == "starting" {
		return startingQA(rep)
	}
	ev := report.Evidence{Source: p.Source, At: p.LastStepAt, Measured: fmt.Sprintf("last step %d", p.LastStep)}
	if p.Estimated {
		ev.Note = "the step lines have no timestamps: dated by when the last one appeared (the log's last write)"
	}
	norm := ""
	if p.Interval > 0 {
		norm = fmt.Sprintf(" (normally every %s)", job.Secs(p.Interval))
		ev.Expected = "a logged step every " + job.Secs(p.Interval)
	}
	switch rep.Stuck {
	case "yes":
		q.A = fmt.Sprintf("yes: no step for %s%s; last step %d at %s", job.Ago(p.Since), norm, p.LastStep, at(p.LastStepAt))
		q.Severity = report.Bad
	case "slow":
		q.A = fmt.Sprintf("slow: the last logged steps were %s apart%s; last step %d %s ago", job.Secs(p.LastGap), norm, p.LastStep, job.Ago(p.Since))
		q.Severity = report.Warn
	default:
		q.A = fmt.Sprintf("no: last step %d %s ago%s", p.LastStep, job.Ago(p.Since), norm)
		q.Severity = report.OK
	}
	q.Evidence = []report.Evidence{ev}
	return q
}

// startingQA is Stuck? for a job starting up: "starting: CUDA is initialising the GPUs
// (inside the NVIDIA driver) · restart 1, ranks up 3s, no step logged yet in this attempt".
func startingQA(rep *Report) report.QA {
	j := rep.Job
	q := report.QA{Q: "Stuck?", Severity: report.Info}
	age := j.At.Sub(j.Started())
	clock := fmt.Sprintf("starting for %s (counts as stuck after %s)", job.Ago(age), shortDur(job.StartupWindow))
	what := "no step logged yet in this attempt"
	if j.RestartCount > 0 {
		what = fmt.Sprintf("restart %d, %s", j.RestartCount, what)
	}
	driver := false
	for _, r := range j.Ranks {
		driver = driver || r.InDriver()
	}
	switch {
	case rep.Odd != nil:
		q.A, q.Severity = "probably: "+rep.Odd.Reasons[0].Text+" ("+clock+")", report.Warn
		if gone(rep.Odd) {
			q.Severity = report.Bad
		}
	case driver:
		q.A = clock + ": CUDA is initialising the GPUs (inside the NVIDIA driver); " + what
	default:
		q.A = clock + ": " + what + " (CUDA init, rendezvous, data loading)"
	}
	if p := rep.Progress; p != nil && !p.LastStepAt.IsZero() {
		q.Evidence = []report.Evidence{{Source: p.Source, At: p.LastStepAt, Measured: fmt.Sprintf("last step %d, before these ranks started (%s)", p.LastStep, at(j.Started()))}}
	}
	return q
}

// shortDur is "2m" for whole minutes, else job.Ago.
func shortDur(d time.Duration) string {
	if d >= time.Minute && d%time.Minute == 0 {
		return fmt.Sprintf("%dm", int(d.Minutes()))
	}
	return job.Ago(d)
}

func rankRef(rep *Report, r int) string {
	s := fmt.Sprintf("rank %d", r)
	var extra []string
	for _, x := range rep.Ranks {
		if x.Rank == r {
			if x.PID > 0 {
				extra = append(extra, fmt.Sprintf("PID %d", x.PID))
			}
			if x.GPU != nil {
				extra = append(extra, fmt.Sprintf("GPU %d", x.GPU.Index))
			}
		}
	}
	if len(extra) > 0 {
		s += " (" + strings.Join(extra, ", ") + ")"
	}
	return s
}

// victimsText says what the other ranks are doing: "ranks 0,1,3 waiting in all-reduce".
func victimsText(rep *Report, culprits []int) string {
	var vs, gone []int
	phases := map[string]int{}
	spin := 0
	for _, s := range rep.Ranks {
		if contains(culprits, s.Rank) {
			continue
		}
		if s.Missing || s.State == "Z" || s.State == "X" {
			gone = append(gone, s.Rank) // nobody waits in a process that is gone
			continue
		}
		vs = append(vs, s.Rank)
		if s.Phase != "" {
			phases[s.Phase]++
		}
		if s.GPU != nil && s.GPU.Verdict.Activity == insight.Spin {
			spin++
		}
	}
	exited := ""
	if len(gone) > 0 {
		exited = rankWord(gone) + " already exited"
	}
	if len(vs) == 0 {
		return exited
	}
	if exited != "" {
		exited = "; " + exited
	}
	who := rankWord(vs)
	return victimsWaiting(rep, who, vs, phases, spin) + exited
}

func victimsWaiting(rep *Report, who string, vs []int, phases map[string]int, spin int) string {
	if pg := rep.PGRep; pg != nil && pg.Culprit != nil {
		return fmt.Sprintf("%s waiting in #%d %s", who, pg.Culprit.Seq, pg.Culprit.Name)
	}
	if pg := rep.PGRep; pg != nil && pg.Desync != nil {
		return fmt.Sprintf("%s waiting in #%d %s", who, pg.Desync.Seq, pg.Desync.Majority.Name)
	}
	for ph, n := range phases {
		if n == len(vs) && (strings.Contains(ph, "allreduce") || strings.Contains(ph, "all_reduce")) {
			return who + " waiting in all-reduce (phase " + ph + ", GPUs spinning)"
		}
	}
	if spin == len(vs) {
		return who + " waiting in a collective (their GPUs spin: kernels resident, low power)"
	}
	if len(phases) == 1 {
		for ph := range phases {
			return who + " waiting (phase " + ph + ")"
		}
	}
	return who + " waiting"
}

func qWho(rep *Report) report.QA {
	q := report.QA{Q: "Who?"}
	pg := rep.PGRep
	var ev []report.Evidence
	switch {
	case pg != nil && pg.Desync != nil && !pg.Desync.Ambiguous:
		d := pg.Desync
		q.A = fmt.Sprintf("%s: called %s at collective #%d, the others %s; %s", rankRefs(rep, d.Culprits), frOp(d.Odd), d.Seq, frOp(d.Majority), victimsText(rep, d.Culprits))
		q.Severity = report.Bad
		ev = append(ev, report.Evidence{Source: "Flight Recorder dumps", Measured: fmt.Sprintf("#%d differs", d.Seq), Note: "the minority signature issued the extra collective"})
	case pg != nil && pg.Desync != nil:
		q.A = fmt.Sprintf("%s disagree at collective #%d and there is no majority: either side may be wrong", rankWord(pg.Desync.Suspects), pg.Desync.Seq)
		q.Severity = report.Bad
	case pg != nil && pg.Culprit != nil:
		q.A = fmt.Sprintf("%s: never joined collective #%d %s; %s", rankRefs(rep, pg.Culprit.Missing), pg.Culprit.Seq, pg.Culprit.Name, victimsText(rep, pg.Culprit.Missing))
		q.Severity = report.Bad
		ev = append(ev, report.Evidence{Source: "Flight Recorder dumps", Measured: fmt.Sprintf("%s missing from #%d", rankWord(pg.Culprit.Missing), pg.Culprit.Seq)})
	case rep.Odd != nil:
		o := rep.Odd
		reason := oddReason(rep, o.Reasons[0])
		who := rankRef(rep, o.Rank)
		switch {
		case len(o.Also) > 0:
			who = rankWord(o.Ranks())
		case o.Missing:
			who = fmt.Sprintf("rank %d", o.Rank)
		}
		q.A = who + ": " + reason
		if v := victimsText(rep, o.Ranks()); v != "" {
			q.A += "; " + v
		}
		q.Severity = report.Bad
		if rep.Stuck == "no" || (rep.Stuck == "starting" && !gone(o)) {
			q.Severity = report.Warn
		}
		for i, a := range o.Reasons {
			if i < 2 {
				ev = append(ev, a.Evidence)
			}
		}
	case rep.Stuck == "yes" && soloRank(rep):
		q.A, q.Severity = "rank 0, the only rank (world size 1): no peers, so no victims", report.Bad
	case rep.Stuck == "yes":
		q.A, q.Severity = "nobody stands out: same process state, GPU activity and endpoint health on every rank", report.Warn
		if rep.Incident != nil {
			for _, run := range rep.Incident.Runs {
				if run.Culprit != nil {
					q.A += fmt.Sprintf("; the log names rank %d", *run.Culprit)
				}
			}
		}
	default:
		q.A, q.Severity = "nobody: no rank stands out", report.OK
	}
	if rep.Incident != nil {
		for _, run := range rep.Incident.Runs {
			if run.Culprit != nil {
				ev = append(ev, report.Evidence{Source: "log analysis (gpudx logs timeline)", Measured: fmt.Sprintf("names rank %d", *run.Culprit)})
			}
		}
	}
	q.Evidence = ev
	return q
}

func rankRefs(rep *Report, rs []int) string {
	if len(rs) == 1 {
		return rankRef(rep, rs[0])
	}
	return rankWord(rs)
}

func oddReason(rep *Report, a job.Anomaly) string {
	switch a.Kind {
	case "io":
		for _, s := range rep.Ranks {
			if s.Rank == a.Rank && s.InDriver {
				return "stuck inside the NVIDIA driver (state D)"
			}
		}
		return "blocked on I/O (state D)"
	case "missing":
		return "no process (exited or crashed)"
	case "exited":
		return "process exited (zombie)"
	case "stopped":
		return "process stopped (state T)"
	case "no-answer":
		return "its endpoint stopped answering"
	case "gpu-idle":
		return "its GPU is idle while the others' are busy"
	case "cpu-idle":
		if i := strings.Index(a.Text, " uses "); i >= 0 {
			return "idle: " + a.Text[i+len(" uses "):] // "idle: 0% CPU (state S) while ranks 0,2 use ~96%"
		}
		return "idle on the CPU while the others spin"
	case "phase":
		return a.Text[strings.Index(a.Text, "is in ")+3:]
	}
	return a.Text
}

func qWhere(rep *Report) report.QA {
	q := report.QA{Q: "Where?"}
	pg := rep.PGRep
	if pg != nil && pg.Desync != nil {
		q.A, q.Severity = "in the training code: a collective issued on some ranks only (rank-dependent control flow, unequal batch counts or config); not the GPU or the fabric", report.Bad
		return q
	}
	var cul *RankSig
	culRanks := []int{}
	if pg != nil && pg.Culprit != nil {
		culRanks = pg.Culprit.Missing
	} else if rep.Odd != nil {
		culRanks = []int{rep.Odd.Rank}
	}
	for _, s := range rep.Ranks {
		if len(culRanks) > 0 && s.Rank == culRanks[0] {
			cul = s
		}
	}
	stack := ""
	if cul != nil && rep.Stacks != nil {
		if st := rep.Stacks[cul.Rank]; st != nil && st.Summary != "" {
			stack = "; stack: " + st.Summary
		}
	}
	if cul == nil {
		if rep.Stuck == "yes" {
			allSpin := len(rep.Ranks) > 0
			for _, s := range rep.Ranks {
				if s.GPU == nil || s.GPU.Verdict.Activity != insight.Spin {
					allSpin = false
				}
			}
			if allSpin && soloRank(rep) {
				q.A, q.Severity = "on the GPU: busy at low power with no peer to wait for (world size 1), so not a collective and not the fabric: "+
					"a kernel that never finishes (a spinning or deadlocked kernel); the CPU side blocks at its next wait for the GPU, "+
					"so a Python stack shows the waiter, not the kernel", report.Bad
				return q
			}
			if allSpin {
				q.A, q.Severity = "inside a collective on every rank, nobody missing: a mismatched collective (desync) or the fabric (NCCL transport, a link, a GPU)", report.Bad
				if fr := frWhen(rep); fr != "" {
					q.A += "; " + fr
				}
				return q
			}
			q.A, q.Severity = "unknown: no rank stands out; `gpudx hang --stacks` shows where each one waits", report.Warn
			return q
		}
		q.A, q.Severity = "nowhere: nothing is stuck", report.OK
		return q
	}
	act := insight.Activity("")
	gpu := ""
	if cul.GPU != nil {
		act = cul.GPU.Verdict.Activity
		gpu = fmt.Sprintf("GPU %d %s (%s, %.0f W)", cul.GPU.Index, act, ui.Pct(cul.GPU.UtilPct), cul.GPU.PowerW)
	}
	wait := ""
	if cul.Wchan != "" && cul.Wchan != "0" {
		wait = cul.Wchan
		if m := job.WchanMeaning(cul.Wchan, cul.State); m != "" {
			wait += " (" + m + ")"
		}
	}
	switch {
	case cul.Missing:
		q.A = "the process is gone: see its last log lines and exit code (gpudx logs timeline)"
	case cul.State == "T" || cul.State == "t":
		q.A = "stopped by a signal: the process is frozen (SIGSTOP, Ctrl-Z or a debugger), not in NCCL and not on the GPU"
		if gpu != "" {
			q.A += " (" + gpu + ")"
		}
		q.A += "; nothing inside it is broken"
	case cul.State == "D" && cul.InDriver:
		q.A = "inside the NVIDIA driver: the GPU or driver is wedged (check gpudx xid / dmesg)"
	case cul.State == "D":
		q.A = "I/O: blocked in the kernel"
		if wait != "" {
			q.A += " in " + wait
		}
		q.A += ": storage or a network filesystem"
	case act == insight.Compute:
		q.A = "GPU: busy at real power (" + gpu + "): a slow or hung kernel, or a straggler"
	case act == insight.Idle || act == "":
		q.A = "CPU side: "
		if gpu != "" {
			q.A += gpu + " and "
		}
		q.A += "the process waits"
		if wait != "" {
			q.A += " in " + wait
		}
		q.A += ": data loading, I/O, Python or a lock; not the GPU or the fabric"
	case act == insight.Spin:
		q.A = "inside a collective of its own (" + gpu + "): another process group?"
	}
	q.A += stack
	q.Severity = report.Bad
	if rep.Stuck == "no" {
		q.Severity = report.Warn
	}
	if cul.PID > 0 {
		q.Evidence = append(q.Evidence, report.Evidence{Source: fmt.Sprintf("/proc/%d/stat, /proc/%d/wchan", cul.PID, cul.PID), Measured: "state " + cul.State + ", wchan " + orDash(cul.Wchan)})
	}
	return q
}

// frWhen says when and where the Flight Recorder dumps that settle a desync-vs-fabric
// question will appear.
func frWhen(rep *Report) string {
	j := rep.Job
	if j == nil || j.FRPrefix == "" {
		return "enable the Flight Recorder (TORCH_NCCL_TRACE_BUFFER_SIZE=2000, TORCH_NCCL_DUMP_ON_TIMEOUT=1) to tell them apart next time"
	}
	s := "the Flight Recorder dumps written at the NCCL timeout tell them apart (" + j.FRPrefix + "*"
	if p := rep.Progress; p != nil && rep.Log != nil && rep.Log.Timeout > 0 && !p.LastStepAt.IsZero() {
		s += ", ≈" + at(p.LastStepAt.Add(rep.Log.Timeout))
	}
	return s + "): then run gpudx hang again or gpudx fr " + filepath.Dir(j.FRPrefix)
}

func orDash(s string) string {
	if s == "" || s == "0" {
		return "-"
	}
	return s
}

// qSick checks whether hardware is involved: Xid, ECC, row remapping, DCGM health.
func qSick(ctx context.Context, rep *Report, in Inputs) report.QA {
	if in.NoHealth {
		return report.QA{Q: "Sick?", A: "not checked (--no-health)"}
	}
	hin, err := health.Collect(ctx)
	if err != nil && hin == nil {
		return report.QA{Q: "Sick?", A: "unknown: " + firstLine(err.Error()), Severity: report.Warn}
	}
	var gpus []int
	for _, s := range rep.Ranks {
		if s.GPU != nil {
			gpus = append(gpus, s.GPU.Index)
		}
	}
	return SickQA(health.Evaluate(hin), gpus)
}

// SickQA answers "Sick?" for the given GPUs (all of them when gpus is empty) from a
// health report: Xid, ECC, row remapping and DCGM health.
func SickQA(hr *health.Report, gpus []int) report.QA {
	q := report.QA{Q: "Sick?"}
	mine := map[int]bool{}
	for _, g := range gpus {
		mine[g] = true
	}
	var bad, warn []string
	var idx []int
	for _, g := range hr.GPUs {
		if len(mine) > 0 && !mine[g.Index] {
			continue
		}
		idx = append(idx, g.Index)
		for name, c := range map[string]health.Cell{"Xid": g.Xid, "ECC": g.ECC, "row remap": g.Remap, "DCGM health": g.DCGM} {
			why := c.Reason
			if why == "" {
				why = c.Text
			}
			switch {
			case c.Verdict >= health.ResetGPU:
				bad = append(bad, fmt.Sprintf("GPU %d %s: %s (%s)", g.Index, name, why, c.Verdict))
			case c.Verdict == health.Monitor:
				warn = append(warn, fmt.Sprintf("GPU %d %s: %s", g.Index, name, why))
			}
		}
	}
	sort.Strings(bad)
	sort.Strings(warn)
	var used []string
	for _, s := range hr.Sources {
		if s.OK {
			used = append(used, s.Name)
		} else if s.Name != "nvlink" {
			q.Evidence = append(q.Evidence, report.Evidence{Source: s.Name, Measured: "not available", Note: s.Detail})
		}
	}
	if len(used) > 0 {
		q.Evidence = append([]report.Evidence{{Source: "gpudx health", Note: "checked: " + strings.Join(used, ", ")}}, q.Evidence...)
	}
	switch {
	case len(bad) > 0:
		q.A, q.Severity = "yes: "+strings.Join(bad, "; ")+" → see gpudx health", report.Bad
	case len(warn) > 0:
		q.A, q.Severity = "maybe: "+strings.Join(warn, "; ")+" (worth watching; not a reason to drain)", report.Warn
	default:
		q.A, q.Severity = fmt.Sprintf("no: no Xid, ECC, row-remap or DCGM health problem on %s: don't drain the node", insight.GPUList(idx)), report.OK
	}
	return q
}

func qBack(rep *Report) report.QA {
	q := report.QA{Q: "Back?"}
	j := rep.Job
	if rep.Stuck == "no" && rep.Odd == nil {
		q.A, q.Severity = "nothing to do: training is progressing (watch it with gpudx progress --wait)", report.OK
		return q
	}
	if rep.Stuck == "starting" && rep.Odd == nil {
		q.A, q.Severity = "nothing to do yet: the job is starting (gpudx progress --wait follows the first steps)", report.OK
		return q
	}
	var parts []string
	var cul *RankSig
	if rep.Odd != nil {
		for _, s := range rep.Ranks {
			if s.Rank == rep.Odd.Rank {
				cul = s
			}
		}
	}
	desync := rep.PGRep != nil && rep.PGRep.Desync != nil
	var exited []int
	for _, s := range rep.Ranks {
		if (s.Missing || s.State == "Z" || s.State == "X") && (cul == nil || s.Rank != cul.Rank) {
			exited = append(exited, s.Rank)
		}
	}
	switch {
	case cul != nil && (cul.State == "T" || cul.State == "t") && cul.PID > 0 && len(exited) > 0:
		parts = append(parts, fmt.Sprintf("%s already exited, so resuming rank %d (kill -CONT %d) won't bring the job back: torchrun restarts all ranks when it notices, or restart the job", rankWord(exited), cul.Rank, cul.PID))
	case cul != nil && (cul.State == "T" || cul.State == "t") && cul.PID > 0:
		parts = append(parts, fmt.Sprintf("resume it: kill -CONT %d (gpudx hang --resume does it and checks that steps come back)", cul.PID))
	case desync:
		parts = append(parts, "fix the code first: a restart replays the same desync unless it depends on data or timing")
	case cul != nil && cul.Missing:
		parts = append(parts, "the rank is gone: torchrun restarts the gang when it notices, or restart the job")
	case cul != nil && cul.State == "D" && cul.InDriver:
		parts = append(parts, fmt.Sprintf("check gpudx xid and dmesg first; restart the job (stop the torchrun agent, PID %d, and relaunch); if rank %d stays in D state, its GPU needs a reset (drain the node)", agentPID(j), cul.Rank))
	case cul != nil:
		parts = append(parts, fmt.Sprintf("no safe in-place fix: rank %d may never come back; restart the job (stop the torchrun agent, PID %d, and relaunch)", cul.Rank, agentPID(j)))
	case soloRank(rep):
		parts = append(parts, fmt.Sprintf("a stuck kernel does not come back: restart the job (stop the torchrun agent, PID %d, and relaunch); it resumes from its latest checkpoint", agentPID(j)))
		if j.InKubernetes() {
			parts = append(parts, "in Kubernetes a liveness probe on training progress, if the pod has one, restarts it without you")
		}
	default:
		parts = append(parts, fmt.Sprintf("no rank to resume: restart the job (stop the torchrun agent, PID %d) or wait for the watchdog, whose Flight Recorder dumps tell a desync from a fabric problem", agentPID(j)))
	}
	waiting := false // a live rank other than the culprit, which the watchdog will abort
	for _, s := range rep.Ranks {
		waiting = waiting || ((cul == nil || s.Rank != cul.Rank) && !s.Missing && s.State != "Z" && s.State != "X")
	}
	waiting = waiting && !soloRank(rep) // one rank: no collective partner, nothing for the NCCL watchdog to time out
	// What the watchdog will do to the waiting ranks, and when.
	if p := rep.Progress; waiting && p != nil && rep.Log != nil && rep.Log.Timeout > 0 && !p.LastStepAt.IsZero() {
		deadline := p.LastStepAt.Add(rep.Log.Timeout)
		now := j.At
		if deadline.After(now) {
			s := fmt.Sprintf("otherwise the NCCL watchdog aborts the waiting ranks at ≈%s (in %s; collective timeout %s)", at(deadline), job.Ago(deadline.Sub(now)), job.Ago(rep.Log.Timeout))
			s += restartText(rep)
			parts = append(parts, s)
		} else {
			parts = append(parts, fmt.Sprintf("the NCCL watchdog should already have fired (≈%s; collective timeout %s): check gpudx logs timeline", at(deadline), job.Ago(rep.Log.Timeout)))
		}
	} else if waiting && j != nil && j.Launcher == "torchrun" {
		parts = append(parts, "the NCCL watchdog aborts the waiting ranks after the collective timeout (not found in the log)"+restartText(rep))
	}
	parts = append(parts, "verify: gpudx progress --wait")
	q.A = strings.Join(parts, "; ")
	q.Severity = report.Warn
	return q
}

func agentPID(j *job.Job) int {
	if j != nil && j.Agent != nil {
		return j.Agent.PID
	}
	return 0
}

// restartText: ", then torchrun restarts all ranks (restart 1 of 3) from checkpoint step 200".
func restartText(rep *Report) string {
	j := rep.Job
	if j == nil || j.Launcher != "torchrun" {
		return ""
	}
	if j.MaxRestarts >= 0 && j.RestartCount >= j.MaxRestarts {
		if j.InKubernetes() {
			return fmt.Sprintf(", and torchrun has no restarts left (%d of %d used): in this Kubernetes pod the pod's controller (Job, JobSet) decides whether the job restarts", j.RestartCount, j.MaxRestarts)
		}
		return fmt.Sprintf(", and with no restarts left (%d of %d used) the job ends", j.RestartCount, j.MaxRestarts)
	}
	s := ", then torchrun restarts all ranks"
	if j.RestartCount >= 0 && j.MaxRestarts >= 0 {
		s += fmt.Sprintf(" (restart %d of %d)", j.RestartCount+1, j.MaxRestarts)
	}
	ck := math.NaN()
	for _, r := range j.Ranks {
		if e := r.Endpoint(); e != nil && e.Metrics != nil && !math.IsNaN(e.Metrics.CheckpointStep) {
			if math.IsNaN(ck) || e.Metrics.CheckpointStep > ck {
				ck = e.Metrics.CheckpointStep
			}
		}
	}
	switch {
	case !math.IsNaN(ck):
		s += fmt.Sprintf(" from checkpoint step %.0f", ck)
	case rep.Log != nil && rep.Log.ResumedFrom >= 0:
		s += fmt.Sprintf(" from their latest checkpoint (this attempt resumed from step %d)", rep.Log.ResumedFrom)
	default:
		s += " from their latest checkpoint"
	}
	return s
}

// soloRank: the whole job is one rank (WORLD_SIZE=1), so a busy-at-low-power GPU can't be
// waiting for a peer in a collective.
func soloRank(rep *Report) bool {
	return rep.Job != nil && rep.Job.World == 1 && len(rep.Ranks) == 1
}
