package jobview

import (
	"context"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/jadechip/gpudx/internal/hang"
	"github.com/jadechip/gpudx/internal/health"
	"github.com/jadechip/gpudx/internal/insight"
	"github.com/jadechip/gpudx/internal/job"
	"github.com/jadechip/gpudx/internal/logs"
	"github.com/jadechip/gpudx/internal/progress"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/runx"
)

// Options tune the job view.
type Options struct {
	Interval  time.Duration // time between refreshes (default 2 s)
	Pick      int           // which job: 0 = the only one, n = the n-th, or a PID
	NoHealth  bool          // skip the hardware health check (Sick?)
	SlowEvery time.Duration // how often the health check and log analysis run (default 30 s)
	LogTail   int64         // bytes of the log read every refresh (default 256 KiB)
	Sync      bool          // run the slow checks inline (snapshots, tests)
}

func (o *Options) defaults() {
	if o.Interval <= 0 {
		o.Interval = 2 * time.Second
	}
	if o.SlowEvery <= 0 {
		o.SlowEvery = 30 * time.Second
	}
	if o.LogTail <= 0 {
		o.LogTail = 256 << 10
	}
}

// View is everything one frame shows.
type View struct {
	At          time.Time
	Scan        *job.Scan
	Job         *job.Job     // nil when no job is shown (none yet, or the picker)
	Rep         *hang.Report // live analysis: stuck, odd one out, the five answers
	QA          []report.QA  // the header answers, in order
	Rate        float64      // steps per second; 0 = unknown
	Restarts    string       // what the restarts line says ("" = nothing to show)
	Health      *health.Report
	HealthAt    time.Time
	Progress    *progress.Report
	Hist        map[int][]float64 // GPU index → recent power draw (W), oldest first
	Events      []Event           // newest last (the most recent 200)
	EventsTotal int               // events since gpudx started watching
	Picker      bool              // several jobs and none chosen: list them
	Ended       string            // the job we watched is gone: how it ended
	EndedSev    report.Severity   // OK when it finished, Bad when it failed
	Finished    bool              // its log says it finished
	Restarting  string            // between two torchrun attempts: "torchrun (PID n) is starting new ranks"
	Waiting     bool              // no job on this node (yet)
	Verdict     string            // the header's Stuck?: yes | probably | slow | no | unknown | starting | restarting | ended

	// For the terminal app, on every refresh whatever the job state (tui_data.go).
	NodeScan  *job.Scan         // this refresh's scan (Scan is older when the job ended)
	GPUHist   map[int]GPUSeries // every GPU on the node: ~10 minutes, one sample per refresh
	Jobs      []JobSummary      // every job on the node
	AllEvents []Event           // every event since gpudx started (the latest maxEvents)

	facts      []fact          // where things are, read once per refresh (render.go facts)
	errFiles   *job.ErrorFiles // torchrun's error files (nil: none expected)
	errWritten map[int]bool    // rank → its error file is written (this attempt)
}

type series struct{ util, power []float64 }

const histLen = 60

func (s *series) add(u, p float64) {
	s.util = append(s.util, u)
	s.power = append(s.power, p)
	if len(s.util) > histLen {
		s.util, s.power = s.util[1:], s.power[1:]
	}
}

type cpuMark struct {
	at      time.Time
	ticks   uint64
	wticks  uint64
	workers int
}

type stepMark struct {
	at   time.Time
	step int
}

// recentRate is steps per second since the last stall or restart (job.RecentRate), so
// the rate after a freeze does not average the freeze in; 0 = too early to tell.
func recentRate(marks []stepMark) float64 {
	ms := make([]job.StepMark, len(marks))
	for i, m := range marks {
		ms[i] = job.StepMark{At: m.at, Step: m.step}
	}
	return job.RecentRate(ms)
}

// watcher keeps what one refresh needs from the previous ones.
type watcher struct {
	o         Options
	sampler   *sampler
	pin       int    // ID of the job being watched (0 = none chosen yet)
	pinKey    string // its identity (job.Job.Key): survives a restart and a dying rank 0
	wantID    int    // a job chosen in the Jobs view, by its ID (choose)
	named     bool   // the user named it (don't switch to another job when it ends)
	hist      map[int]*series
	cpu       map[int]cpuMark
	prev      *obs
	events    []Event
	total     int
	seen      map[string]bool
	deb       *debouncer
	steps     []stepMark
	logKey    string
	logLF     *job.LogFacts
	first     bool
	sampled   bool      // this refresh sampled CPU itself (its ticks are no baseline)
	listStart time.Time // when this refresh started reading /proc
	last      *View     // the last view that showed a job (kept on screen when it ends)
	slow      slowLane

	gapSince time.Time       // when the ranks vanished while the launcher lived (a restart)
	told     map[string]bool // jobs announced after the watched one ended (by jobKey)
	stall    struct {        // the stall being reported (once per stall)
		on   bool
		step int
	}

	node       *nodeHist             // every GPU's history
	jobSteps   map[string][]stepMark // jobKey → steps its metrics endpoints reported
	announce   bool                  // the job was just chosen: say so in the events
	gpuOut     bool                  // nvidia-smi missed its deadline on the last refresh
	slowHook   func()                // tests: runs first in the slow lane
	logSeen    map[string]bool       // log events in the last window read (events.go logEvents)
	logEvLF    *job.LogFacts         // the read logEvents looked at last
	switched   bool                  // the watched job changed: the next refresh notes when
	switchedAt time.Time             // when it changed (a health check before is another job's)
	topoCache
}

func newWatcher(o Options) *watcher {
	o.defaults()
	return &watcher{o: o, sampler: &sampler{}, hist: map[int]*series{}, cpu: map[int]cpuMark{}, seen: map[string]bool{}, deb: newDebouncer(), first: true,
		node: newNodeHist(o.Interval), jobSteps: map[string][]stepMark{}, told: map[string]bool{}}
}

func (w *watcher) emit(es ...Event) {
	for i := range es {
		es[i].Text = cleanText(es[i].Text) // also printed by --watch, to files and pipes
		if es[i].Job == "" {
			es[i].Job, es[i].JobID = w.pinJob(), w.pin
		}
	}
	w.add(es)
}

// emitNode records events about the node, not one job (nvidia-smi, Xids, other jobs).
func (w *watcher) emitNode(es ...Event) {
	for i := range es {
		es[i].Text, es[i].Job = cleanText(es[i].Text), ""
	}
	w.add(es)
}

func (w *watcher) add(es []Event) {
	w.total += len(es)
	w.events = append(w.events, es...)
	if n := len(w.events); n > maxEvents {
		w.events = w.events[n-maxEvents:]
	}
}

// tick refreshes everything once.
func (w *watcher) tick(ctx context.Context) (*View, error) {
	jo := job.Options{Node: w.sampler.node}
	if !w.first && !runx.Replaying() {
		jo.CPUSample = -1 // CPU comes from the difference between two refreshes
	}
	w.sampled = jo.CPUSample >= 0 && !runx.Replaying()
	w.listStart = time.Now() // /proc is read at the start of List: the CPU ticks' time
	scan, err := job.List(ctx, jo)
	if err != nil && !errors.Is(err, job.ErrNoJob) {
		return nil, err
	}
	now := time.Now()
	switch out := scan.GPUTimeout > 0; {
	case out && !w.gpuOut:
		w.emitNode(Event{At: scan.At, Sev: report.Bad, Kind: "gpu", Text: gpuTimeoutText(scan.GPUTimeout)})
	case !out && w.gpuOut:
		w.emitNode(Event{At: scan.At, Sev: report.OK, Kind: "gpu", Text: "nvidia-smi answers again"})
	}
	w.gpuOut = scan.GPUTimeout > 0
	v, err := w.tickJob(ctx, scan, now)
	if err != nil {
		return nil, err
	}
	w.node.record(scan, now, w.o.Interval, func(j *job.Job) bool {
		if v.Job != nil && j != nil && jobKey(j) == jobKey(v.Job) {
			return v.Verdict == "starting" // hang's verdict for the job on screen
		}
		return j != nil && job.Starting(j, job.Progress{LastStep: -1}) // young ranks
	})
	return w.decorate(v, scan), nil
}

// gpuTimeoutText says plainly what a missed nvidia-smi deadline means.
func gpuTimeoutText(d time.Duration) string {
	return fmt.Sprintf("nvidia-smi not answering for %s: the driver may be wedged; showing processes only", job.Ago(d))
}

// tickJob is one refresh of the job the view follows.
func (w *watcher) tickJob(ctx context.Context, scan *job.Scan, now time.Time) (*View, error) {
	var err error
	v := &View{At: scan.At, Scan: scan}

	// A job chosen in the Jobs view (by the ID it had there): from now on, its identity.
	if w.wantID != 0 {
		if nj := scan.ByPID(w.wantID); nj != nil && (jobKey(nj) != w.pinJob() || !w.named) {
			if jobKey(nj) != w.pinJob() {
				w.resetJob()
				w.last, w.announce = nil, true
			}
			w.pin, w.pinKey, w.named = nj.ID, nj.Key, true
		}
		w.wantID = 0
	}

	// Which job.
	var j *job.Job
	switch {
	case w.pin != 0 || w.pinKey != "":
		// The same job across restarts and a dying rank 0: by its identity (run ID,
		// rendezvous, Slurm job, launcher), then by PID for jobs without one.
		j = scan.ByKey(w.pinKey)
		if j == nil && w.pinKey == "" {
			j = scan.ByPID(w.pin)
		}
		if j == nil {
			switch {
			case w.last != nil && w.last.Ended == "" && w.last.Job != nil && agentAlive(w.last.Job):
				return w.restarting(v), nil // between two attempts: the launcher lives
			case !w.named && len(scan.Jobs) == 1:
				j = scan.Jobs[0]
				w.emit(Event{At: v.At, Sev: report.Info, Kind: "job", Text: "a new job started: " + describe(j), Job: jobKey(j), JobID: j.ID})
				w.resetJob()
			default:
				return w.ended(v), nil
			}
		}
		w.gapSince = time.Time{}
	case w.o.Pick != 0:
		j, err = scan.Pick(w.o.Pick)
		if err != nil {
			return nil, err
		}
		w.named = true
	case len(scan.Jobs) == 1:
		j = scan.Jobs[0]
	case len(scan.Jobs) > 1:
		v.Picker = true
		return v, nil
	default:
		v.Waiting = true
		return v, nil
	}
	if (w.pin != 0 || w.pinKey != "") && jobKey(j) != w.pinJob() {
		w.resetJob()
	}
	w.pin, w.pinKey = j.ID, j.Key
	v.Job = j
	if w.switched {
		w.switched, w.switchedAt = false, v.At
	}
	if w.announce {
		w.announce = false
		w.emit(Event{At: v.At, Sev: report.Info, Kind: "job", Text: "watching " + describe(j)})
	}

	w.cpuDeltas(j, w.listStart)
	w.smoothGPUs(j)

	// The log: a short tail, re-read only when the file changed.
	var lf *job.LogFacts
	if len(j.Logs) > 0 {
		path := j.Logs[0]
		if size, mt, err := runx.ProcStat(path); err == nil {
			key := fmt.Sprintf("%s|%d|%d", path, size, mt.UnixNano())
			if key != w.logKey || w.logLF == nil {
				if f, err := job.ReadLogTail(path, w.o.LogTail); err == nil {
					w.logKey, w.logLF = key, f
				}
			}
			lf = w.logLF
		}
	}
	in := hang.Inputs{Job: j, Live: true, NoHealth: true, Log: lf}
	if len(j.FRDumps) > 0 && !j.FRStale {
		for _, p := range j.FRDumps {
			in.FRPaths = append(in.FRPaths, runx.LocalPath(p))
		}
		in.Prefix = strings.TrimSuffix(filepath.Base(runx.LocalPath(j.FRPrefix+"0")), "0")
	}
	rep, err := hang.Build(ctx, in)
	if err != nil {
		in.FRPaths = nil // a half-written dump: try again next time
		if rep, err = hang.Build(ctx, in); err != nil {
			return nil, err
		}
	}
	v.Rep = rep

	// Slow checks: health, the log's restart history, GPU identities.
	w.slow.maybeRun(ctx, w, j, now)
	prevHealth := w.slow.consumeHealth()
	logPath := ""
	if len(j.Logs) > 0 {
		logPath = j.Logs[0]
	}
	v.Health, v.HealthAt, v.Progress = w.slow.results(logPath)
	var gpus []int
	for _, r := range j.Ranks {
		if r.GPU != nil {
			gpus = append(gpus, r.GPU.Index)
		}
	}
	if prevHealth.fresh {
		w.emitNode(w.healthEvents(prevHealth.prev, v.Health, v.At, gpus)...)
	}

	w.rate(v)
	v.QA = w.answers(v, gpus)
	v.Restarts = restartsLine(v)
	v.Hist = map[int][]float64{}
	for i, s := range w.hist {
		v.Hist[i] = append([]float64(nil), s.power...)
	}

	cur := observe(v)
	if w.prev != nil && w.prev.job == cur.job {
		w.emit(w.diff(w.prev, cur, v)...)
	} else {
		w.diff(cur, cur, v) // the first look at this job: baselines only, nothing changed
	}
	w.emit(w.logEvents(lf, v.At, w.prev == nil || w.prev.job != cur.job)...)
	w.prev = cur
	w.first = false
	v.Events, v.EventsTotal = append([]Event(nil), w.events...), w.total
	v.errFiles = job.ReadErrorFiles(j)
	v.errWritten = map[int]bool{}
	if v.errFiles != nil {
		v.errWritten = v.errFiles.Ranks
	}
	v.facts = readFacts(v)
	w.last = v
	return v, nil
}

// resetJob forgets per-job state when the watched job changes.
func (w *watcher) resetJob() {
	w.prev, w.steps, w.logKey, w.logLF = nil, nil, "", nil
	w.deb = newDebouncer()
	w.gapSince, w.stall.on, w.switched = time.Time{}, false, true
	w.slow.mu.Lock()
	w.slow.last = time.Time{} // check health now: the last check was for another job's GPUs
	w.slow.mu.Unlock()
	w.slow.forgetProgress()
}

// cpuDeltas fills CPU use from the tick counts of the previous refresh (now: when this
// refresh read them). A refresh that sampled CPU itself (the first) read its ticks at
// the end of the sample, at a time we don't know: it is no baseline, so the next refresh
// shows "–" for a moment instead of a CPU spike or dip.
func (w *watcher) cpuDeltas(j *job.Job, now time.Time) {
	el := 0.0
	seen := map[int]bool{}
	for _, r := range j.Ranks {
		seen[r.PID] = true
		m, ok := w.cpu[r.PID]
		if ok {
			el = now.Sub(m.at).Seconds()
			if runx.Replaying() {
				el = w.o.Interval.Seconds()
			}
		}
		if ok && el > 0 && math.IsNaN(r.CPU) && r.Ticks >= m.ticks {
			r.CPU = float64(r.Ticks-m.ticks) / 100 / el * 100
		}
		if ok && el > 0 && math.IsNaN(r.WorkerCPU) && m.workers == len(r.Workers) && r.WorkerTicks >= m.wticks {
			r.WorkerCPU = float64(r.WorkerTicks-m.wticks) / 100 / el * 100
		}
		if len(r.Workers) == 0 {
			r.WorkerCPU = 0
		}
		if w.sampled {
			delete(w.cpu, r.PID)
			continue
		}
		w.cpu[r.PID] = cpuMark{at: now, ticks: r.Ticks, wticks: r.WorkerTicks, workers: len(r.Workers)}
	}
	for pid := range w.cpu {
		if !seen[pid] {
			delete(w.cpu, pid)
		}
	}
}

// smoothGPUs records each GPU's reading and re-classifies its activity on the mean of the
// last three, so the ACTIVITY column and the events don't flicker between two steps.
func (w *watcher) smoothGPUs(j *job.Job) {
	for i := range j.GPUs {
		g := &j.GPUs[i]
		s := w.hist[g.Index]
		if s == nil {
			s = &series{}
			w.hist[g.Index] = s
		}
		s.add(g.UtilPct, g.PowerW)
		if len(s.util) < 2 {
			continue
		}
		r := insight.Reading{GPU: g.Index, Util: meanLast(s.util, 3), PowerW: meanLast(s.power, 3), PowerLimit: g.LimitW, Procs: g.Procs}
		g.Activity = insight.Classify(r)
	}
}

func meanLast(xs []float64, n int) float64 {
	if len(xs) > n {
		xs = xs[len(xs)-n:]
	}
	s, k := 0.0, 0
	for _, x := range xs {
		if !math.IsNaN(x) {
			s += x
			k++
		}
	}
	if k == 0 {
		return math.NaN()
	}
	return s / float64(k)
}

// rate estimates steps per second from the steps seen while watching (over up to two
// minutes), else from the log's cadence.
func (w *watcher) rate(v *View) {
	p := v.Rep.Progress
	if p == nil || p.LastStep < 0 || p.LastStepAt.IsZero() {
		return
	}
	if n := len(w.steps); n == 0 || w.steps[n-1].step != p.LastStep {
		if n > 0 && p.LastStep < w.steps[n-1].step { // restarted from a checkpoint
			w.steps = nil
		}
		w.steps = append(w.steps, stepMark{at: p.LastStepAt, step: p.LastStep})
	}
	for len(w.steps) > 2 && p.LastStepAt.Sub(w.steps[0].at) > 2*time.Minute {
		w.steps = w.steps[1:]
	}
	if r := recentRate(w.steps); r > 0 {
		v.Rate = r
		return
	}
	if v.Progress != nil && len(v.Progress.Attempts) > 0 {
		v.Rate = v.Progress.Attempts[len(v.Progress.Attempts)-1].StepsPerSec
		return
	}
	if lf := v.Rep.Log; lf != nil {
		for _, rl := range lf.Ranks {
			if rl.Interval > 0 && rl.StepsPer > 0 {
				v.Rate = float64(rl.StepsPer) / rl.Interval.Seconds()
				return
			}
		}
	}
}

// answers picks the header: Stuck? and Sick? always; Who?, Where? and Back? when
// something is wrong, worded as gpudx hang words them. Stuck? is the live view's
// (live.go): starting, probably, never "no" next to a frozen rank.
func (w *watcher) answers(v *View, gpus []int) (out []report.QA) {
	rep := v.Rep
	byQ := map[string]report.QA{}
	for _, q := range rep.QA {
		byQ[q.Q] = q
	}
	verdict, stuck := w.liveStuck(v, byQ["Stuck?"])
	v.Verdict = verdict
	sick := report.QA{Q: "Sick?", A: "checking (gpudx health runs every 30 s)…"}
	switch {
	case w.o.NoHealth:
		sick.A = "not checked (--no-health)"
	case v.Health != nil && v.HealthAt.Before(w.switchedAt):
		// checked for the job watched before: checking again for this one
	case v.Health != nil:
		sick = hang.SickQA(v.Health, gpus)
		if age := v.At.Sub(v.HealthAt); age > 5*time.Second && !runx.Replaying() {
			sick.A += fmt.Sprintf(" (checked %s ago)", job.Ago(age))
		}
	case w.slow.healthErr() != nil:
		sick = report.QA{Q: "Sick?", A: "unknown: " + firstLine(w.slow.healthErr().Error()), Severity: report.Warn}
	}
	defer func() {
		for i := range out {
			out[i].A = cleanText(out[i].A) // hang quotes logs and process state
		}
	}()
	if verdict != "yes" && verdict != "probably" && verdict != "slow" {
		return []report.QA{stuck, sick}
	}
	out = []report.QA{stuck}
	for _, q := range []string{"Who?", "Where?"} {
		if x, ok := byQ[q]; ok && x.A != "" {
			out = append(out, x)
		}
	}
	out = append(out, sick)
	if x, ok := byQ["Back?"]; ok && x.A != "" {
		out = append(out, x)
	}
	return out
}

// restartsLine: "1 of 3: at 11:42:10 rank 2 exited (ValueError …); resumed from step 1,500".
func restartsLine(v *View) string { return cleanText(restartsText(v)) }

func restartsText(v *View) string {
	j := v.Job
	if j.RestartCount <= 0 {
		if j.Launcher == "torchrun" && j.MaxRestarts > 0 {
			return fmt.Sprintf("none yet (%d allowed)", j.MaxRestarts)
		}
		return ""
	}
	s := fmt.Sprintf("%d", j.RestartCount)
	if j.MaxRestarts >= 0 {
		s += fmt.Sprintf(" of %d", j.MaxRestarts)
	}
	pr := v.Progress
	if pr == nil || len(pr.Attempts) == 0 {
		return s + ": reading the log for why…"
	}
	a := pr.Attempts[len(pr.Attempts)-1]
	if a.N == 0 || a.RestartWhy == "" {
		why := "further back in the log than gpudx reads live"
		if len(j.Logs) > 0 {
			why += " (gpudx progress " + j.Logs[0] + ")"
		}
		return s + ": " + why
	}
	s += ": " + a.RestartWhy
	if !a.Start.IsZero() {
		s += " (" + a.Start.UTC().Format("15:04:05") + ")"
	}
	if a.Resumed != nil {
		s += fmt.Sprintf("; resumed from step %s", commas(*a.Resumed))
		if a.Redone != nil && *a.Redone > 0 {
			s += fmt.Sprintf(", %s steps redone", commas(*a.Redone))
		}
	}
	return s
}

// slowLane runs the expensive checks in the background, at most every SlowEvery.
type slowLane struct {
	mu        sync.Mutex
	running   bool
	last      time.Time
	health    *health.Report
	hErr      error
	healthAt  time.Time
	prevH     *health.Report
	newHealth bool
	prog      *progress.Report
	progKey   string
	progLog   string // the log prog was read from: it belongs to the job writing it
}

type healthUpdate struct {
	fresh bool
	prev  *health.Report
}

func (s *slowLane) maybeRun(ctx context.Context, w *watcher, j *job.Job, now time.Time) {
	s.mu.Lock()
	due := !s.running && (s.last.IsZero() || now.Sub(s.last) >= w.o.SlowEvery)
	if due {
		s.running, s.last = true, now
	}
	s.mu.Unlock()
	if !due {
		return
	}
	logPath := ""
	if len(j.Logs) > 0 {
		logPath = j.Logs[0]
	}
	run := func() {
		defer func() {
			// A crash in a health check or the log analysis must not take the terminal down
			// with it (raw mode, alternate screen): say so in Sick? and carry on.
			r := recover()
			s.mu.Lock()
			s.running = false
			if r != nil {
				s.hErr = fmt.Errorf("the background check crashed: %v", r)
			}
			s.mu.Unlock()
		}()
		if w.slowHook != nil {
			w.slowHook()
		}
		_, _ = w.sampler.refresh(ctx)
		if !w.o.NoHealth {
			hin, err := health.Collect(ctx)
			s.mu.Lock()
			if hin == nil {
				s.hErr = err
			} else {
				s.prevH, s.health, s.healthAt, s.newHealth, s.hErr = s.health, health.Evaluate(hin), runx.ProcNow(), true, nil
			}
			s.mu.Unlock()
		}
		if logPath == "" {
			return
		}
		size, mt, err := runx.ProcStat(logPath)
		if err != nil {
			return
		}
		key := fmt.Sprintf("%s|%d|%d", logPath, size, mt.UnixNano())
		s.mu.Lock()
		same := key == s.progKey
		s.mu.Unlock()
		if same {
			return
		}
		lf, err := job.ReadLog(logPath)
		if err != nil || lf.Detected == nil || lf.Detected.Log == nil {
			return
		}
		pr := progress.Analyze(ctx, []*logs.Log{lf.Detected.Log}, progress.Options{Now: runx.ProcNow()})
		s.mu.Lock()
		s.prog, s.progKey, s.progLog = pr, key, logPath
		s.mu.Unlock()
	}
	if w.o.Sync {
		run()
	} else {
		go run()
	}
}

func (s *slowLane) consumeHealth() healthUpdate {
	s.mu.Lock()
	defer s.mu.Unlock()
	u := healthUpdate{fresh: s.newHealth, prev: s.prevH}
	s.newHealth = false
	return u
}

// results is the latest health check, and the progress report when it was read from
// this log (another job's restarts and steps/s are not this job's).
func (s *slowLane) results(logPath string) (*health.Report, time.Time, *progress.Report) {
	s.mu.Lock()
	defer s.mu.Unlock()
	prog := s.prog
	if logPath == "" || s.progLog != logPath {
		prog = nil
	}
	return s.health, s.healthAt, prog
}

// forgetProgress drops the progress report (the watched job changed).
func (s *slowLane) forgetProgress() {
	s.mu.Lock()
	s.prog, s.progKey, s.progLog = nil, "", ""
	s.mu.Unlock()
}

func (s *slowLane) healthErr() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.hErr
}

func commas(n int) string {
	s := fmt.Sprint(n)
	neg := strings.HasPrefix(s, "-")
	s = strings.TrimPrefix(s, "-")
	var b strings.Builder
	for i, c := range s {
		if i > 0 && (len(s)-i)%3 == 0 {
			b.WriteByte(',')
		}
		b.WriteRune(c)
	}
	if neg {
		return "-" + b.String()
	}
	return b.String()
}

func rateText(r float64) string {
	switch {
	case r >= 10:
		return fmt.Sprintf("%.0f", r)
	case r >= 0.1:
		return fmt.Sprintf("%.1f", r)
	}
	return fmt.Sprintf("%.3f", r)
}

func firstLine(s string) string {
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		return s[:i]
	}
	return s
}

// sortedKeys returns a map's int keys in order.
func sortedKeys[V any](m map[int]V) []int {
	out := make([]int, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Ints(out)
	return out
}
