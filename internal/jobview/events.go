package jobview

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/health"
	"github.com/jadechip/gpudx/internal/insight"
	"github.com/jadechip/gpudx/internal/job"
	"github.com/jadechip/gpudx/internal/logs"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/ui"
	"github.com/jadechip/gpudx/internal/xid"
)

// Event is one thing that changed while gpudx watched: what the "Changed" list shows,
// and what `gpudx job --watch` prints when it is not on a terminal.
type Event struct {
	At    time.Time       `json:"time"`
	Sev   report.Severity `json:"severity"`
	Kind  string          `json:"kind"` // job | restart | process | state | gpu | endpoint | progress | dump | log | xid | health
	Ranks []int           `json:"ranks,omitempty"`
	Text  string          `json:"text"`
	// Job is the job the event is about (its identity, jobKey; "" for the node: GPUs,
	// Xids, other jobs) and JobID its ID then: the Job view shows its job's events only.
	Job   string `json:"job,omitempty"`
	JobID int    `json:"job_id,omitempty"`
}

// obs is what one refresh saw, reduced to what events compare.
type obs struct {
	at      time.Time
	job     string // the job's identity (jobKey)
	restart int
	ranks   map[int]rankObs
	stuck   string
	dumps   map[string]bool
}

type rankObs struct {
	pid     int
	state   string // process state letter
	act     insight.Activity
	util    float64
	watts   float64
	gpu     int // -1 unknown
	port    int
	probed  bool
	answers bool
	missing bool
}

func observe(v *View) *obs {
	j := v.Job
	o := &obs{at: v.At, job: jobKey(j), restart: j.RestartCount, ranks: map[int]rankObs{}, dumps: map[string]bool{}}
	o.stuck = v.Verdict
	for _, r := range j.Ranks {
		ro := rankObs{pid: r.PID, state: r.State, gpu: -1, util: math.NaN(), watts: math.NaN()}
		k := obsKey(j, r.Rank)
		if r.GPU != nil {
			ro.gpu, ro.act, ro.util, ro.watts = r.GPU.Index, r.GPU.Activity.Activity, r.GPU.UtilPct, r.GPU.PowerW
		}
		if e := r.Endpoint(); e != nil && e.Probed {
			ro.port, ro.probed, ro.answers = e.Port, true, e.Answers()
		}
		o.ranks[k] = ro
	}
	for _, m := range j.Missing {
		if m.Rank >= 0 {
			o.ranks[m.Rank] = rankObs{missing: true, gpu: -1}
		}
	}
	if !j.FRStale {
		for _, d := range j.FRDumps {
			o.dumps[d] = true
		}
	}
	return o
}

// overdue: no step for longer than probablyAfter (five usual steps, at least 10 s).
func overdue(p *job.Progress) bool {
	return p != nil && !p.LastStepAt.IsZero() && probablyAfter(p) > 0 && p.Since > probablyAfter(p)
}

// obsKey is how a refresh's observations are keyed: the rank number, or for GPU
// processes without a rank (numbered by GPU, which another process can take over) the
// PID, so an exit names the process that exited.
func obsKey(j *job.Job, rank int) int {
	if !j.NoRankEnv {
		return rank
	}
	if r := j.Rank(rank); r != nil {
		return r.PID
	}
	return rank
}

// procWord is "process 4182" / "processes 4182,4190": rankWord for rank-less jobs.
func procWord(ps []int) string {
	if len(ps) == 1 {
		return fmt.Sprintf("process %d", ps[0])
	}
	return "processes " + ui.Ranks(ps)
}

// stateClass groups process states the way a person reads them: R and S are both a
// working process (S is a thread waiting on the GPU, a lock or I/O for a moment).
func stateClass(s string) string {
	switch s {
	case "T", "t":
		return "stopped"
	case "D":
		return "blocked on I/O"
	case "Z", "X":
		return "exited"
	case "":
		return "unknown"
	}
	return "running"
}

// debouncer reports a change only once it has been seen on two refreshes in a row, so
// a GPU between two steps or a process briefly in D does not flood the list.
type debouncer struct {
	pending map[string]string // key → candidate value
	stable  map[string]string // key → last reported value
}

func newDebouncer() *debouncer {
	return &debouncer{pending: map[string]string{}, stable: map[string]string{}}
}

// see returns (old, new, true) when key's value changed and held for two refreshes.
func (d *debouncer) see(key, val string, immediate bool) (string, string, bool) {
	old, known := d.stable[key]
	if !known {
		d.stable[key] = val
		return "", "", false
	}
	if val == old {
		delete(d.pending, key)
		return "", "", false
	}
	if immediate || d.pending[key] == val {
		delete(d.pending, key)
		d.stable[key] = val
		return old, val, true
	}
	d.pending[key] = val
	return "", "", false
}

func (d *debouncer) forget(prefix string) {
	for k := range d.stable {
		if strings.HasPrefix(k, prefix) {
			delete(d.stable, k)
			delete(d.pending, k)
		}
	}
}

// group collects ranks that made the same transition in one refresh.
type group struct {
	order []string
	ranks map[string][]int
	sev   map[string]report.Severity
	extra map[string][]rankObs
}

func newGroup() *group {
	return &group{ranks: map[string][]int{}, sev: map[string]report.Severity{}, extra: map[string][]rankObs{}}
}

func (g *group) add(key string, rank int, sev report.Severity, ro rankObs) {
	if _, ok := g.ranks[key]; !ok {
		g.order = append(g.order, key)
	}
	g.ranks[key] = append(g.ranks[key], rank)
	g.sev[key] = report.Worst(g.sev[key], sev)
	g.extra[key] = append(g.extra[key], ro)
}

// diff compares two refreshes of the same job.
func (w *watcher) diff(prev, cur *obs, v *View) []Event {
	var out []Event
	at := cur.at
	rankWord := rankWord
	if v.Job != nil && v.Job.NoRankEnv {
		rankWord = procWord // keyed by PID (obsKey)
	}
	ev := func(sev report.Severity, kind string, ranks []int, format string, a ...any) {
		out = append(out, Event{At: at, Sev: sev, Kind: kind, Ranks: ranks, Text: fmt.Sprintf(format, a...)})
	}
	restarted := prev.restart >= 0 && cur.restart > prev.restart
	if restarted {
		s := fmt.Sprintf("torchrun restarted all ranks (restart %d", cur.restart)
		if m := v.Job.MaxRestarts; m >= 0 {
			s += fmt.Sprintf(" of %d", m)
		}
		ev(report.Warn, "restart", nil, "%s): new processes, from the latest checkpoint", s)
		w.deb.forget("")
	}
	keys := map[int]bool{}
	for r := range prev.ranks {
		keys[r] = true
	}
	for r := range cur.ranks {
		keys[r] = true
	}
	ranks := make([]int, 0, len(keys))
	for r := range keys {
		ranks = append(ranks, r)
	}
	sort.Ints(ranks)

	// While the job starts (no step yet in this attempt, young ranks) its ranks pass
	// through D state, idle GPUs and silent endpoints: keep the baselines, say nothing
	// unless a rank stops or exits.
	quiet := cur.stuck == "starting"
	states, acts, eps, exited := newGroup(), newGroup(), newGroup(), newGroup()
	alive := 0 // ranks left that can wait for the others: running, not stopped or exiting
	for _, r := range ranks {
		p, hadP := prev.ranks[r]
		c, hasC := cur.ranks[r]
		pAlive, cAlive := hadP && !p.missing, hasC && !c.missing
		if cAlive && stateClass(c.state) == "running" {
			alive++
		}
		switch {
		case pAlive && !cAlive:
			exited.add("exit", r, report.Bad, p)
			w.deb.forget(fmt.Sprintf("r%d/", r))
			continue
		case !pAlive && cAlive && !restarted:
			ev(report.OK, "process", []int{r}, "rank %d has a process again (PID %d)", r, c.pid)
		case pAlive && cAlive && p.pid != c.pid && !restarted:
			ev(report.Warn, "process", []int{r}, "rank %d has a new process (PID %d → %d)", r, p.pid, c.pid)
			w.deb.forget(fmt.Sprintf("r%d/", r))
		}
		if !cAlive {
			continue
		}
		// Process state: stopped and exited at once; I/O wait only when it lasts.
		cls := stateClass(c.state)
		if old, nw, ok := w.deb.see(fmt.Sprintf("r%d/state", r), cls, cls == "stopped" || cls == "exited" || cls == "running"); ok {
			sev := report.Bad
			if nw == "running" {
				sev = report.OK
			}
			if !quiet || nw == "stopped" || nw == "exited" {
				states.add(old+"→"+nw+"|"+c.state, r, sev, c)
			}
		}
		// GPU activity (already smoothed over a few samples).
		if c.act != "" && c.act != insight.Unknown {
			if old, nw, ok := w.deb.see(fmt.Sprintf("r%d/act", r), string(c.act), false); ok && !quiet {
				sev := report.Warn
				if insight.Activity(nw) == insight.Compute {
					sev = report.OK
				}
				acts.add(old+"→"+nw, r, sev, c)
			}
		}
		// Endpoint health. A frozen process (T) goes silent at once; a busy, blocked or
		// exiting one must stay silent for two refreshes (a job being stopped is gone by
		// then); a zombie has no endpoint to speak of.
		if c.probed && c.state != "Z" && c.state != "X" {
			val := "answers"
			if !c.answers {
				val = "silent"
			}
			frozen := c.state == "T" || c.state == "t"
			if old, nw, ok := w.deb.see(fmt.Sprintf("r%d/ep", r), val, val == "answers" || frozen); ok && !quiet {
				sev := report.Bad
				if nw == "answers" {
					sev = report.OK
				}
				eps.add(old+"→"+nw+"|"+stateClass(c.state), r, sev, c)
			}
		}
	}
	if rs := exited.ranks["exit"]; len(rs) > 0 {
		var pids []int
		for _, ro := range exited.extra["exit"] {
			pids = append(pids, ro.pid)
		}
		then := "; the others will wait for it"
		switch {
		case alive == 0:
			then = ""
		case len(rs) > 1:
			then = "; the others will wait for them"
		}
		if v.Job != nil && v.Job.NoRankEnv {
			ev(report.Bad, "process", nil, "%s exited%s", procWord(pids), then)
		} else {
			ev(report.Bad, "process", rs, "%s exited: no process anymore (was PID %s)%s", rankWord(rs), ui.Ranks(pids), then)
		}
	}
	for _, k := range states.order {
		tr, letter, _ := strings.Cut(k, "|")
		old, nw, _ := strings.Cut(tr, "→")
		ev(states.sev[k], "state", states.ranks[k], "%s: %s → %s (state %s)", rankWord(states.ranks[k]), old, nw, letter)
	}
	for _, k := range acts.order {
		old, nw, _ := strings.Cut(k, "→")
		rs := acts.ranks[k]
		ev(acts.sev[k], "gpu", rs, "%s: %s → %s (%s)%s", gpuWordAs(acts.extra[k], rs, rankWord), old, nw, readingText(acts.extra[k]), actMeaning(insight.Activity(nw)))
	}
	for _, k := range eps.order {
		rs := eps.ranks[k]
		tr, cls, _ := strings.Cut(k, "|")
		if strings.HasSuffix(tr, "silent") {
			why := "not answering for two refreshes: busy, blocked or shutting down"
			switch cls {
			case "stopped":
				why = "frozen"
			case "blocked on I/O":
				why = "blocked in the kernel"
			}
			ev(eps.sev[k], "endpoint", rs, "%s stopped answering (%s): %s", endpointWord(eps.extra[k], rs), rankWord(rs), why)
		} else {
			ev(eps.sev[k], "endpoint", rs, "%s answers again (%s)", endpointWord(eps.extra[k], rs), rankWord(rs))
		}
	}

	// Progress: one event per stall (not one per verdict change), steps again only when
	// the step moved, and no "slowed down" for the gap a stall leaves behind.
	if prev.stuck != "" && v.Rep != nil {
		p := v.Rep.Progress
		step := -1
		if p != nil {
			step = p.LastStep
		}
		if w.stall.on && (restarted || (step >= 0 && step < w.stall.step)) {
			w.stall.on = false // a new attempt, from an earlier checkpoint: a new stall is a new event
		}
		switch {
		case (cur.stuck == "yes" || (cur.stuck == "probably" && overdue(p))) && !w.stall.on:
			// Past the time threshold only: a stopped rank says so itself ("rank 2: running
			// → stopped"); "no step for 2s" is no stall.
			w.stall.on, w.stall.step = true, step
			s := "training stopped stepping"
			if p != nil && !p.LastStepAt.IsZero() {
				s += fmt.Sprintf(": no step for %s", job.Ago(p.Since))
				if p.Interval > 0 {
					s += fmt.Sprintf(" (normally every %s)", job.Secs(p.Interval))
				}
				s += fmt.Sprintf("; last step %d", p.LastStep)
			}
			ev(report.Bad, "progress", nil, "%s", s)
		case w.stall.on && step > w.stall.step:
			w.stall.on = false
			ev(report.OK, "progress", nil, "training steps again: step %d", step)
		case cur.stuck == "slow" && prev.stuck == "no" && !w.stall.on:
			ev(report.Warn, "progress", nil, "training slowed down: the last logged steps were %s apart", job.Secs(p.LastGap))
		}
	}
	// Flight Recorder dumps.
	var fresh []string
	for d := range cur.dumps {
		if !prev.dumps[d] {
			fresh = append(fresh, d)
		}
	}
	if len(fresh) > 0 {
		sort.Strings(fresh)
		ev(report.Warn, "dump", nil, "Flight Recorder wrote %d dump(s) (%s): gpudx hang reads them", len(fresh), shortList(fresh, 2))
	}
	return out
}

// logEvents reports the log lines worth a look that appeared since the last refresh.
// On the first refresh everything already in the log is marked as seen.
//
// The log is read as a sliding 256 KiB tail, so an event's identity can't depend on the
// window: not its inherited timestamp (an untimed line takes the last timestamp in view,
// which changes as the window slides), not "the first error in view" (it moves). An
// event is its kind, title, rank and line text; the detectors that report one event per
// rank and window (first error, NCCL error, OOM, exception, heartbeat) are their kind,
// title and rank. What was in the previous window is seen; the set is pruned to the
// current window, so it stays as small as the window.
func (w *watcher) logEvents(lf *job.LogFacts, at time.Time, first bool) []Event {
	if lf == nil || lf.Detected == nil {
		return nil
	}
	if lf == w.logEvLF && !first {
		return nil // the same read as last time
	}
	w.logEvLF = lf
	text := make(map[int]string, len(lf.Lines))
	for _, l := range lf.Lines {
		text[l.No] = l.Raw
	}
	type agg struct {
		e     logs.Event
		ranks []int
	}
	var order []string
	byTitle := map[string]*agg{}
	window := map[string]bool{}
	for _, e := range lf.Detected.Events {
		if !interesting(e.Kind) {
			continue
		}
		key := fmt.Sprintf("%s|%s|%d|", e.Kind, e.Title, e.Rank)
		if !perWindow(e.Kind) {
			key += text[e.Line]
		}
		if window[key] {
			continue
		}
		window[key] = true
		if first || w.logSeen[key] {
			continue
		}
		a := byTitle[e.Title]
		if a == nil {
			a = &agg{e: e}
			byTitle[e.Title] = a
			order = append(order, e.Title)
		}
		if e.Rank >= 0 {
			a.ranks = append(a.ranks, e.Rank)
		}
		a.ranks = append(a.ranks, e.Ranks...)
	}
	w.logSeen = window
	var out []Event
	for i, t := range order {
		if i == 5 {
			out = append(out, Event{At: at, Sev: report.Info, Kind: "log", Text: fmt.Sprintf("… and %d more log events: gpudx logs timeline %s", len(order)-5, lf.Path)})
			break
		}
		a := byTitle[t]
		rs := uniqInts(a.ranks)
		text := strings.TrimSpace(a.e.Title)
		if len(rs) > 0 && !strings.Contains(strings.ToLower(text), "rank") {
			text = rankWord(rs) + ": " + text
		}
		out = append(out, Event{At: at, Sev: report.FromLevel(a.e.Level), Kind: "log", Ranks: rs, Text: "log: " + text})
	}
	return out
}

// perWindow: detectors that report one event per rank and log window ("the first error
// in view"), so the line they point at moves as the window slides.
func perWindow(k logs.Kind) bool {
	switch k {
	case logs.KindError, logs.KindNCCLError, logs.KindOOM, logs.KindException, logs.KindHeartbeat:
		return true
	}
	return false
}

func interesting(k logs.Kind) bool {
	switch k {
	case logs.KindFault, logs.KindError, logs.KindTimeout, logs.KindDesync, logs.KindDump, logs.KindHeartbeat,
		logs.KindException, logs.KindExit, logs.KindTeardown, logs.KindRestart, logs.KindInitFail, logs.KindNCCLError,
		logs.KindResume, logs.KindJobFailed, logs.KindJobOK, logs.KindOOM, logs.KindXid:
		return true
	}
	return false
}

// healthEvents compares two health checks: new Xids, and GPUs whose verdict got worse.
func (w *watcher) healthEvents(prev, cur *health.Report, at time.Time, gpus []int) []Event {
	if cur == nil {
		return nil
	}
	mine := map[int]bool{}
	for _, g := range gpus {
		mine[g] = true
	}
	byPCI := map[string]int{}
	for _, g := range cur.GPUs {
		byPCI[xid.NormalizePCI(g.PCI)] = g.Index
	}
	var out []Event
	for _, e := range cur.XidEvents {
		key := fmt.Sprintf("xid|%s|%d|%s|%d", e.PCI, e.Code, e.Time, e.Line)
		if w.seen[key] {
			continue
		}
		w.seen[key] = true
		if prev == nil {
			continue // already there before we started watching
		}
		k := xid.Get(e.Code)
		who := "GPU at " + e.PCI
		if i, ok := byPCI[xid.NormalizePCI(e.PCI)]; ok {
			who = fmt.Sprintf("GPU %d", i)
			if len(mine) > 0 && !mine[i] {
				who += " (not this job's)"
			}
		}
		sev := report.FromLevel(k.Severity)
		if sev == report.None {
			sev = report.Info
		}
		out = append(out, Event{At: at, Sev: sev, Kind: "xid", Text: fmt.Sprintf("%s: Xid %d, %s: %s (gpudx xid %d)", who, e.Code, k.Name, k.Advice, e.Code)})
	}
	if prev == nil {
		return out
	}
	before := map[int]health.Verdict{}
	for _, g := range prev.GPUs {
		before[g.Index] = g.Verdict
	}
	for _, g := range cur.GPUs {
		if len(mine) > 0 && !mine[g.Index] {
			continue
		}
		if b, ok := before[g.Index]; ok && g.Verdict > b {
			why := strings.Join(g.Reasons, "; ")
			sev := report.Warn
			if g.Verdict >= health.ResetGPU {
				sev = report.Bad
			}
			out = append(out, Event{At: at, Sev: sev, Kind: "health", Text: fmt.Sprintf("GPU %d health: %s → %s (%s)", g.Index, b, g.Verdict, why)})
		}
	}
	return out
}

func rankWord(rs []int) string {
	if len(rs) == 1 {
		return fmt.Sprintf("rank %d", rs[0])
	}
	return "ranks " + ui.Ranks(rs)
}

func gpuWord(ros []rankObs, rs []int) string { return gpuWordAs(ros, rs, rankWord) }

func gpuWordAs(ros []rankObs, rs []int, rankWord func([]int) string) string {
	var gs []int
	for _, ro := range ros {
		if ro.gpu >= 0 {
			gs = append(gs, ro.gpu)
		}
	}
	if len(gs) == 0 {
		return rankWord(rs)
	}
	return insight.GPUList(uniqInts(gs)) + " (" + rankWord(rs) + ")"
}

func endpointWord(ros []rankObs, rs []int) string {
	var ps []string
	for _, ro := range ros {
		ps = append(ps, fmt.Sprintf(":%d", ro.port))
	}
	if len(ps) == 1 {
		return "endpoint " + ps[0]
	}
	return "endpoints " + shortList(ps, 4)
}

// readingText is "0%, 42 W" for one GPU, "100%, ~73 W" for several.
func readingText(ros []rankObs) string {
	u, w, n := 0.0, 0.0, 0
	for _, ro := range ros {
		if !math.IsNaN(ro.util) && !math.IsNaN(ro.watts) {
			u, w, n = u+ro.util, w+ro.watts, n+1
		}
	}
	if n == 0 {
		return "no reading"
	}
	if n == 1 {
		return fmt.Sprintf("%s, %.0f W", ui.Pct(u), w)
	}
	return fmt.Sprintf("%s, ~%.0f W", ui.Pct(u/float64(n)), w/float64(n))
}

func actMeaning(a insight.Activity) string {
	switch a {
	case insight.Spin:
		return ": busy but not computing (waiting: a collective, or a kernel that spins)"
	case insight.Idle:
		return ": nothing running on it"
	}
	return ""
}

func shortList(xs []string, n int) string {
	if len(xs) <= n {
		return strings.Join(xs, ", ")
	}
	return strings.Join(xs[:n], ", ") + fmt.Sprintf(" +%d more", len(xs)-n)
}

func uniqInts(xs []int) []int {
	if len(xs) == 0 {
		return nil
	}
	s := append([]int(nil), xs...)
	sort.Ints(s)
	out := s[:1]
	for _, x := range s[1:] {
		if x != out[len(out)-1] {
			out = append(out, x)
		}
	}
	return out
}
