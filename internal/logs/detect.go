package logs

import (
	"fmt"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/ui"
)

// Kind is the type of an incident event.
type Kind string

// Event kinds produced by Detect.
const (
	KindStart     Kind = "start"             // torchrun launched the job
	KindCommUp    Kind = "nccl-ready"        // NCCL communicator initialised
	KindTransport Kind = "transport"         // NCCL transport chosen between ranks
	KindFault     Kind = "fault"             // the application logged a FAULT
	KindError     Kind = "first-error"       // first E/F-level line of a rank in an attempt
	KindLastStep  Kind = "last-progress"     // last training step logged before trouble
	KindTimeout   Kind = "watchdog-timeout"  // NCCL watchdog caught a collective timeout
	KindDesync    Kind = "desync-report"     // ProcessGroupNCCL desync report names a rank
	KindDump      Kind = "fr-dump"           // Flight Recorder dump triggered / requested
	KindStaleDump Kind = "stale-dump-signal" // a dump request left over from an earlier attempt
	KindHeartbeat Kind = "heartbeat-kill"    // the heartbeat monitor terminated the process
	KindException Kind = "exception"         // Python exception / "exiting with error"
	KindExit      Kind = "exit"              // torchrun saw a worker exit
	KindTeardown  Kind = "teardown"          // torchrun SIGTERMs the rest of the gang
	KindRestart   Kind = "restart"           // a new attempt started
	KindInitFail  Kind = "nccl-init-fail"    // NCCL failed while creating a communicator
	KindNCCLError Kind = "nccl-error"        // NCCL WARN / error code after init
	KindResume    Kind = "resume"            // resumed from a checkpoint (or fresh start)
	KindJobFailed Kind = "job-failed"        // torchrun's final "<script> FAILED"
	KindJobOK     Kind = "job-succeeded"     // torchrun reported success
	KindOOM       Kind = "oom"               // out of memory
	KindXid       Kind = "xid"               // NVIDIA driver Xid
	KindStack     Kind = "stack-dump"        // a Python stack dump of the current thread
)

// Event is one thing that happened, found by a detector. After collapsing, Ranks lists
// every rank that reported the same event.
type Event struct {
	Time     time.Time `json:"time,omitzero"`
	Exact    bool      `json:"exact_time"`
	Kind     Kind      `json:"kind"`
	Level    ui.Level  `json:"-"`
	Severity string    `json:"severity"`
	Rank     int       `json:"-"`
	Ranks    []int     `json:"ranks,omitempty"`
	Agent    bool      `json:"agent,omitempty"` // reported by the torchrun agent
	Title    string    `json:"title"`
	Detail   string    `json:"detail,omitempty"`
	File     string    `json:"file"`
	Line     int       `json:"line"`
	Attempt  int       `json:"attempt"`

	Seq       int64  `json:"seq,omitempty"`
	LastDone  int64  `json:"last_completed,omitempty"`
	Op        string `json:"op,omitempty"`
	Numel     int64  `json:"numel,omitempty"`
	DurMS     int64  `json:"duration_ms,omitempty"`
	TimeoutMS int64  `json:"timeout_ms,omitempty"`
	Step      *int   `json:"step,omitempty"`
	ExitCode  *int   `json:"exit_code,omitempty"`
	Signal    string `json:"signal,omitempty"`
	PID       int    `json:"pid,omitempty"`
	Culprit   *int   `json:"culprit_rank,omitempty"`
	Transport string `json:"transport,omitempty"`
	Thread    string `json:"thread,omitempty"`
	Frame     string `json:"frame,omitempty"`

	order int // position in the source log, for stable ordering
}

func intp(n int) *int { return &n }

// Identity is where one rank ran in one attempt.
type Identity struct {
	Attempt   int    `json:"attempt"`
	Rank      int    `json:"rank"`
	World     int    `json:"world,omitempty"`
	Host      string `json:"host,omitempty"`
	Pod       string `json:"pod,omitempty"`
	GPU       string `json:"gpu,omitempty"` // UUID when the app logs it
	CudaDev   int    `json:"cuda_dev"`
	BusID     string `json:"bus_id,omitempty"`
	PID       int    `json:"pid,omitempty"`
	LocalRank int    `json:"local_rank"`
	NNodes    int    `json:"nnodes,omitempty"`
	File      string `json:"file"`
}

// Via is one NCCL "Channel NN : a[x] -> b[y] via T" line.
type Via struct {
	Attempt   int    `json:"attempt"`
	Channel   int    `json:"channel"`
	Src       int    `json:"src"`
	Dst       int    `json:"dst"`
	Transport string `json:"transport"`
	Dir       string `json:"dir,omitempty"` // send/receive for NET
	Host      string `json:"host,omitempty"`
	PID       int    `json:"pid,omitempty"`
}

// Step is a training-progress line.
type Step struct {
	Attempt int
	Rank    int
	Step    int
	Time    time.Time
	Line    int
	File    string        // log name the line came from
	Exact   bool          // the line carried its own timestamp
	Dur     time.Duration // the step time the line reports ("step_time 121 ms"), 0 if none
	// Estimated: the line has no timestamp of its own and Time is the latest it can be:
	// the next line that has one, else the file's last write (Log.ModTime). Only a rank's
	// last step of an attempt is estimated.
	Estimated bool
	Rankless  bool // the line names no rank (Rank is -1): "step 10 loss 2.31"
}

// Detected is everything Detect found in one log.
type Detected struct {
	Log        *Log
	Events     []Event
	Identities []Identity
	Vias       []Via
	Env        map[int]map[string]string // attempt → NCCL_* overrides seen
	Steps      []Step
	Attempts   int // number of attempts seen (≥1)
	Blamed     *Blame
	LineAtt    []int // attempt of every line
	AgentPID   int   // torchrun agent process id (0 if no agent lines)
}

// Blame is torchrun's "Root Cause (first observed failure)" entry.
type Blame struct {
	Rank     int       `json:"rank"`
	ExitCode int       `json:"exit_code"`
	Signal   string    `json:"signal,omitempty"`
	Time     time.Time `json:"time,omitzero"`
	Host     string    `json:"host,omitempty"`
}

var (
	reWatchdog   = regexp.MustCompile(`Watchdog caught collective operation timeout: WorkNCCL\(SeqNum=(\d+), OpType=(\w+)(?:, NumelIn=(\d+))?(?:, NumelOut=\d+)?(?:, Timeout\(ms\)=(\d+))?\) ran for (\d+) milliseconds`)
	rePGStatus   = regexp.MustCompile(`failure detected by watchdog at work sequence id: (\d+) PG status: last enqueued work: (-?\d+), last started work: (-?\d+)(?: \(\w+\))?, last completed work: (-?\d+)`)
	reNotJoined  = regexp.MustCompile(`\[(\d+)\] finished collective #(\d+), but didn't join collective #(\d+)`)
	reNotDone    = regexp.MustCompile(`\[(\d+)\] joined but didn't finish collective #(\d+)`)
	reDumpRecv   = regexp.MustCompile(`Received a dump signal due to a collective timeout from (this local rank|\s*rank (\d+))(?:.*?Last enqueued NCCL work: (-?\d+), last completed NCCL work: (-?\d+))?`)
	reDumpSeen   = regexp.MustCompile(`Observed flight recorder dump signal from another rank`)
	reHeartbeat  = regexp.MustCompile(`Terminating the process after attempting to dump debug info|Heartbeat monitor timed out|watchdog got stuck for (\d+) seconds`)
	reWorkerFail = regexp.MustCompile(`failed \(exitcode: (-?\d+)\) local_rank: (\d+) \(pid: (\d+)\)`)
	reCloseSig   = regexp.MustCompile(`Sending process (\d+) closing signal (SIG\w+)`)
	reWillRetry  = regexp.MustCompile(`Worker group FAILED\. (\d+)/(\d+) attempts left|Restarting worker group|will restart worker group`)
	reJobFailed  = regexp.MustCompile(`^(\S+) FAILED\s*$`)
	reSumRank    = regexp.MustCompile(`^\s*rank\s*:\s*(\d+)`)
	reSumExit    = regexp.MustCompile(`^\s*exitcode\s*:\s*(-?\d+)(?:.*\((SIG\w+)\))?`)
	reSumHost    = regexp.MustCompile(`^\s*host\s*:\s*(\S+)`)
	reJobOK      = regexp.MustCompile(`(?i)worker group successfully finished|training (?:complete|finished|done)\b`)
	reNCCLWarn   = regexp.MustCompile(`NCCL WARN (.*)`)
	reNCCLCode   = regexp.MustCompile(`\b(ncclRemoteError|ncclSystemError|ncclInternalError|ncclUnhandledCudaError|ncclInvalidUsage|ncclInvalidArgument)\b`)
	reResume     = regexp.MustCompile(`(?i)\b(?:resum\w*|load(?:ed|ing)?|restor\w*)\b[^\n]*?\bcheckpoint\b[^\n]*?\b(?:step|iter(?:ation)?|global_step|update)[ =:_]*(\d+)`)
	reFresh      = regexp.MustCompile(`(?i)no checkpoint found|starting from scratch|training from scratch`)
	reStep       = regexp.MustCompile(`(?i)\b(?:step|iter(?:ation)?|update)["']?[ =:]*(\d+)\b`) // "update 20": PPO/RL trainers
	reStepDur    = regexp.MustCompile(`(?i)\b(?:step[_ ]?time|time[/_ ]?step|iter[_ ]?time|time[/_ ]?iter|batch[_ ]?time|elapsed[_ ]?time[_ ]?per[_ ]?iteration(?: \(ms\))?)[ =:]*([\d.]+)\s*(ms|s|sec)?\b`)
	reFault      = regexp.MustCompile(`\bFAULT\b:?\s*(.*)`)
	reException  = regexp.MustCompile(`^([A-Za-z_][\w.]*(?:Error|Exception|Interrupt))(?::\s*(.*))?$`)
	reExiting    = regexp.MustCompile(`exiting with error:?\s*(.*)`)
	reOOM        = regexp.MustCompile(`(?i)CUDA out of memory|OutOfMemoryError|out of memory|oom-kill|Killed process \d+`)
	reXid        = regexp.MustCompile(`NVRM: Xid \(([^)]*)\): (\d+),?\s*(.*)`)
	reStackHead  = regexp.MustCompile(`^(Current thread|Thread) (0x[0-9a-fA-F]+) \(most recent call first\):|^Thread (\d+) \((?:active|idle)[^)]*\): "?([^"]*)"?`)
	reStackFrame = regexp.MustCompile(`^\s+File "([^"]+)", line (\d+) in (\S+)|^\s+(\S+) \(([^():]+):(\d+)\)\s*$`)
	reIdentity   = regexp.MustCompile(`\bworld=(\d+)\b`)
	reKV         = regexp.MustCompile(`\b(node|pod|gpu|attempt|host|local_rank)=(\S+)`)
	reInitFull   = regexp.MustCompile(`ncclCommInitRank\w* comm (0x[0-9a-f]+) rank (\d+) nranks (\d+) cudaDev (\d+)(?: nvmlDev \d+)? busId ([0-9a-f]+)(?: commId (0x[0-9a-f]+))?(?: - Init (START|COMPLETE))?`)
	reCommInfo   = regexp.MustCompile(`comm 0x[0-9a-f]+ rank (\d+) nRanks (\d+) nNodes (\d+) localRanks \d+ localRank (\d+)`)
	reVia        = regexp.MustCompile(`Channel (\d+)(?:/\d+)? : (\d+)\[(\d+)\] -> (\d+)\[(\d+)\](?: \[(send|receive)\])? via (\S+)`)
	reEnvSet     = regexp.MustCompile(`(NCCL_\w+) set by environment to (\S+)`)
)

var signals = map[int]string{1: "SIGHUP", 2: "SIGINT", 3: "SIGQUIT", 4: "SIGILL", 6: "SIGABRT", 7: "SIGBUS", 8: "SIGFPE", 9: "SIGKILL", 11: "SIGSEGV", 13: "SIGPIPE", 15: "SIGTERM"}

// SignalName turns a torchrun exit code into a signal name: -6 → SIGABRT.
func SignalName(code int) string {
	if code < 0 {
		if s, ok := signals[-code]; ok {
			return s
		}
		return "signal " + strconv.Itoa(-code)
	}
	if code > 128 {
		if s, ok := signals[code-128]; ok {
			return s
		}
	}
	return ""
}

type detector struct {
	d          *Detected
	attempt    int
	pending    bool // torchrun saw a failure; the next worker output belongs to a new attempt
	retryInfo  string
	finished   bool
	rankPID    map[int]int
	initDone   map[int]bool
	once       map[string]bool
	bad        map[[2]int]bool
	lastStep   map[[2]int]Step // (attempt, rank) → last step before trouble
	observed   map[int]*Event
	stack      *stackBlock
	summary    int // 0 none, 1 failures section, 2 root cause section
	blame      *Blame
	jobFailIdx int
	lastTO     map[int]int     // rank → index of its latest timeout event
	noted      map[[2]int]bool // (attempt, rank) already has a warning or worse
}

type stackBlock struct {
	thread  string
	current bool
	frames  [][3]string // file, line, func
	line    *Line
	order   int
}

// Detect runs every detector over one log.
func Detect(l *Log) *Detected {
	d := &Detected{Log: l, Env: map[int]map[string]string{}, LineAtt: make([]int, len(l.Lines))}
	st := &detector{d: d, rankPID: map[int]int{}, initDone: map[int]bool{}, once: map[string]bool{},
		bad: map[[2]int]bool{}, lastStep: map[[2]int]Step{}, observed: map[int]*Event{}, jobFailIdx: -1, lastTO: map[int]int{}, noted: map[[2]int]bool{}}
	for i := range l.Lines {
		st.line(&l.Lines[i], i)
		d.LineAtt[i] = st.attempt
	}
	st.flushStack()
	estimateStepTimes(d)
	for _, ev := range st.observed {
		d.Events = append(d.Events, *ev)
	}
	// Last training step logged before each attempt's first sign of trouble.
	for k, s := range st.lastStep {
		if !st.bad[[2]int{k[0], -2}] {
			continue // no incident in this attempt
		}
		st.emitAt(Event{Kind: KindLastStep, Level: ui.Info, Rank: s.Rank, Title: "Last step logged", Detail: fmt.Sprintf("step %d", s.Step), Step: intp(s.Step),
			Attempt: k[0], Time: s.Time, Exact: true, Line: s.Line, order: s.Line*16 - 1})
	}
	sort.SliceStable(d.Events, func(i, j int) bool { return d.Events[i].order < d.Events[j].order })
	for i := range d.Events {
		if e := &d.Events[i]; e.Kind == KindTransport {
			fillTransport(e, d.Vias)
		}
	}
	d.Attempts = st.attempt + 1
	d.Blamed = st.blame
	if st.blame != nil && st.jobFailIdx >= 0 {
		for i := range d.Events {
			if d.Events[i].Kind == KindJobFailed {
				b := st.blame
				d.Events[i].Detail = fmt.Sprintf("torchrun Root Cause: rank %d (%s)", b.Rank, exitText(b.ExitCode, b.Signal))
				r := b.Rank
				d.Events[i].Culprit = &r
			}
		}
	}
	return d
}

func exitText(code int, sig string) string {
	if sig == "" {
		sig = SignalName(code)
	}
	if sig != "" {
		return fmt.Sprintf("%s, exit code %d", sig, code)
	}
	return fmt.Sprintf("exit code %d", code)
}

func (st *detector) emit(ln *Line, i int, ev Event) {
	ev.File, ev.Line = ln.File, ln.No
	ev.Time, ev.Exact = ln.Time, ln.Exact
	ev.order = i * 16
	if ev.Kind != KindRestart {
		ev.Attempt = st.attempt
	}
	st.emitAt(ev)
}

func (st *detector) emitAt(ev Event) {
	ev.Severity = ev.Level.String()
	if ev.Rank >= 0 {
		ev.Ranks = []int{ev.Rank}
	}
	if ev.Level == ui.Bad {
		st.bad[[2]int{ev.Attempt, ev.Rank}] = true
		st.bad[[2]int{ev.Attempt, -2}] = true
	}
	if ev.Level >= ui.Warn {
		st.noted[[2]int{ev.Attempt, ev.Rank}] = true
	}
	if ev.File == "" {
		ev.File = st.d.Log.Name
	}
	st.d.Events = append(st.d.Events, ev)
}

func (st *detector) oneShot(key string) bool {
	if st.once[key] {
		return false
	}
	st.once[key] = true
	return true
}

func (st *detector) newAttempt(ln *Line, i int, n int, why string) {
	if n <= st.attempt {
		return
	}
	st.attempt = n
	st.pending = false
	st.rankPID = map[int]int{}
	detail := why
	if st.retryInfo != "" {
		detail += " (" + st.retryInfo + ")"
		st.retryInfo = ""
	}
	st.emit(ln, i, Event{Kind: KindRestart, Level: ui.Info, Rank: -1, Agent: true, Title: fmt.Sprintf("Restart: attempt %d", n), Detail: detail, Attempt: n})
}

func (st *detector) line(ln *Line, i int) {
	s := ln.Msg
	raw := ln.Raw

	// --- attempt bookkeeping ---
	if ln.Rank >= 0 && !ln.Agent && strings.Contains(s, "world=") && reIdentity.MatchString(s) {
		kv := map[string]string{}
		for _, m := range reKV.FindAllStringSubmatch(s, -1) {
			kv[m[1]] = m[2]
		}
		if a, err := strconv.Atoi(kv["attempt"]); err == nil && a > st.attempt {
			st.newAttempt(ln, i, a, "workers started again")
		}
		id := Identity{Attempt: st.attempt, Rank: ln.Rank, Host: kv["node"], Pod: kv["pod"], GPU: kv["gpu"], CudaDev: -1, LocalRank: -1, File: ln.File}
		if id.Host == "" {
			id.Host = kv["host"]
		}
		if m := reIdentity.FindStringSubmatch(s); m != nil {
			id.World = atoi(m[1])
		}
		if lr, err := strconv.Atoi(kv["local_rank"]); err == nil {
			id.LocalRank = lr
		}
		st.d.Identities = append(st.d.Identities, id)
	}
	if st.pending && !st.finished && !ln.Agent && (ln.Rank >= 0 || ln.NCCL) {
		st.newAttempt(ln, i, st.attempt+1, "torchrun restarted the workers")
	}
	if ln.NCCL && ln.Rank >= 0 && ln.PID > 0 {
		if prev, ok := st.rankPID[ln.Rank]; ok && prev != ln.PID && !st.finished {
			if _, isWorld := st.d.Log.PIDRank[ln.PID]; isWorld {
				st.newAttempt(ln, i, st.attempt+1, "new worker processes")
			}
		}
		if _, isWorld := st.d.Log.PIDRank[ln.PID]; isWorld {
			st.rankPID[ln.Rank] = ln.PID
		}
	}

	// --- stack dumps (multi-line) ---
	if m := find(reStackHead, raw, "most recent call first", "Thread "); m != nil {
		st.flushStack()
		b := &stackBlock{line: ln, order: i * 16}
		if m[2] != "" {
			b.thread, b.current = m[2], m[1] == "Current thread"
		} else {
			b.thread, b.current = m[3], strings.Contains(raw, "active")
		}
		st.stack = b
		return
	}
	if st.stack != nil {
		if m := reStackFrame.FindStringSubmatch(raw); m != nil {
			if m[1] != "" {
				st.stack.frames = append(st.stack.frames, [3]string{m[1], m[2], m[3]})
			} else {
				st.stack.frames = append(st.stack.frames, [3]string{m[5], m[6], m[4]})
			}
			return
		}
		if strings.TrimSpace(raw) == "<no Python frame>" {
			return
		}
		st.flushStack()
	}

	// --- torchrun agent lines ---
	if ln.Agent {
		if st.d.AgentPID == 0 {
			if m := reGlog.FindStringSubmatch(raw); m != nil {
				st.d.AgentPID = atoi(m[8])
			}
		}
		switch {
		case strings.Contains(ln.Src, "run.py") && st.oneShot("start"):
			st.emit(ln, i, Event{Kind: KindStart, Level: ui.Info, Rank: -1, Agent: true, Title: "torchrun started", Detail: agentPID(raw)})
		case reWorkerFail.MatchString(s):
			m := reWorkerFail.FindStringSubmatch(s)
			code, lr, pid := atoi(m[1]), atoi(m[2]), atoi(m[3])
			rank := lr
			if r, ok := st.d.Log.PIDRank[pid]; ok {
				rank = r
			}
			sig := SignalName(code)
			st.emit(ln, i, Event{Kind: KindExit, Level: ui.Bad, Rank: rank, Agent: true, Title: "Worker failed", Detail: "torchrun saw it exit: " + exitText(code, sig),
				ExitCode: intp(code), Signal: sig, PID: pid})
			st.pending = true
		case reCloseSig.MatchString(s):
			m := reCloseSig.FindStringSubmatch(s)
			pid := atoi(m[1])
			rank := -1
			if r, ok := st.d.Log.PIDRank[pid]; ok {
				rank = r
			}
			st.emit(ln, i, Event{Kind: KindTeardown, Level: ui.Info, Rank: rank, Agent: true, Title: "torchrun stops the gang", Detail: m[2] + " to the remaining workers", Signal: m[2], PID: pid})
		case reWillRetry.MatchString(s):
			m := reWillRetry.FindStringSubmatch(s)
			st.pending = true
			if m[1] != "" {
				st.retryInfo = fmt.Sprintf("%s/%s attempts left", m[1], m[2])
			}
		case reJobOK.MatchString(s) && st.oneShot("ok"):
			st.emit(ln, i, Event{Kind: KindJobOK, Level: ui.Good, Rank: -1, Agent: true, Title: "Job succeeded", Detail: "torchrun: worker group finished"})
			st.finished = true
		}
		return
	}

	// --- torchrun final summary block ---
	if m := reJobFailed.FindStringSubmatch(strings.TrimSpace(raw)); m != nil && ln.Rank < 0 {
		st.finished = true
		st.pending = false
		st.summary = 1
		st.jobFailIdx = len(st.d.Events)
		st.emit(ln, i, Event{Kind: KindJobFailed, Level: ui.Bad, Rank: -1, Agent: true, Title: "Job FAILED", Detail: m[1] + " failed"})
		return
	}
	if st.summary > 0 {
		t := strings.TrimSpace(raw)
		switch {
		case strings.HasPrefix(t, "Root Cause"):
			st.summary = 2
			st.blame = &Blame{Rank: -1}
		case st.summary == 2 && reSumRank.MatchString(raw):
			st.blame.Rank = atoi(reSumRank.FindStringSubmatch(raw)[1])
		case st.summary == 2 && reSumExit.MatchString(raw):
			m := reSumExit.FindStringSubmatch(raw)
			st.blame.ExitCode, st.blame.Signal = atoi(m[1]), m[2]
			if st.blame.Signal == "" {
				st.blame.Signal = SignalName(st.blame.ExitCode)
			}
		case st.summary == 2 && reSumHost.MatchString(raw):
			st.blame.Host = reSumHost.FindStringSubmatch(raw)[1]
		case st.summary == 2 && reFieldTime.MatchString(raw):
			st.blame.Time = ln.Time
		case st.summary == 2 && strings.HasPrefix(t, "====="):
			st.summary = 0
		}
		return
	}

	// --- NCCL lines ---
	if ln.NCCL {
		if m := reInitFull.FindStringSubmatch(s); m != nil {
			rank, nranks := atoi(m[2]), atoi(m[3])
			if m[7] == "COMPLETE" {
				st.initDone[ln.PID] = true
				st.emit(ln, i, Event{Kind: KindCommUp, Level: ui.Good, Rank: rank, Title: "NCCL communicator ready", Detail: fmt.Sprintf("%d ranks", nranks), PID: ln.PID})
			} else {
				st.d.Identities = append(st.d.Identities, Identity{Attempt: st.attempt, Rank: rank, World: nranks, Host: ln.Host, CudaDev: atoi(m[4]), BusID: m[5], PID: ln.PID, LocalRank: -1, File: ln.File})
			}
			return
		}
		if m := reCommInfo.FindStringSubmatch(s); m != nil {
			rank := atoi(m[1])
			for j := len(st.d.Identities) - 1; j >= 0; j-- {
				id := &st.d.Identities[j]
				if id.Attempt == st.attempt && id.Rank == rank && id.PID == ln.PID {
					id.NNodes, id.LocalRank = atoi(m[3]), atoi(m[4])
					break
				}
			}
			return
		}
		if m := reVia.FindStringSubmatch(s); m != nil {
			v := Via{Attempt: st.attempt, Channel: atoi(m[1]), Src: atoi(m[2]), Dst: atoi(m[4]), Dir: m[6], Transport: m[7], Host: ln.Host, PID: ln.PID}
			st.d.Vias = append(st.d.Vias, v)
			fam := TransportFamily(v.Transport)
			if st.oneShot(fmt.Sprintf("via|%d|%s", st.attempt, fam)) {
				st.emit(ln, i, Event{Kind: KindTransport, Level: transportLevel(fam), Rank: -1, Title: "NCCL transport: " + fam, Detail: v.Transport + " · " + TransportMeaning(fam), Transport: v.Transport})
			}
			return
		}
		if m := reEnvSet.FindStringSubmatch(s); m != nil {
			if st.d.Env[st.attempt] == nil {
				st.d.Env[st.attempt] = map[string]string{}
			}
			st.d.Env[st.attempt][m[1]] = m[2]
			return
		}
	}
	if m := find(reNCCLWarn, raw, "NCCL WARN"); m != nil {
		st.ncclError(ln, i, strings.TrimSpace(stripSrc(m[1])))
		return
	}

	// --- ProcessGroupNCCL / c10d ---
	if m := find(reWatchdog, s, "Watchdog caught"); m != nil {
		seq, _ := strconv.ParseInt(m[1], 10, 64)
		if !st.oneShot(fmt.Sprintf("to|%d|%d|%d", st.attempt, ln.Rank, seq)) {
			return
		}
		numel, _ := strconv.ParseInt(m[3], 10, 64)
		tmo, _ := strconv.ParseInt(m[4], 10, 64)
		dur, _ := strconv.ParseInt(m[5], 10, 64)
		detail := fmt.Sprintf("#%d %s", seq, m[2])
		if numel > 0 {
			detail += " (" + commas(numel) + " elems)"
		}
		detail += " ran " + ui.Dur(time.Duration(dur)*time.Millisecond)
		if tmo > 0 {
			detail += ", timeout " + ui.Dur(time.Duration(tmo)*time.Millisecond)
		}
		st.lastTO[ln.Rank] = len(st.d.Events)
		st.emit(ln, i, Event{Kind: KindTimeout, Level: ui.Bad, Rank: ln.Rank, Title: "NCCL watchdog timeout", Detail: detail, Seq: seq, Op: m[2], Numel: numel, DurMS: dur, TimeoutMS: tmo})
		return
	}
	if m := find(rePGStatus, s, "failure detected by watchdog"); m != nil {
		if j, ok := st.lastTO[ln.Rank]; ok && j < len(st.d.Events) {
			ev := &st.d.Events[j]
			ev.LastDone, _ = strconv.ParseInt(m[4], 10, 64)
			ev.Detail += fmt.Sprintf("; last completed #%s, enqueued up to #%s", m[4], m[2])
		}
		return
	}
	if m := find(reNotJoined, s, "didn't join"); m != nil {
		c, done, seq := atoi(m[1]), atoi(m[2]), atoi(m[3])
		if st.oneShot(fmt.Sprintf("nj|%d|%d|%d", st.attempt, c, seq)) {
			det := fmt.Sprintf("finished #%d but never joined #%d", done, seq)
			if ln.Rank >= 0 {
				det += fmt.Sprintf(" (reported by rank %d)", ln.Rank)
			}
			st.emit(ln, i, Event{Kind: KindDesync, Level: ui.Bad, Rank: c, Title: "Desync report: culprit", Detail: det, Culprit: intp(c), Seq: int64(seq), LastDone: int64(done)})
		}
		return
	}
	if m := find(reNotDone, s, "didn't finish"); m != nil {
		c, seq := atoi(m[1]), atoi(m[2])
		if st.oneShot(fmt.Sprintf("nd|%d|%d|%d", st.attempt, c, seq)) {
			st.emit(ln, i, Event{Kind: KindDesync, Level: ui.Bad, Rank: c, Title: "Desync report: stuck rank", Detail: fmt.Sprintf("joined #%d but never finished it", seq), Culprit: intp(c), Seq: int64(seq)})
		}
		return
	}
	if m := find(reDumpRecv, s, "dump signal"); m != nil {
		delete(st.observed, ln.Rank)
		from := "its own timeout"
		if m[2] != "" {
			from = "rank " + m[2] + " (via TCPStore)"
		}
		if m[3] == "-1" && m[4] == "-1" {
			if st.oneShot(fmt.Sprintf("stale|%d|%d", st.attempt, ln.Rank)) {
				st.emit(ln, i, Event{Kind: KindStaleDump, Level: ui.Warn, Rank: ln.Rank, Title: "Stale FR dump signal", Detail: "nothing has run yet (last enqueued -1): request left over from an earlier attempt, from " + from})
			}
			return
		}
		if st.oneShot(fmt.Sprintf("dump|%d|%d", st.attempt, ln.Rank)) {
			det := "requested by " + from
			if m[2] == "" {
				det = "triggered by " + from
			}
			if m[3] != "" {
				det += fmt.Sprintf("; last enqueued #%s, last completed #%s", m[3], m[4])
			}
			st.emit(ln, i, Event{Kind: KindDump, Level: ui.Info, Rank: ln.Rank, Title: "Flight Recorder dump", Detail: det})
		}
		return
	}
	if strings.Contains(s, "flight recorder dump signal") && reDumpSeen.MatchString(s) {
		if _, ok := st.observed[ln.Rank]; !ok && !st.once[fmt.Sprintf("dump|%d|%d", st.attempt, ln.Rank)] {
			ev := Event{Kind: KindDump, Level: ui.Info, Rank: ln.Rank, Title: "Flight Recorder dump", Detail: "requested by another rank (via TCPStore)",
				File: ln.File, Line: ln.No, Time: ln.Time, Exact: ln.Exact, Attempt: st.attempt, Severity: ui.Info.String(), order: i * 16}
			if ln.Rank >= 0 {
				ev.Ranks = []int{ln.Rank}
			}
			st.observed[ln.Rank] = &ev
		}
		return
	}
	if m := find(reHeartbeat, s, "Terminating the process", "Heartbeat monitor", "watchdog got stuck"); m != nil {
		if st.oneShot(fmt.Sprintf("hb|%d|%d", st.attempt, ln.Rank)) {
			det := "ProcessGroupNCCL terminated the process after dumping debug info"
			if m[1] != "" {
				det = "watchdog stuck for " + m[1] + " s; process terminated"
			}
			st.emit(ln, i, Event{Kind: KindHeartbeat, Level: ui.Bad, Rank: ln.Rank, Title: "Killed by heartbeat monitor", Detail: det})
		}
		return
	}
	if m := find(reNCCLCode, s, "nccl"); m != nil {
		st.ncclError(ln, i, firstSentence(s, 140))
		return
	}

	// --- application lines ---
	if m := find(reFault, s, "FAULT"); m != nil && ln.Rank >= 0 && !ln.NCCL && !isExceptionText(s) {
		if st.oneShot(fmt.Sprintf("fault|%d|%d|%s", st.attempt, ln.Rank, m[1])) {
			st.emit(ln, i, Event{Kind: KindFault, Level: ui.Bad, Rank: ln.Rank, Title: "FAULT (app log)", Detail: firstSentence(m[1], 120)})
		}
		return
	}
	if m := find(reResume, s, "heckpoint"); m != nil && !ln.NCCL {
		step := atoi(m[1])
		if st.oneShot(fmt.Sprintf("res|%d|%d", st.attempt, ln.Rank)) {
			st.emit(ln, i, Event{Kind: KindResume, Level: ui.Info, Rank: ln.Rank, Title: "Resumed from checkpoint", Detail: fmt.Sprintf("step %d", step), Step: intp(step)})
		}
		return
	}
	if find(reFresh, s, "checkpoint", "scratch") != nil && !ln.NCCL {
		if st.oneShot(fmt.Sprintf("res|%d|%d", st.attempt, ln.Rank)) {
			st.emit(ln, i, Event{Kind: KindResume, Level: ui.Info, Rank: ln.Rank, Title: "Fresh start", Detail: "no checkpoint: starting from step 0", Step: intp(0)})
		}
		return
	}
	// A training step: "[rank 2] step 120 loss 2.31", or with no rank at all (a single
	// process, or a trainer that tags nothing): "step 120 loss 2.31".
	if !ln.NCCL && !ln.Agent && strings.Contains(strings.ToLower(s), "loss") {
		if m := reStep.FindStringSubmatch(s); m != nil {
			stp := Step{Attempt: st.attempt, Rank: ln.Rank, Step: atoi(m[1]), Time: ln.Time, Line: ln.No, File: ln.File, Exact: ln.Exact, Dur: stepDur(s), Rankless: ln.Rank < 0}
			st.d.Steps = append(st.d.Steps, stp)
			k := [2]int{st.attempt, ln.Rank}
			if !st.bad[k] && !st.bad[[2]int{st.attempt, -3}] {
				st.lastStep[k] = stp
			}
			return
		}
	}
	if m := find(reXid, s, "Xid"); m != nil {
		st.emit(ln, i, Event{Kind: KindXid, Level: ui.Bad, Rank: ln.Rank, Title: "Xid " + m[2], Detail: strings.TrimSpace(m[1] + " " + firstSentence(m[3], 100))})
		return
	}
	if find(reOOM, s, "memory", "Memory", "oom", "Killed process") != nil {
		if st.oneShot(fmt.Sprintf("oom|%d|%d", st.attempt, ln.Rank)) {
			st.emit(ln, i, Event{Kind: KindOOM, Level: ui.Bad, Rank: ln.Rank, Title: "Out of memory", Detail: firstSentence(s, 140)})
		}
		return
	}
	t := strings.TrimSpace(s)
	if m := find(reExiting, t, "exiting with error"); m != nil && ln.Rank >= 0 {
		if st.oneShot(fmt.Sprintf("exc|%d|%d", st.attempt, ln.Rank)) {
			st.emit(ln, i, Event{Kind: KindException, Level: ui.Bad, Rank: ln.Rank, Title: "Exited with error", Detail: firstSentence(m[1], 140)})
		}
		return
	}
	if m := find(reException, t, "Error", "Exception", "Interrupt"); m != nil && ln.Rank >= 0 && !strings.Contains(m[1], "ChildFailedError") {
		if st.oneShot(fmt.Sprintf("exc|%d|%d", st.attempt, ln.Rank)) {
			st.emit(ln, i, Event{Kind: KindException, Level: ui.Bad, Rank: ln.Rank, Title: "Exception", Detail: firstSentence(t, 140)})
		}
		return
	}
	if (ln.Level == 'E' || ln.Level == 'F') && ln.Rank >= 0 && !st.noted[[2]int{st.attempt, ln.Rank}] && !reDumpChatter.MatchString(s) {
		if st.oneShot(fmt.Sprintf("err|%d|%d", st.attempt, ln.Rank)) {
			msg := s
			if j := strings.Index(msg, "] "); j >= 0 && strings.HasPrefix(msg, "[") {
				msg = msg[j+2:]
			}
			st.emit(ln, i, Event{Kind: KindError, Level: ui.Bad, Rank: ln.Rank, Title: "First error", Detail: firstSentence(stripPGPrefix(msg), 140)})
		}
	}
}

// estimateStepTimes dates the last step of each rank and attempt whose line carries no
// timestamp (a trainer that prints "step 10 loss 2.31"): it happened no later than the
// next line that has one, or than the file's last write.
func estimateStepTimes(d *Detected) {
	last := map[[2]int]int{} // (attempt, rank) → its last step's index
	for i, s := range d.Steps {
		last[[2]int{s.Attempt, s.Rank}] = i
	}
	lines := d.Log.Lines
	for _, i := range last {
		s := &d.Steps[i]
		if s.Exact {
			continue
		}
		t := d.Log.ModTime
		k := sort.Search(len(lines), func(k int) bool { return lines[k].No > s.Line })
		for ; k < len(lines); k++ {
			if lines[k].Exact && !lines[k].Time.IsZero() {
				t = lines[k].Time
				break
			}
		}
		if !t.IsZero() {
			s.Time, s.Estimated = t, true
		}
	}
}

func (st *detector) ncclError(ln *Line, i int, msg string) {
	rank := ln.Rank
	pid := ln.PID
	if pid == 0 && rank >= 0 {
		pid = st.rankPID[rank]
	}
	if rank < 0 && pid == 0 {
		return // an unattributed traceback line repeating an error reported elsewhere
	}
	if pid > 0 && !st.initDone[pid] {
		if st.oneShot(fmt.Sprintf("ncclinit|%d|%d", st.attempt, rank)) {
			st.emit(ln, i, Event{Kind: KindInitFail, Level: ui.Bad, Rank: rank, Title: "NCCL init failed", Detail: msg, PID: pid})
		}
		return
	}
	if st.oneShot(fmt.Sprintf("nccl|%d|%d", st.attempt, rank)) {
		st.emit(ln, i, Event{Kind: KindNCCLError, Level: ui.Bad, Rank: rank, Title: "NCCL error", Detail: msg, PID: pid})
	}
}

func (st *detector) flushStack() {
	b := st.stack
	st.stack = nil
	if b == nil || !b.current || len(b.frames) == 0 {
		return
	}
	top := b.frames[0]
	frame := fmt.Sprintf("%s (%s:%s)", top[2], filepath.Base(top[0]), top[1])
	user := ""
	for _, f := range b.frames {
		if !isLibFrame(f[0]) {
			user = fmt.Sprintf("%s:%s %s", filepath.Base(f[0]), f[1], f[2])
			break
		}
	}
	det := "thread " + b.thread + " in " + frame
	if user != "" && !strings.HasPrefix(frame, strings.Fields(user)[1]) {
		det += " ← " + user
	}
	ev := Event{Kind: KindStack, Level: ui.Info, Rank: b.line.Rank, Title: "Stack dump", Detail: det, Thread: b.thread, Frame: frame,
		File: b.line.File, Line: b.line.No, Time: b.line.Time, Exact: b.line.Exact, order: b.order, Attempt: st.attempt}
	st.emitAt(ev)
}

func isLibFrame(file string) bool {
	return strings.Contains(file, "site-packages") || strings.Contains(file, "/lib/python3") || strings.Contains(file, "dist-packages") || strings.HasPrefix(file, "<")
}

func agentPID(raw string) string {
	if m := reGlog.FindStringSubmatch(raw); m != nil {
		return "agent pid " + m[8]
	}
	return ""
}

// reDumpChatter are E-level lines PyTorch prints around dumps and aborts; they are
// consequences, never the first error.
var reDumpChatter = regexp.MustCompile(`preparing to dump debug info|signal dumping|Stack trace of the failed collective|Some NCCL operations have failed|To avoid data inconsistency|Flight ?Recorder|dump debug info`)

var reSrcPrefix = regexp.MustCompile(`^[\w./-]+\.(?:cc|cpp|h|c):\d+ `)

func stripSrc(s string) string { return reSrcPrefix.ReplaceAllString(s, "") }

var rePGPrefix = regexp.MustCompile(`^(?:\[PG ID \d+ PG GUID [^\]]*\]\s*)+|^\[Rank \d+\]\s*`)

func stripPGPrefix(s string) string { return rePGPrefix.ReplaceAllString(s, "") }

// firstSentence trims s to its first line and at most n characters.
func firstSentence(s string, n int) string {
	s = strings.TrimSpace(s)
	if i := strings.Index(s, `\n`); i > 0 {
		s = s[:i]
	}
	if i := strings.IndexByte(s, '\n'); i > 0 {
		s = s[:i]
	}
	if len(s) > n {
		cut := strings.LastIndexByte(s[:n], ' ')
		if cut < n/2 {
			cut = n
		}
		s = s[:cut] + "…"
	}
	return s
}

func commas(n int64) string {
	s := strconv.FormatInt(n, 10)
	var b strings.Builder
	for i, c := range s {
		if i > 0 && (len(s)-i)%3 == 0 && c != '-' {
			b.WriteByte(',')
		}
		b.WriteRune(c)
	}
	return b.String()
}

// fillTransport names the rank pairs and channel count of a transport event.
func fillTransport(e *Event, vias []Via) {
	fam := TransportFamily(e.Transport)
	pairs := map[[2]int]bool{}
	chans := map[[3]int]bool{}
	var ranks []int
	for _, v := range vias {
		if v.Attempt != e.Attempt || TransportFamily(v.Transport) != fam {
			continue
		}
		a, b := min(v.Src, v.Dst), max(v.Src, v.Dst)
		pairs[[2]int{a, b}] = true
		chans[[3]int{v.Src, v.Dst, v.Channel}] = true
		for _, r := range []int{v.Src, v.Dst} {
			if !containsInt(ranks, r) {
				ranks = append(ranks, r)
			}
		}
	}
	sort.Ints(ranks)
	e.Ranks = ranks
	what := ""
	if len(pairs) == 1 {
		for p := range pairs {
			what = fmt.Sprintf("ranks %d↔%d", p[0], p[1])
		}
	} else {
		what = fmt.Sprintf("%d rank pairs", len(pairs))
	}
	e.Title = "NCCL transport: " + e.Transport
	perDir := map[[2]int]int{}
	for c := range chans {
		perDir[[2]int{c[0], c[1]}]++
	}
	n := 0
	for _, v := range perDir {
		n = max(n, v)
	}
	e.Detail = fmt.Sprintf("%s, %d channel%s · %s", what, n, plural(n), TransportMeaning(fam))
}

// find runs re only when s contains one of the cheap substrings (most lines match none).
func find(re *regexp.Regexp, s string, subs ...string) []string {
	for _, sub := range subs {
		if strings.Contains(s, sub) {
			return re.FindStringSubmatch(s)
		}
	}
	return nil
}

// stepDur reads the step time a progress line reports: "step_time 121 ms", "time/step=0.12s",
// "elapsed time per iteration (ms): 121.3" (no unit: milliseconds when it looks like them).
func stepDur(s string) time.Duration {
	m := reStepDur.FindStringSubmatch(s)
	if m == nil {
		return 0
	}
	v, err := strconv.ParseFloat(m[1], 64)
	if err != nil || v <= 0 {
		return 0
	}
	unit := strings.ToLower(m[2])
	if unit == "" {
		if strings.Contains(strings.ToLower(m[0]), "ms") || v >= 20 {
			unit = "ms"
		} else {
			unit = "s"
		}
	}
	if unit == "ms" {
		return time.Duration(v * float64(time.Millisecond))
	}
	return time.Duration(v * float64(time.Second))
}

// isExceptionText: a line that reports an exception (or is part of its traceback) even if
// the message mentions FAULT, e.g. "exiting with error: RuntimeError('FAULT crash ...')".
func isExceptionText(s string) bool {
	t := strings.TrimSpace(s)
	return strings.Contains(t, "exiting with error") || reException.MatchString(t) || strings.HasPrefix(t, "raise ") ||
		(len(s) > 0 && (s[0] == ' ' || s[0] == '\t'))
}
