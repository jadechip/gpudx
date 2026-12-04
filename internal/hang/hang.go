// Package hang fuses the three views of a hung job into one verdict table:
//
//   - collective progress per rank, from Flight Recorder dumps (internal/fr);
//   - where each rank ran (host, GPU UUID, PCI bus id), from torchrun/NCCL logs (internal/logs);
//   - what each GPU is doing right now (idle / spin / compute), from nvidia-smi (internal/smi,
//     internal/insight).
//
// Ranks with the same joint signature form one class, least progressed first. This is the
// "GPU telemetry inside the hang-class key" idea from reports/Cross rank GPU hang diagnosis.md:
// the culprit's GPU activity tells you *where* it is stuck (CPU side vs GPU vs fabric).
package hang

import (
	"context"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"

	"github.com/jadechip/gpudx/internal/fr"
	"github.com/jadechip/gpudx/internal/insight"
	"github.com/jadechip/gpudx/internal/job"
	"github.com/jadechip/gpudx/internal/logs"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
)

// Inputs says where to read evidence from. Any of them may be empty.
type Inputs struct {
	FRPaths  []string // Flight Recorder dump files or directories
	Prefix   string   // FR file-name prefix ("" = infer)
	LogPaths []string // torchrun / NCCL logs
	Live     bool     // read GPU state from this node (nvidia-smi)
	// Job is the job running on this node now (live mode: discovered from /proc). When
	// set, its processes, GPUs, endpoints and log drive the verdict.
	Job      *job.Job
	NoHealth bool // live mode: skip the hardware health check (Sick?)
	// Log is the job's log, already read (live views read a short tail every refresh);
	// nil = read the tail of the job's first log here.
	Log *job.LogFacts
}

// GPUState is one GPU's activity at the time gpudx ran.
type GPUState struct {
	Index    int             `json:"index"`
	UUID     string          `json:"uuid"`
	BusID    string          `json:"bus_id"`
	UtilPct  float64         `json:"util_pct"`
	PowerW   float64         `json:"power_w"`
	LimitW   float64         `json:"power_limit_w"`
	Verdict  insight.Verdict `json:"activity"`
	HostPIDs []int           `json:"host_pids,omitempty"`
}

// RankSig is one rank's joint signature.
type RankSig struct {
	Rank          int       `json:"rank"`
	Role          string    `json:"role"` // culprit | victim | behind | ok | no-dump | gone | unknown
	LastCompleted int64     `json:"last_completed"`
	InFlight      *fr.Op    `json:"in_flight,omitempty"`
	Queued        int       `json:"queued"`
	Host          string    `json:"host,omitempty"`
	GPUUUID       string    `json:"gpu_uuid,omitempty"`
	BusID         string    `json:"bus_id,omitempty"`
	MapSource     string    `json:"gpu_mapping,omitempty"` // logs | assumed
	PIDs          []int     `json:"pids,omitempty"`        // from logs (the job's own pid namespace)
	GPU           *GPUState `json:"gpu,omitempty"`

	// Live process state (live mode only).
	Live     bool    `json:"live,omitempty"`
	PID      int     `json:"pid,omitempty"` // in our PID namespace
	State    string  `json:"state,omitempty"`
	CPU      float64 `json:"cpu_pct,omitempty"`
	Wchan    string  `json:"wchan,omitempty"`
	Missing  bool    `json:"missing,omitempty"`   // expected on this node, no process
	InDriver bool    `json:"in_driver,omitempty"` // in D state inside the NVIDIA driver
	Endpoint string  `json:"endpoint,omitempty"`
	Silent   bool    `json:"endpoint_silent,omitempty"`
	LastStep int     `json:"last_step"` // -1 unknown
	Phase    string  `json:"phase,omitempty"`
}

// Class is a set of ranks with the same joint signature.
type Class struct {
	ID          string   `json:"id"`
	Ranks       []int    `json:"ranks"`
	Rep         RankSig  `json:"signature"`
	Verdict     string   `json:"verdict"`
	Explanation string   `json:"explanation"`
	Level       ui.Level `json:"-"`
	Severity    string   `json:"severity"`
}

// Finding is one headline.
type Finding struct {
	Level    ui.Level          `json:"-"`
	Severity string            `json:"severity"`
	Text     string            `json:"text"`
	Detail   string            `json:"detail,omitempty"`
	Hint     string            `json:"hint,omitempty"`
	Steps    []report.Step     `json:"steps,omitempty"`
	Evidence []report.Evidence `json:"evidence,omitempty"`
}

// Report is the fused verdict.
type Report struct {
	PG       string     `json:"process_group,omitempty"`
	Sources  []string   `json:"sources"`
	Findings []Finding  `json:"findings"`
	Classes  []*Class   `json:"classes"`
	Ranks    []*RankSig `json:"ranks"`
	GPUs     []GPUState `json:"gpus,omitempty"`
	Notes    []string   `json:"notes,omitempty"`
	// JobAlive says whether the job the files describe still runs here; the GPU state is
	// only fused when it does (an idle GPU after the job ended proves nothing).
	JobAlive *bool `json:"job_alive,omitempty"`

	// Live mode.
	Job      *job.Job      `json:"-"`
	Log      *job.LogFacts `json:"log,omitempty"`
	Progress *job.Progress `json:"progress,omitempty"`
	Stuck    string        `json:"stuck,omitempty"` // yes | slow | no | unknown | starting
	// Starting: the job has logged no step in this attempt yet and is starting up (young
	// ranks, or a torchrun restart): CUDA init, rendezvous, data loading. D state inside
	// the NVIDIA driver, idle GPUs and silent endpoints are expected then (see job.Starting).
	Starting bool               `json:"starting,omitempty"`
	Odd      *job.OddOneOut     `json:"odd_one_out,omitempty"`
	Anoms    []job.Anomaly      `json:"anomalies,omitempty"`
	FR       *fr.Report         `json:"-"`
	PGRep    *fr.PGReport       `json:"-"`
	Incident *logs.Incident     `json:"-"`
	Stacks   map[int]*job.Stack `json:"stacks,omitempty"`
	QA       []QAItem           `json:"qa,omitempty"`
}

func (r *Report) add(l ui.Level, text, detail, hint string) {
	r.Findings = append(r.Findings, Finding{Level: l, Severity: l.String(), Text: text, Detail: detail, Hint: hint})
}

// Build gathers the evidence and computes the verdict.
func Build(ctx context.Context, in Inputs) (*Report, error) {
	rep := &Report{}

	// 1. Collective progress (Flight Recorder).
	var frRep *fr.Report
	var pg *fr.PGReport
	if len(in.FRPaths) > 0 {
		d, err := fr.Load(in.FRPaths, in.Prefix)
		if err != nil {
			return nil, fmt.Errorf("flight recorder: %w", err)
		}
		frRep = fr.Analyze(d)
		pg = pickPG(frRep)
		rep.Sources = append(rep.Sources, fmt.Sprintf("Flight Recorder: %d rank dump(s)", len(d.Ranks)))
	}

	// 2. Where each rank ran, and what the logs concluded.
	var inc *logs.Incident
	var placements map[int]logs.RankPlacement
	if len(in.LogPaths) > 0 {
		ls, err := logs.Read(in.LogPaths, nil)
		if err != nil {
			return nil, fmt.Errorf("logs: %w", err)
		}
		inc = logs.Analyze(ls)
		var ids []logs.Identity
		for _, run := range inc.Runs {
			ids = append(ids, run.Identities...)
		}
		placements = map[int]logs.RankPlacement{}
		for _, p := range logs.Placements(ids).Ranks {
			if _, seen := placements[p.Rank]; !seen { // first attempt wins: the one that hung
				placements[p.Rank] = p
			}
		}
		rep.Sources = append(rep.Sources, fmt.Sprintf("logs: %d file(s), %d rank placement(s)", len(ls), len(placements)))
	}

	// 3. GPU activity on this node.
	var gpus []GPUState
	if in.Job != nil {
		for _, g := range in.Job.GPUs {
			gpus = append(gpus, GPUState{Index: g.Index, UUID: g.UUID, BusID: g.BusID, UtilPct: g.UtilPct, PowerW: g.PowerW, LimitW: g.LimitW, Verdict: g.Activity, HostPIDs: g.HostPIDs})
		}
		src := fmt.Sprintf("GPUs: %d on this node (nvidia-smi)", len(gpus))
		if runx.Replaying() {
			src += ", replayed from " + os.Getenv("GPUDX_FIXTURES")
		}
		rep.Sources = append(rep.Sources, src)
		rep.GPUs = gpus
		rep.Job = in.Job
	} else if in.Live {
		node, err := smi.Snapshot(ctx)
		if err == nil {
			for _, g := range node.GPUs {
				r := insight.ReadingOf(g)
				st := GPUState{Index: g.Index, UUID: g.UUID, BusID: g.BusID, UtilPct: r.Util, PowerW: r.PowerW, LimitW: r.PowerLimit, Verdict: insight.Classify(r)}
				for _, p := range g.Processes {
					st.HostPIDs = append(st.HostPIDs, p.PID)
				}
				gpus = append(gpus, st)
			}
			src := fmt.Sprintf("GPUs: %d on this node (nvidia-smi)", len(gpus))
			if runx.Replaying() {
				src += ", replayed from " + os.Getenv("GPUDX_FIXTURES")
			}
			rep.Sources = append(rep.Sources, src)
			rep.GPUs = gpus
		} else {
			rep.Notes = append(rep.Notes, "no live GPU data: "+firstLine(err.Error()))
		}
	}

	if pg == nil && inc == nil && in.Job == nil {
		return nil, fmt.Errorf("nothing to analyse: pass Flight Recorder dumps (--fr) and/or logs (--logs)")
	}
	rep.FR, rep.PGRep, rep.Incident = frRep, pg, inc
	// Files mode: only trust the GPUs if the job those files describe still runs.
	if in.Job == nil && len(gpus) > 0 {
		alive, why := jobAlive(placements, gpus)
		rep.JobAlive = &alive
		if !alive {
			rep.Notes = append(rep.Notes, "job not running anymore: current GPU state not used ("+why+")")
			gpus, rep.GPUs = nil, nil
			if n := len(rep.Sources); n > 0 && strings.HasPrefix(rep.Sources[n-1], "GPUs: ") {
				rep.Sources = rep.Sources[:n-1]
			}
		}
	}
	if pg != nil {
		rep.PG = pg.Label()
	}

	// Joint signature per rank.
	ranks := rankSet(pg, placements, inc)
	if in.Job != nil {
		ranks = unionInts(ranks, jobRanks(in.Job))
	}
	host, _ := os.Hostname()
	for _, r := range ranks {
		s := &RankSig{Rank: r, Role: "unknown", LastCompleted: -1, LastStep: -1}
		if pg != nil {
			fillProgress(s, pg)
		}
		if p, ok := placements[r]; ok {
			s.Host, s.GPUUUID, s.BusID, s.PIDs, s.MapSource = p.Host, p.GPU, p.BusID, p.PIDs, "logs"
		}
		if in.Job != nil {
			fillLive(s, in.Job, gpus)
		}
		if len(gpus) > 0 && s.GPU == nil {
			s.GPU = matchGPU(s, gpus, len(ranks))
		}
		rep.Ranks = append(rep.Ranks, s)
	}
	if in.Job != nil {
		live(ctx, rep, in)
	}
	if len(gpus) > 0 && placements == nil && in.Job == nil {
		rep.Notes = append(rep.Notes, "no logs given, so rank r is assumed to run on local GPU r (pass --logs to map ranks by GPU UUID / PCI bus id)")
	}
	if len(gpus) > 0 && !runx.Replaying() && host != "" && in.Job == nil {
		for _, s := range rep.Ranks {
			if s.Host != "" && s.Host != host && s.GPU != nil {
				rep.Notes = append(rep.Notes, fmt.Sprintf("logs place rank %d on host %q but this is %q: GPU columns are only meaningful for ranks on this node", s.Rank, s.Host, host))
				break
			}
		}
	}

	rep.Classes = classify(rep.Ranks)
	verdicts(rep, pg, inc)
	return rep, nil
}

// pickPG chooses the process group with something wrong in it (else the first).
func pickPG(r *fr.Report) *fr.PGReport {
	for _, p := range r.PGs {
		if p.Culprit != nil || p.Stuck != nil || len(p.Mismatches) > 0 || len(p.NoDump) > 0 {
			return p
		}
	}
	if len(r.PGs) > 0 {
		return r.PGs[0]
	}
	return nil
}

func rankSet(pg *fr.PGReport, pl map[int]logs.RankPlacement, inc *logs.Incident) []int {
	seen := map[int]bool{}
	if pg != nil {
		for _, r := range pg.Members {
			seen[r] = true
		}
		for _, p := range pg.Progress {
			seen[p.Rank] = true
		}
	}
	if len(seen) == 0 {
		for r := range pl {
			seen[r] = true
		}
	}
	out := make([]int, 0, len(seen))
	for r := range seen {
		out = append(out, r)
	}
	sort.Ints(out)
	return out
}

func fillProgress(s *RankSig, pg *fr.PGReport) {
	for _, c := range pg.Classes {
		for _, r := range c.Ranks {
			if r == s.Rank {
				s.Role = c.Role
			}
		}
	}
	for _, p := range pg.Progress {
		if p.Rank != s.Rank {
			continue
		}
		if p.NoDump {
			s.Role = "no-dump"
			return
		}
		s.LastCompleted = p.LastCompleted
		s.InFlight = p.InFlight()
		s.Queued = p.Queued()
	}
}

// matchGPU finds the rank's GPU by UUID, then PCI bus id, then (single node, no logs) by
// assuming rank r uses GPU r.
func matchGPU(s *RankSig, gpus []GPUState, world int) *GPUState {
	for i := range gpus {
		if s.GPUUUID != "" && strings.EqualFold(gpus[i].UUID, s.GPUUUID) {
			return &gpus[i]
		}
	}
	if s.BusID != "" {
		want := normBus(s.BusID)
		for i := range gpus {
			if normBus(gpus[i].BusID) == want {
				return &gpus[i]
			}
		}
	}
	if s.MapSource == "" && world <= len(gpus) && s.Rank < len(gpus) {
		s.MapSource = "assumed"
		return &gpus[s.Rank]
	}
	return nil
}

// normBus turns "00000000:51:00.0" and NCCL's "51000" into the same key: the hex digits
// with leading zeros dropped (NCCL prints the bus id that way).
func normBus(b string) string {
	var sb strings.Builder
	for _, c := range strings.ToLower(b) {
		if (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') {
			sb.WriteRune(c)
		}
	}
	return strings.TrimLeft(sb.String(), "0")
}

func (s *RankSig) key() string {
	k := fmt.Sprintf("%s|%d|%d|%s|%v|%v", s.Role, s.LastCompleted, s.Queued, s.State, s.Missing, s.Silent)
	if s.InFlight != nil {
		k += fmt.Sprintf("|%d%s", s.InFlight.Seq, s.InFlight.State)
	}
	if s.GPU != nil {
		k += "|" + string(s.GPU.Verdict.Activity)
	}
	return k
}

var roleOrder = map[string]int{"culprit": 0, "suspect": 1, "no-dump": 2, "behind": 3, "victim": 4, "stuck": 5, "gone": 6, "unknown": 7, "ok": 8}

func classify(sigs []*RankSig) []*Class {
	byKey := map[string]*Class{}
	var order []string
	for _, s := range sigs {
		k := s.key()
		c, ok := byKey[k]
		if !ok {
			c = &Class{Rep: *s}
			byKey[k] = c
			order = append(order, k)
		}
		c.Ranks = append(c.Ranks, s.Rank)
	}
	out := make([]*Class, 0, len(order))
	for _, k := range order {
		out = append(out, byKey[k])
	}
	sort.SliceStable(out, func(i, j int) bool {
		a, b := out[i].Rep, out[j].Rep
		if roleOrder[a.Role] != roleOrder[b.Role] {
			return roleOrder[a.Role] < roleOrder[b.Role]
		}
		if a.LastCompleted != b.LastCompleted {
			return a.LastCompleted < b.LastCompleted
		}
		return len(out[i].Ranks) < len(out[j].Ranks)
	})
	for i, c := range out {
		c.ID = string(rune('A' + i%26))
		if i >= 26 {
			c.ID = fmt.Sprintf("C%d", i)
		}
	}
	return out
}

// verdicts interprets each class: the same FR role means different things depending on
// what the GPU is doing.
func verdicts(rep *Report, pg *fr.PGReport, inc *logs.Incident) {
	act := func(c *Class) insight.Activity {
		if c.Rep.GPU == nil {
			return ""
		}
		return c.Rep.GPU.Verdict.Activity
	}
	var culprits, victims []*Class
	for _, c := range rep.Classes {
		switch c.Rep.Role {
		case "culprit":
			culprits = append(culprits, c)
			if liveVerdict(c) {
				break
			}
			if pg != nil && pg.Desync != nil {
				c.Verdict, c.Level = "CULPRIT, desync", ui.Bad
				c.Explanation = "called a collective the others did not at the same point: a bug in the training code (rank-dependent control flow)"
				break
			}
			switch act(c) {
			case insight.Idle:
				c.Verdict, c.Level = "CULPRIT, CPU side", ui.Bad
				c.Explanation = "never joined the collective and its GPU is idle: stuck before the GPU (data loading, I/O, Python, a lock)"
			case insight.Compute:
				c.Verdict, c.Level = "CULPRIT, still computing", ui.Bad
				c.Explanation = "never joined the collective and its GPU draws real power: a very slow or hung compute kernel, or a straggler"
			case insight.Spin:
				c.Verdict, c.Level = "CULPRIT, waiting elsewhere", ui.Bad
				c.Explanation = "never joined this collective but its GPU spins: probably blocked in a different collective (another process group?)"
			default:
				c.Verdict, c.Level = "CULPRIT", ui.Bad
				c.Explanation = "never joined the collective the others are waiting in (no GPU data to say where it is stuck)"
			}
		case "suspect":
			c.Verdict, c.Level = "SUSPECT", ui.Bad
			c.Explanation = "one side of a mismatched collective; with no majority gpudx can't tell which side is wrong"
		case "stuck":
			switch act(c) {
			case insight.Spin:
				c.Verdict, c.Level = "stuck, spinning", ui.Bad
				c.Explanation = "waiting inside a collective with nobody missing: suspect the fabric (NCCL transport, link) or a GPU"
				if soloRank(rep) {
					c.Explanation = "busy at low power with no peers (world size 1): a GPU kernel that never finishes"
				}
			default:
				c.Verdict, c.Level = "stuck", ui.Bad
				c.Explanation = "no progress, and nothing sets one rank apart"
			}
		case "no-dump":
			c.Verdict, c.Level = "SUSPECT (no dump)", ui.Bad
			c.Explanation = "wrote no Flight Recorder dump: crashed, frozen, or killed before it could dump"
		case "behind":
			c.Verdict, c.Level = "behind", ui.Warn
			c.Explanation = "joined the stuck collective but enqueued less than the leaders"
		case "victim":
			victims = append(victims, c)
			switch act(c) {
			case insight.Spin:
				c.Verdict, c.Level = "victim, spinning", ui.Warn
				c.Explanation = "waiting inside the collective for the culprit: '100% util' here is waiting, not work"
			case insight.Compute:
				c.Verdict, c.Level = "victim?", ui.Warn
				c.Explanation = "waiting in the collective yet its GPU draws real power: check this GPU too"
			default:
				c.Verdict, c.Level = "victim", ui.Warn
				c.Explanation = "started the collective and is waiting for the culprit"
				if pg == nil {
					c.Explanation = "waiting for the culprit"
				}
			}
		case "ok":
			c.Verdict, c.Level = "ok", ui.Good
			c.Explanation = "in sync"
		case "gone":
			c.Verdict, c.Level = "exited", ui.Info
			c.Explanation = "no process any more (the NCCL watchdog or torchrun ends ranks that wait too long)"
		default:
			c.Verdict, c.Level = "unknown", ui.Unknown
			c.Explanation = "no collective progress for this rank"
		}
		c.Severity = c.Level.String()
	}

	// Headlines.
	if pg != nil && pg.Desync != nil {
		d := pg.Desync
		if d.Ambiguous {
			rep.add(ui.Bad, fmt.Sprintf("Desync at collective #%d between %s: no majority, so either side may be wrong", d.Seq, rankWord(d.Suspects)),
				"ranks issued different collectives at the same point and wait for each other forever", "run `gpudx fr --view grid` to see each variant; look for rank-dependent control flow on both sides")
		} else {
			rep.add(ui.Bad, fmt.Sprintf("Culprit: %s desynced at collective #%d: called %s, the others %s", rankWord(d.Culprits), d.Seq, frOp(d.Odd), frOp(d.Majority)),
				"a different collective at the same point: a bug in the training code (rank-dependent control flow, unequal batch counts, a different config)",
				fmt.Sprintf("look at what %s does differently around this call: `gpudx logs search --rank %d -p errors LOGS`; `gpudx fr --view grid` shows the shift", rankWord(d.Culprits), d.Culprits[0]))
		}
	} else if pg != nil && pg.Culprit != nil && len(culprits) > 0 {
		cu := pg.Culprit
		c := culprits[0]
		head := fmt.Sprintf("%s never joined collective #%d %s", rankWord(cu.Missing), cu.Seq, cu.Name)
		detail := c.Explanation
		hint := ""
		if g := c.Rep.GPU; g != nil {
			head += fmt.Sprintf(", and its GPU %d is %s (%s, %.0f W)", g.Index, g.Verdict.Activity, ui.Pct(g.UtilPct), g.PowerW)
			switch g.Verdict.Activity {
			case insight.Idle:
				hint = pidHint(c.Rep, g, "see where it is stuck") + "; it is not a GPU or fabric problem, so don't drain the node for this"
			case insight.Compute:
				hint = "look for a slow kernel on that rank (py-spy dump --native, or cuda-gdb on that one process); check `gpudx health` for a throttled GPU"
			case insight.Spin:
				hint = "run `gpudx fr` without a process-group filter: the culprit is waiting in another group"
			}
		}
		rep.add(ui.Bad, "Culprit: "+head, detail, hint)
	} else if pg != nil && pg.Stuck != nil {
		allSpin := len(rep.Classes) > 0
		for _, c := range rep.Classes {
			if act(c) != insight.Spin {
				allSpin = false
			}
		}
		text := fmt.Sprintf("Every rank joined #%d %s but it never completed", pg.Stuck.Seq, pg.Stuck.Name)
		detail := "nobody is missing, so suspect the transport (NVLink/IB/network), a GPU fault, or a mismatched collective"
		if allSpin {
			detail = "all GPUs spin inside it: classic fabric or NCCL transport hang"
		}
		rep.add(ui.Bad, text, detail, "check `gpudx health`, `gpudx nvlink`, `gpudx logs transport`, and run `gpudx nccl bench` once the job is gone")
	} else if pg != nil && len(pg.Mismatches) > 0 {
		m := pg.Mismatches[0]
		rep.add(ui.Warn, fmt.Sprintf("Collective #%d differed across ranks but completed everywhere", m.Seq),
			"it did not stop progress, but mismatched sizes can silently corrupt results", "run `gpudx fr --view entries` to see each variant and its ranks")
	}
	if len(victims) > 0 {
		var rs []int
		spin := 0
		for _, v := range victims {
			rs = append(rs, v.Ranks...)
			if act(v) == insight.Spin {
				spin += len(v.Ranks)
			}
		}
		text := fmt.Sprintf("%d victim rank(s) waiting: %s", len(rs), ui.Ranks(rs))
		if spin > 0 {
			text += fmt.Sprintf(" (%d spinning at high util, low power)", spin)
		}
		rep.add(ui.Warn, text, "these are the ranks that time out and get blamed; restarting them alone fixes nothing", "")
	}
	if inc != nil {
		for _, run := range inc.Runs {
			if run.Culprit != nil && pg != nil && pg.Desync != nil && len(pg.Desync.Culprits) > 0 {
				if contains(pg.Desync.Culprits, *run.Culprit) {
					rep.add(ui.Good, fmt.Sprintf("Logs agree: the NCCL desync report also names rank %d", *run.Culprit), "", "")
				} else {
					rep.add(ui.Info, fmt.Sprintf("The NCCL desync report names rank %d, but the Flight Recorder shows %s issued the extra collective", *run.Culprit, rankWord(pg.Desync.Culprits)),
						"NCCL's desync report only sees who did not finish; after a mismatched call that is the victims", "")
				}
			}
			if run.Culprit != nil && pg != nil && pg.Culprit != nil {
				agree := false
				for _, m := range pg.Culprit.Missing {
					if m == *run.Culprit {
						agree = true
					}
				}
				if agree {
					rep.add(ui.Good, fmt.Sprintf("Logs agree: the NCCL desync report also names rank %d", *run.Culprit), "", "")
				} else {
					rep.add(ui.Warn, fmt.Sprintf("Logs name rank %d, the Flight Recorder names %s", *run.Culprit, rankWord(pg.Culprit.Missing)), "different restart attempts?", "")
				}
			}
			if run.Blamed != nil && pg != nil && pg.Desync != nil && len(pg.Desync.Culprits) > 0 && !contains(pg.Desync.Culprits, run.Blamed.Rank) {
				rep.add(ui.Info, fmt.Sprintf("torchrun's Root Cause names rank %d (%s): that is a victim", run.Blamed.Rank, run.Blamed.Signal),
					"the watchdog fires on ranks that were waiting; the culprit never errors", "")
			}
			if run.Blamed != nil && pg != nil && pg.Culprit != nil && !contains(pg.Culprit.Missing, run.Blamed.Rank) {
				rep.add(ui.Info, fmt.Sprintf("torchrun's Root Cause names rank %d (%s): that is a victim", run.Blamed.Rank, run.Blamed.Signal),
					"the watchdog fires on ranks that were waiting; the culprit never errors", "")
			}
		}
	}
	liveHeadlines(rep, culprits)
	if len(rep.Findings) == 0 {
		rep.add(ui.Good, "No hang signature: every rank is in sync", "", "")
	}
}

func frOp(o fr.Op) string {
	s := fmt.Sprintf("%s of %s elems", o.Name, commas(o.Numel))
	if b := o.Bytes(); b > 0 {
		s += " (" + ui.Bytes(b) + ")"
	}
	return s
}

func commas(n int64) string {
	s := fmt.Sprint(n)
	var b strings.Builder
	for i, c := range s {
		if i > 0 && (len(s)-i)%3 == 0 {
			b.WriteByte(',')
		}
		b.WriteRune(c)
	}
	return b.String()
}

func unionInts(a, b []int) []int {
	seen := map[int]bool{}
	var out []int
	for _, x := range append(append([]int(nil), a...), b...) {
		if !seen[x] {
			seen[x] = true
			out = append(out, x)
		}
	}
	sort.Ints(out)
	return out
}

// jobAlive decides whether the job described by logs still runs here: one of its logged
// PIDs exists with a Python/launcher command line, or its GPUs (by UUID from the logs;
// any GPU without logs) hold processes.
func jobAlive(pl map[int]logs.RankPlacement, gpus []GPUState) (bool, string) {
	uuids := map[string]bool{}
	pids := 0
	for _, p := range pl {
		if p.GPU != "" {
			uuids[strings.ToLower(p.GPU)] = true
		}
		for _, pid := range p.PIDs {
			pids++
			if b, err := runx.ProcRead(fmt.Sprintf("/proc/%d/cmdline", pid)); err == nil {
				c := strings.ToLower(string(b))
				if strings.Contains(c, "python") || strings.Contains(c, "torchrun") || strings.Contains(c, "torch") {
					return true, fmt.Sprintf("PID %d from the logs is running", pid)
				}
			}
		}
	}
	for _, g := range gpus {
		if len(g.HostPIDs) > 0 && (len(uuids) == 0 || uuids[strings.ToLower(g.UUID)]) {
			return true, fmt.Sprintf("GPU %d holds %d process(es)", g.Index, len(g.HostPIDs))
		}
	}
	why := "no GPU process"
	if len(uuids) > 0 {
		why = "no process on the job's GPUs"
	}
	if pids > 0 {
		why += " and none of its logged PIDs exists"
	}
	return false, why
}

func pidHint(s RankSig, g *GPUState, what string) string {
	switch {
	case len(s.PIDs) > 0:
		return fmt.Sprintf("`py-spy dump --pid %d` (or kill -USR1 if faulthandler is armed) to %s", s.PIDs[len(s.PIDs)-1], what)
	case len(g.HostPIDs) > 0:
		return fmt.Sprintf("`py-spy dump --pid %d` on the host to %s", g.HostPIDs[0], what)
	}
	return "`py-spy dump --pid <pid>` on that rank to " + what
}

func rankWord(rs []int) string {
	if len(rs) == 1 {
		return fmt.Sprintf("rank %d", rs[0])
	}
	return "ranks " + ui.Ranks(rs)
}

func contains(xs []int, x int) bool {
	for _, v := range xs {
		if v == x {
			return true
		}
	}
	return false
}

func firstLine(s string) string {
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		return s[:i]
	}
	return s
}

func fmtW(v float64) string {
	if math.IsNaN(v) {
		return "?"
	}
	return fmt.Sprintf("%.0f W", v)
}
