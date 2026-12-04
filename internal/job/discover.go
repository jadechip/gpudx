package job

import (
	"context"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/jadechip/gpudx/internal/insight"
	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
)

// ErrNoJob means no job runs on this node: no process has a rank in its environment and
// no GPU process is visible from here.
var ErrNoJob = errors.New("no running job found on this node (no process has RANK/LOCAL_RANK in its environment)")

// Options tune Discover.
type Options struct {
	CPUSample time.Duration // how long to sample CPU use (default 500 ms; 0 = default, <0 = skip)
	NoProbe   bool          // don't GET the ranks' HTTP endpoints
	NoGPU     bool          // don't run nvidia-smi
	// Node replaces `nvidia-smi -q -x` (live views pass a cheaper sampler).
	Node func(ctx context.Context) (*smi.Node, error)
	// Pick chooses among several jobs on this node: 0 = the first (the oldest),
	// 1..n = the n-th as List orders them (oldest first), anything else = the PID of a job's launcher,
	// one of its ranks or one of their workers.
	Pick int
	// Key, when set, picks the job with this Job.Key (before Pick).
	Key string
	// GPUWait bounds how long List waits for nvidia-smi (0 = LiveGPUWait, 3 s, with Node
	// set, else DefaultGPUWait, 15 s). Past it List returns the /proc results without GPU data and sets
	// Scan.GPUTimeout; the call goes on in the background and no other starts until it
	// ends (a wedged driver leaves nvidia-smi unkillable in D state).
	GPUWait time.Duration
}

const clkTck = 100 // USER_HZ: clock ticks per second in /proc (100 on every mainstream Linux)

// Scan is every job List found on this node.
type Scan struct {
	Host      string      `json:"host,omitempty"`
	At        time.Time   `json:"observed_at"`
	Container string      `json:"container,omitempty"`
	Jobs      []*Job      `json:"jobs"`
	Others    []OtherProc `json:"other_gpu_processes,omitempty"`
	// Leftovers are data-loader workers of a job that no longer runs (see Notes).
	Leftovers []Orphan `json:"leftover_workers,omitempty"`
	// GPUTimeout is set when nvidia-smi did not answer within Options.GPUWait: how long
	// the call has been running (it goes on in the background). No GPU data then.
	GPUTimeout time.Duration `json:"gpu_timeout_ns,omitempty"`
	GPUs       []GPU         `json:"gpus,omitempty"`
	Driver     string        `json:"driver_version,omitempty"`
	Notes      []string      `json:"notes,omitempty"`
}

// OtherProc is a GPU process that belongs to no job found here: another user's (its
// files can't be read), or one in another PID namespace (inside a container nvidia-smi
// shows host PIDs, which don't exist in our /proc).
type OtherProc struct {
	PID     int     `json:"pid"` // as nvidia-smi shows it
	GPU     int     `json:"gpu"`
	Name    string  `json:"name,omitempty"`
	MemMiB  float64 `json:"mem_mib,omitempty"`
	Visible bool    `json:"visible"`       // the PID exists in our /proc
	UID     int     `json:"uid,omitempty"` // owner, when visible (-1 unknown)
}

// Discover finds the job running on this node. When no job runs it returns a partial
// Job (host, notes) and ErrNoJob. With several jobs it returns the first (see List).
func Discover(ctx context.Context) (*Job, error) { return DiscoverWith(ctx, Options{}) }

// DiscoverWith is Discover with options.
func DiscoverWith(ctx context.Context, o Options) (*Job, error) {
	s, err := List(ctx, o)
	if err != nil {
		return s.empty(), err
	}
	j := s.ByKey(o.Key)
	if j == nil && o.Key != "" && o.Pick == 0 {
		return s.empty(), fmt.Errorf("the job %s is no longer running: %w", o.Key, ErrNoJob)
	}
	if j == nil {
		if j, err = s.Pick(o.Pick); err != nil {
			return s.empty(), err
		}
	}
	if len(s.Jobs) > 1 {
		j.Notes = append([]string{WhichJob(j)}, j.Notes...)
	}
	return j, nil
}

// WhichJob says which of several jobs on this node j is: "2 jobs run on this node; this
// is job 1, the one on GPUs 0-1 (launcher PID 6231); gpudx job lists them".
func WhichJob(j *Job) string {
	return fmt.Sprintf("%d jobs run on this node; this is job %d, %s; gpudx job lists them (--job N picks another)", j.JobsOnNode, j.Index, Where(j))
}

// empty is the partial Job returned with an error.
func (s *Scan) empty() *Job {
	return &Job{Host: s.Host, At: s.At, Container: s.Container, GPUs: s.GPUs, Driver: s.Driver, Notes: s.Notes,
		RestartCount: -1, MaxRestarts: -1, World: -1, LocalWorld: -1, Launcher: "unknown"}
}

// Pick returns one job: 0 = the first, 1..n = the n-th, else the job a PID belongs to
// (or belonged to in an earlier scan of this process: a job keeps its Key when the
// process whose PID was its ID exits).
func (s *Scan) Pick(n int) (*Job, error) {
	switch {
	case len(s.Jobs) == 0:
		return nil, ErrNoJob
	case n == 0:
		return s.Jobs[0], nil
	case n >= 1 && n <= len(s.Jobs):
		return s.Jobs[n-1], nil
	}
	if j := s.ByPID(n); j != nil {
		return j, nil
	}
	if j := s.ByKey(keyOfPID(n)); j != nil {
		return j, nil
	}
	return nil, fmt.Errorf("no job %d on this node: %d job(s) run here, numbered 1-%d, or give the PID of a launcher or rank (gpudx job lists them)", n, len(s.Jobs), len(s.Jobs))
}

// ByKey returns the job with this Key (nil if none, or key is "").
func (s *Scan) ByKey(key string) *Job {
	if key == "" {
		return nil
	}
	for _, j := range s.Jobs {
		if j.Key == key {
			return j
		}
	}
	return nil
}

// pidKeys remembers which job (by Key) the PIDs of earlier scans belonged to, so that
// `gpudx job N` with N an exited rank's PID still finds its job in a live view.
var pidKeys = struct {
	sync.Mutex
	m map[int]string
}{m: map[int]string{}}

func keyOfPID(pid int) string {
	pidKeys.Lock()
	defer pidKeys.Unlock()
	return pidKeys.m[pid]
}

func rememberKeys(jobs []*Job) {
	pidKeys.Lock()
	defer pidKeys.Unlock()
	if len(pidKeys.m) > 1<<14 { // a long session: forget the oldest PIDs
		pidKeys.m = map[int]string{}
	}
	for _, j := range jobs {
		pidKeys.m[j.ID] = j.Key
		if j.Agent != nil {
			pidKeys.m[j.Agent.PID] = j.Key
		}
		for _, r := range j.Ranks {
			pidKeys.m[r.PID] = j.Key
		}
	}
}

// ByPID returns the job whose ID, launcher, rank or worker has this PID (nil if none).
func (s *Scan) ByPID(pid int) *Job {
	for _, j := range s.Jobs {
		if j.ID == pid || (j.Agent != nil && j.Agent.PID == pid) {
			return j
		}
		for _, r := range j.Ranks {
			if r.PID == pid || r.HostPID == pid {
				return j
			}
			for _, w := range r.Workers {
				if w == pid {
					return j
				}
			}
		}
		for _, o := range j.Orphans {
			if o.PID == pid {
				return j
			}
		}
	}
	return nil
}

// Where says which GPUs and ranks a job has: "the one on GPUs 0-3 (ranks 0-3)".
func Where(j *Job) string {
	var gpus, ranks []int
	for _, r := range j.Ranks {
		ranks = append(ranks, r.Rank)
		if r.GPU != nil {
			gpus = append(gpus, r.GPU.Index)
		}
	}
	s := "the one"
	if len(gpus) > 0 {
		s += " on " + insight.GPUList(uniq(gpus))
	}
	if j.Agent != nil {
		s += fmt.Sprintf(" (launcher PID %d)", j.Agent.PID)
	} else if len(j.Ranks) > 0 {
		s += fmt.Sprintf(" (PID %d)", j.Ranks[0].PID)
	}
	return s
}

func uniq(xs []int) []int {
	sort.Ints(xs)
	out := xs[:0:0]
	for i, x := range xs {
		if i == 0 || x != xs[i-1] {
			out = append(out, x)
		}
	}
	return out
}

type discoverer struct {
	r       *procReader
	at      time.Time
	stats   map[int]procStat
	keep    map[int]bool
	extra   map[string]bool
	fd0     map[string]int // pipe → reader pid (lazy)
	pids    []int
	listen  map[string]tcpListen
	boot    *time.Time
	gpuSrc  string // where GPU data came from, for Sources
	lowPort int    // start of the ephemeral port range
	// extraMiB: memory a rank holds on the GPUs it has a stray context on, and on its own
	// GPU (NaN unknown), by PID.
	extraMiB map[int][2]float64
}

type cand struct {
	pid int
	env map[string]string
}

// List finds every job on this node: rank processes (RANK, OMPI_COMM_WORLD_RANK,
// PMI_RANK or SLURM_PROCID in their environment) grouped by the launcher that started
// them, then GPU processes without a rank (grouped by process tree). Jobs are ordered
// by start time, oldest first (Job.Launched), so their numbers stay put while they run.
// It returns ErrNoJob (and a Scan with notes) when there are none.
func List(ctx context.Context, o Options) (*Scan, error) {
	if o.CPUSample == 0 {
		o.CPUSample = 500 * time.Millisecond
	}
	capture := &runx.Capture{} // nvidia-smi's output is recorded with this refresh's /proc reads
	ctx = runx.WithCapture(ctx, capture)
	d := &discoverer{r: newProcReader(), stats: map[int]procStat{}, keep: map[int]bool{}, extra: map[string]bool{}, extraMiB: map[int][2]float64{}}
	s := &Scan{At: runx.ProcNow()}
	d.at = s.At
	if b, err := d.r.read("/proc/sys/kernel/hostname"); err == nil {
		s.Host = strings.TrimSpace(string(b))
		d.extra["/proc/sys/kernel/hostname"] = true
	}
	if runx.ProcExists("/.dockerenv") {
		s.Container = "docker"
		runx.ProcRecord("/.dockerenv", nil)
	}
	names, err := d.r.readdir("/proc")
	if err != nil {
		s.Notes = append(s.Notes, "can't list /proc ("+err.Error()+"): not Linux, or no fixtures recorded")
		return s, ErrNoJob
	}
	for _, n := range names {
		if pid, err := strconv.Atoi(n); err == nil {
			d.pids = append(d.pids, pid)
		}
	}
	sort.Ints(d.pids)

	// 1. Rank processes: an allowlisted environment with a rank in it.
	cands := map[int]*cand{}
	for _, pid := range d.pids {
		env, err := d.r.environ(pid)
		if err != nil {
			continue
		}
		if _, ok := rankOf(env); ok {
			cands[pid] = &cand{pid: pid, env: env}
		}
	}
	for pid := range cands {
		d.stat(pid)
	}
	// Fold children with the same rank (data-loader workers) into their parent.
	key := func(env map[string]string) string { return env["RANK"] + "/" + env["LOCAL_RANK"] }
	workers := map[int][]int{}
	var mains, orphans []*cand
	for _, c := range cands {
		root := c
		for {
			p, ok := cands[d.stats[root.pid].PPID]
			if !ok || key(p.env) != key(c.env) {
				break
			}
			root = p
		}
		switch {
		case root != c:
			workers[root.pid] = append(workers[root.pid], c.pid)
		case d.stats[c.pid].Comm == dataWorkerComm:
			// A data-loader worker that is no child of its rank: the rank exited and the
			// worker was reparented (to PID 1 or a subreaper). Not a rank.
			orphans = append(orphans, c)
		default:
			mains = append(mains, c)
		}
	}

	// 2. One job per launcher.
	groups, more := d.leftWorkers(d.groupRanks(mains))
	orphans = append(orphans, more...)
	for _, g := range groups {
		s.Jobs = append(s.Jobs, d.rankJob(g, workers))
	}
	d.adoptOrphans(s, orphans)
	skip := map[int]bool{} // rank processes, their workers and launchers: not rank-less GPU processes
	for pid := range cands {
		skip[pid] = true
	}
	for _, j := range s.Jobs {
		if j.Agent != nil {
			skip[j.Agent.PID] = true
		}
	}

	// 3. GPUs: map ranks to GPUs, then find GPU processes outside every rank job.
	if !o.NoGPU {
		d.gpuSrc = "nvidia-smi -q -x"
		if o.Node != nil {
			d.gpuSrc = "nvidia-smi"
		}
		node, err := nodeWithin(ctx, o)
		var late errGPUTimeout
		switch {
		case errors.As(err, &late):
			s.GPUTimeout = late.running
			s.Notes = append(s.Notes, late.Error())
			for _, j := range s.Jobs {
				j.Notes = append(j.Notes, late.Error())
			}
		case err != nil:
			s.Notes = append(s.Notes, "no GPU data: "+firstLine(err.Error()))
		default:
			s.GPUs, s.Driver = gpusOf(node), node.DriverVersion
			m := newGPUMap(node)
			var users []*gpuUser
			for _, j := range s.Jobs {
				users = append(users, d.mapGPUs(j, m)...)
			}
			d.matchRanks(m, users)
			for _, j := range s.Jobs {
				d.strayNote(j)
			}
			d.gpuProcesses(s, m, skip)
			d.others(s, m)
		}
	}

	// 4. Endpoints (probed in the background), CPU use over a short window (every rank of
	// every job at once), then logs, pidfiles and Flight Recorder.
	d.listen = d.listening()
	var probes sync.WaitGroup
	for _, j := range s.Jobs {
		j.Host, j.At, j.Container, j.Driver = s.Host, s.At, s.Container, s.Driver
		if j.GPUs == nil && s.GPUs != nil {
			j.GPUs = append([]GPU(nil), s.GPUs...)
		}
		d.endpoints(ctx, j, o, &probes)
	}
	d.sampleCPU(ctx, s.Jobs, o.CPUSample)
	probes.Wait()
	listen := map[string]bool{}
	for _, j := range s.Jobs {
		d.logs(j)
		d.flightRecorder(j)
		for _, r := range j.Ranks {
			for _, e := range r.Endpoints {
				for ino, l := range d.listen {
					if l.Port == e.Port && l.Addr == e.Addr {
						listen[ino] = true
					}
				}
			}
		}
	}
	d.pidfiles(s.Jobs)
	// Oldest first: a new job is appended, and `gpudx job N` keeps meaning the same job
	// while it runs (numbering by GPU moved job 2 to 3 when a process appeared on GPU 0).
	sort.SliceStable(s.Jobs, func(a, b int) bool {
		ta, tb := s.Jobs[a].Launched(), s.Jobs[b].Launched()
		if !ta.Equal(tb) {
			return !ta.IsZero() && (tb.IsZero() || ta.Before(tb))
		}
		return s.Jobs[a].ID < s.Jobs[b].ID
	})
	for i, j := range s.Jobs {
		j.Index, j.JobsOnNode = i+1, len(s.Jobs)
	}
	rememberKeys(s.Jobs)
	d.r.flush(d.keep, listen, d.extra)
	capture.Commit()
	runx.ProcRecordClock(s.At) // a live view records every refresh over the last: this one's moment
	if len(s.Jobs) == 0 {
		return s, ErrNoJob
	}
	return s, nil
}

func nodeOf(ctx context.Context, o Options) (*smi.Node, error) {
	if o.Node != nil {
		return o.Node(ctx)
	}
	return smi.Snapshot(ctx)
}

// stat reads (and caches) a process's /proc/<pid>/stat.
func (d *discoverer) stat(pid int) (procStat, bool) {
	if st, ok := d.stats[pid]; ok {
		return st, true
	}
	b, err := d.r.read(pidPath(pid, "stat"))
	if err != nil {
		return procStat{}, false
	}
	st, ok := parseStat(b)
	if ok {
		d.stats[pid] = st
	}
	return st, ok
}

// dataWorkerComm is the name PyTorch gives its data-loader worker processes.
const dataWorkerComm = "pt_data_worker"

// rankGroup is the rank processes of one job.
type rankGroup struct {
	cands    []*cand
	launched bool // grouped by their parent (a launcher), not by their identity alone
}

// identity is what ties a job's processes together without a common parent.
func identity(env map[string]string) string {
	return env["TORCHELASTIC_RUN_ID"] + "|" + env["SLURM_JOB_ID"] + "|" + env["MASTER_ADDR"] + ":" + env["MASTER_PORT"]
}

// groupRanks splits rank processes into jobs: by parent process (torchrun's agent,
// mpirun's orted, slurmstepd), else (orphans, or a launcher that is PID 1 of a
// container) by the job's identity in the environment.
func (d *discoverer) groupRanks(mains []*cand) []rankGroup {
	groups := map[string]*rankGroup{}
	var order []string
	for _, c := range mains {
		k, launched := "", false
		if pp := d.stats[c.pid].PPID; pp > 1 {
			k, launched = "ppid "+strconv.Itoa(pp), true
		} else {
			k = "env " + identity(c.env)
		}
		if _, ok := groups[k]; !ok {
			order = append(order, k)
			groups[k] = &rankGroup{launched: launched}
		}
		groups[k].cands = append(groups[k].cands, c)
	}
	out := make([]rankGroup, 0, len(order))
	for _, k := range order {
		out = append(out, *groups[k])
	}
	return out
}

// leftWorkers takes out of the groups the data-loader workers that outlived their rank:
// orphans (reparented to PID 1) with the identity of a job that has a launcher, and in a
// group of orphans, the later-started processes with a rank already taken (workers
// inherit RANK). It returns the jobs' rank processes and those workers.
func (d *discoverer) leftWorkers(groups []rankGroup) ([][]*cand, []*cand) {
	launched := map[string]bool{}
	for _, g := range groups {
		if g.launched {
			for _, c := range g.cands {
				if id := identity(c.env); id != "||:" {
					launched[id] = true
				}
			}
		}
	}
	var out [][]*cand
	var left []*cand
	for _, g := range groups {
		if g.launched {
			out = append(out, g.cands)
			continue
		}
		if launched[identity(g.cands[0].env)] {
			left = append(left, g.cands...)
			continue
		}
		cs := append([]*cand(nil), g.cands...)
		sort.Slice(cs, func(a, b int) bool {
			sa, sb := d.stats[cs[a].pid].StartTick, d.stats[cs[b].pid].StartTick
			if sa != sb {
				return sa < sb
			}
			return cs[a].pid < cs[b].pid
		})
		taken := map[string]bool{}
		var keep []*cand
		for _, c := range cs {
			k := c.env["RANK"] + "/" + c.env["LOCAL_RANK"]
			if taken[k] {
				left = append(left, c)
				continue
			}
			taken[k] = true
			keep = append(keep, c)
		}
		out = append(out, keep)
	}
	return out, left
}

// Orphan is a data-loader worker whose rank has exited: it was reparented (to PID 1 or a
// subreaper) and holds its memory, and the GPU memory of the context it inherited, until
// it is killed.
type Orphan struct {
	PID     int    `json:"pid"`
	PPID    int    `json:"ppid"`
	Rank    int    `json:"rank"`
	Attempt int    `json:"attempt"` // TORCHELASTIC_RESTART_COUNT it was started in (-1 unknown)
	RunID   string `json:"run_id,omitempty"`
}

// adoptOrphans files workers that outlived their rank under their job (the same
// identity), marking that rank as gone; workers of a job that no longer runs are
// leftovers of the node.
func (d *discoverer) adoptOrphans(s *Scan, orphans []*cand) {
	sort.Slice(orphans, func(a, b int) bool { return orphans[a].pid < orphans[b].pid })
	for _, c := range orphans {
		d.keep[c.pid] = true
		rk, _ := rankOf(c.env)
		o := Orphan{PID: c.pid, PPID: d.stats[c.pid].PPID, Rank: rk, Attempt: envInt(c.env, "TORCHELASTIC_RESTART_COUNT"), RunID: c.env["TORCHELASTIC_RUN_ID"]}
		var home *Job
		for _, j := range s.Jobs {
			if id := identity(j.Ranks[0].Env); id != "||:" && id == identity(c.env) {
				home = j
				break
			}
		}
		if home == nil {
			s.Leftovers = append(s.Leftovers, o)
			continue
		}
		home.Orphans = append(home.Orphans, o)
		if home.Rank(rk) == nil && !isMissing(home, rk) {
			home.Missing = append(home.Missing, Missing{LocalRank: envInt(c.env, "LOCAL_RANK", "OMPI_COMM_WORLD_LOCAL_RANK", "SLURM_LOCALID"), Rank: rk})
			sort.Slice(home.Missing, func(a, b int) bool { return home.Missing[a].LocalRank < home.Missing[b].LocalRank })
		}
	}
	for _, j := range s.Jobs {
		byRank := map[int][]int{}
		var ranks []int
		for _, o := range j.Orphans {
			if byRank[o.Rank] == nil {
				ranks = append(ranks, o.Rank)
			}
			byRank[o.Rank] = append(byRank[o.Rank], o.PID)
		}
		for _, rk := range ranks {
			pids := byRank[rk]
			whose := fmt.Sprintf("rank %d", rk)
			if r := j.Rank(rk); r != nil {
				whose = fmt.Sprintf("an earlier rank %d (a restart replaced it)", rk)
			}
			j.Notes = append(j.Notes, fmt.Sprintf("%s of %s outlived it (%s): %s until killed", workerWord(len(pids)), whose, pidWord(pids), holdWord(len(pids))))
		}
	}
	if len(s.Leftovers) > 0 {
		var pids, ranks []int
		for _, o := range s.Leftovers {
			pids, ranks = append(pids, o.PID), append(ranks, o.Rank)
		}
		rs := uniq(ranks)
		rw, verb := "rank "+ui.Ranks(rs), "are"
		if len(rs) > 1 {
			rw = "ranks " + ui.Ranks(rs)
		}
		if len(pids) == 1 {
			verb = "is"
		}
		s.Notes = append(s.Notes, fmt.Sprintf("%s of a job that no longer runs %s left (%s, %s): %s until killed", workerWord(len(pids)), verb, rw, pidWord(pids), holdWord(len(pids))))
	}
}

func workerWord(n int) string {
	if n == 1 {
		return "1 data-loader worker"
	}
	return fmt.Sprintf("%d data-loader workers", n)
}

func pidWord(pids []int) string {
	if len(pids) == 1 {
		return fmt.Sprintf("PID %d", pids[0])
	}
	return "PIDs " + ui.Ranks(pids)
}

func holdWord(n int) string {
	if n == 1 {
		return "it holds memory"
	}
	return "they hold memory"
}

func isMissing(j *Job, rk int) bool {
	for _, m := range j.Missing {
		if m.Rank == rk {
			return true
		}
	}
	return false
}

// rankJob builds a job from its rank processes.
func (d *discoverer) rankJob(g []*cand, workers map[int][]int) *Job {
	j := &Job{At: d.at, RestartCount: -1, MaxRestarts: -1, World: -1, LocalWorld: -1, Launcher: "unknown"}
	boot := d.bootTime()
	for _, c := range g {
		rk, _ := rankOf(c.env)
		r := &Rank{Rank: rk, LocalRank: envInt(c.env, "LOCAL_RANK", "OMPI_COMM_WORLD_LOCAL_RANK", "SLURM_LOCALID"),
			World: envInt(c.env, "WORLD_SIZE", "OMPI_COMM_WORLD_SIZE", "SLURM_NTASKS", "PMI_SIZE"), Env: c.env, CPU: math.NaN(), WorkerCPU: math.NaN()}
		r.PID = c.pid
		w := workers[c.pid]
		sort.Ints(w)
		r.Workers = w
		d.keep[c.pid] = true
		for _, x := range w {
			d.keep[x] = true
		}
		d.fillProc(&r.Proc, boot)
		r.StateMeaning = StateMeaning(r.State)
		d.fillDetails(r)
		j.Ranks = append(j.Ranks, r)
	}
	sort.Slice(j.Ranks, func(a, b int) bool {
		if j.Ranks[a].Rank != j.Ranks[b].Rank {
			return j.Ranks[a].Rank < j.Ranks[b].Rank
		}
		return j.Ranks[a].PID < j.Ranks[b].PID
	})
	j.Sources = append(j.Sources, fmt.Sprintf("/proc: %d rank process(es) by RANK/LOCAL_RANK in their environment", len(j.Ranks)))

	// The launcher: the ranks' common parent.
	d.findAgent(j)
	first := j.Ranks[0].Env
	j.RunID = first["TORCHELASTIC_RUN_ID"]
	if n, err := strconv.Atoi(first["TORCHELASTIC_RESTART_COUNT"]); err == nil {
		j.RestartCount = n
	}
	if n, err := strconv.Atoi(first["TORCHELASTIC_MAX_RESTARTS"]); err == nil {
		j.MaxRestarts = n
	}
	j.World = envInt(first, "WORLD_SIZE", "OMPI_COMM_WORLD_SIZE", "SLURM_NTASKS", "PMI_SIZE")
	j.LocalWorld = envInt(first, "LOCAL_WORLD_SIZE")
	switch {
	case first["TORCHELASTIC_RUN_ID"] != "" || (j.Agent != nil && strings.Contains(j.Agent.Cmd, "torchrun")):
		j.Launcher = "torchrun"
	case first["OMPI_COMM_WORLD_RANK"] != "" || first["PMI_RANK"] != "":
		j.Launcher = "mpi"
	case first["SLURM_PROCID"] != "":
		j.Launcher = "slurm"
	}
	j.Missing = missingRanks(j)
	j.ID = j.Ranks[0].PID
	if j.Agent != nil {
		j.ID = j.Agent.PID
	}
	j.Key = rankJobKey(j)
	return j
}

// rankJobKey is a rank job's stable identity (Job.Key): its launcher; without one (a
// torchrun that is PID 1 of a container), what its ranks share in their environment, so
// that rank 0 exiting or a torchrun restart does not make it another job.
func rankJobKey(j *Job) string {
	if j.Agent != nil {
		return fmt.Sprintf("launcher %d", j.Agent.PID)
	}
	env := j.Ranks[0].Env
	switch {
	case env["TORCHELASTIC_RUN_ID"] != "" && env["TORCHELASTIC_RUN_ID"] != "none":
		return "run " + env["TORCHELASTIC_RUN_ID"]
	case env["MASTER_PORT"] != "":
		return "rendezvous " + env["MASTER_ADDR"] + ":" + env["MASTER_PORT"]
	case env["SLURM_JOB_ID"] != "":
		return "slurm " + env["SLURM_JOB_ID"]
	}
	low := j.Ranks[0].PID
	for _, r := range j.Ranks {
		low = min(low, r.PID)
	}
	return fmt.Sprintf("pid %d", low)
}

func parseUID(status []byte) int {
	for _, l := range strings.Split(string(status), "\n") {
		if v, ok := strings.CutPrefix(l, "Uid:"); ok {
			if f := strings.Fields(v); len(f) > 0 {
				if n, err := strconv.Atoi(f[0]); err == nil {
					return n
				}
			}
		}
	}
	return -1
}

// sampleCPU measures every rank's and its workers' CPU use over a short window. With
// dur < 0 it only records the current tick counts (live views compute deltas).
func (d *discoverer) sampleCPU(ctx context.Context, jobs []*Job, dur time.Duration) {
	// A rank's stat is read three times (discovery, then before and after the window), a
	// worker's twice; replay gives the reads back in order. Recordings made before reads
	// were numbered kept the window's start under stat and its end under stat@2.
	legacy := runx.ProcLegacyReads()
	read := func(pid int, end bool) (procStat, bool) {
		p := pidPath(pid, "stat")
		var b []byte
		var err error
		switch {
		case legacy && end:
			b, err = runx.ProcRead(p + "@2")
		case legacy:
			b, err = runx.ProcRead(p)
		default:
			b, err = d.r.read(p)
		}
		if err != nil {
			return procStat{}, false
		}
		return parseStat(b)
	}
	var ranks []*Rank
	for _, j := range jobs {
		ranks = append(ranks, j.Ranks...)
	}
	for _, r := range ranks {
		r.Ticks = d.stats[r.PID].Ticks
		r.WorkerTicks = 0
		for _, w := range r.Workers {
			if st, ok := d.stat(w); ok {
				r.WorkerTicks += st.Ticks
			}
		}
	}
	if dur <= 0 || len(ranks) == 0 {
		return
	}
	for _, r := range ranks { // a fresh baseline: nvidia-smi may have taken a while since step 1
		if st, ok := read(r.PID, false); ok {
			r.Ticks = st.Ticks
		}
	}
	start := time.Now()
	runx.ProcSleep(ctx, dur)
	el := time.Since(start).Seconds()
	if runx.Replaying() || el <= 0 {
		el = dur.Seconds()
	}
	for _, r := range ranks {
		if st, ok := read(r.PID, true); ok {
			r.StateEnd = st.State
			if st.Ticks >= r.Ticks {
				r.CPU = float64(st.Ticks-r.Ticks) / clkTck / el * 100
				r.Ticks = st.Ticks
			}
		}
		if len(r.Workers) == 0 {
			r.WorkerCPU = 0
			continue
		}
		sum, all := uint64(0), true
		for _, w := range r.Workers {
			st, ok := read(w, true)
			if !ok {
				all = false
				break
			}
			sum += st.Ticks
		}
		if all && sum >= r.WorkerTicks {
			r.WorkerCPU = float64(sum-r.WorkerTicks) / clkTck / el * 100
			r.WorkerTicks = sum
		}
	}
}

func rankOf(env map[string]string) (int, bool) {
	for _, k := range []string{"RANK", "OMPI_COMM_WORLD_RANK", "PMI_RANK", "SLURM_PROCID"} {
		if v, ok := env[k]; ok {
			if n, err := strconv.Atoi(v); err == nil {
				return n, true
			}
		}
	}
	if v, ok := env["LOCAL_RANK"]; ok { // torchrun always sets RANK; LOCAL_RANK alone is rare
		if n, err := strconv.Atoi(v); err == nil {
			return n, true
		}
	}
	return -1, false
}

func envInt(env map[string]string, keys ...string) int {
	for _, k := range keys {
		if n, err := strconv.Atoi(env[k]); err == nil {
			return n
		}
	}
	return -1
}

func (d *discoverer) bootTime() time.Time {
	if d.boot != nil {
		return *d.boot
	}
	t := time.Time{}
	d.boot = &t
	b, err := d.r.read("/proc/uptime")
	if err != nil {
		return t
	}
	f := strings.Fields(string(b))
	if len(f) == 0 {
		return t
	}
	up, err := strconv.ParseFloat(f[0], 64)
	if err != nil {
		return t
	}
	t = d.at.Add(-time.Duration(up * float64(time.Second)))
	d.boot = &t
	return t
}

// fillProc reads stat and cmdline of a process.
func (d *discoverer) fillProc(p *Proc, boot time.Time) {
	st, ok := d.stat(p.PID)
	if ok {
		p.PPID, p.PGID, p.State = st.PPID, st.PGID, st.State
		if !boot.IsZero() {
			p.Started = boot.Add(time.Duration(st.StartTick) * time.Second / clkTck).UTC().Truncate(time.Second)
		}
	}
	if args, err := d.r.cmdline(p.PID); err == nil {
		p.Cmd = shortCmd(args)
	}
}

func shortCmd(args []string) string {
	if len(args) == 0 {
		return ""
	}
	out := append([]string{filepath.Base(args[0])}, args[1:]...)
	return strings.Join(out, " ")
}

// fillDetails reads threads, wait channels, signal handlers and memory of a rank.
func (d *discoverer) fillDetails(r *Rank) {
	st := d.stats[r.PID]
	r.Threads = st.Threads
	r.RSSBytes = float64(st.RSSPages) * 4096
	if b, err := d.r.read(pidPath(r.PID, "status")); err == nil {
		s := parseStatus(b)
		r.SigUSR1 = s.SigCgt&sigBit(sigUSR1) != 0
		r.SigUSR1Ign = s.SigIgn&sigBit(sigUSR1) != 0
		r.NSpid = s.NSpid
		if s.VmRSSKiB > 0 {
			r.RSSBytes = float64(s.VmRSSKiB) * 1024
		}
		if s.Threads > 0 {
			r.Threads = s.Threads
		}
	}
	if b, err := d.r.read(pidPath(r.PID, "wchan")); err == nil {
		r.Wchan = strings.TrimSpace(string(b))
		r.WchanMeaning = WchanMeaning(r.Wchan, r.State)
	}
	defer func() {
		if r.InDriver() {
			r.StateMeaning = DriverMeaning
		}
	}()
	tids, err := d.r.readdir(pidPath(r.PID, "task"))
	if err != nil {
		return
	}
	r.ThreadStates = map[string]int{}
	type wk struct{ wchan, state string }
	groups := map[wk]*Wait{}
	var order []wk
	for _, t := range tids {
		b, err := d.r.read(pidPath(r.PID, "task/"+t+"/stat"))
		if err != nil {
			continue
		}
		ts, ok := parseStat(b)
		if !ok {
			continue
		}
		r.ThreadStates[ts.State]++
		w := ""
		if b, err := d.r.read(pidPath(r.PID, "task/"+t+"/wchan")); err == nil {
			w = strings.TrimSpace(string(b))
		}
		if w == "0" {
			w = ""
		}
		k := wk{w, ts.State}
		g, ok := groups[k]
		if !ok {
			g = &Wait{Wchan: w, State: ts.State, Meaning: WchanMeaning(w, ts.State)}
			groups[k] = g
			order = append(order, k)
		}
		g.Count++
		if strings.Count(g.Names, ",") < 2 && !strings.Contains(g.Names, ts.Comm) {
			if g.Names != "" {
				g.Names += ","
			}
			g.Names += ts.Comm
		}
	}
	for _, k := range order {
		r.ThreadWaits = append(r.ThreadWaits, *groups[k])
	}
	sort.SliceStable(r.ThreadWaits, func(a, b int) bool { return r.ThreadWaits[a].Count > r.ThreadWaits[b].Count })
}

// findAgent picks the ranks' common parent as the launcher (torchrun's elastic agent).
func (d *discoverer) findAgent(j *Job) {
	counts := map[int]int{}
	for _, r := range j.Ranks {
		counts[r.PPID]++
	}
	best, n := 0, 0
	for p, c := range counts {
		if c > n || (c == n && p < best) {
			best, n = p, c
		}
	}
	if best <= 1 {
		return
	}
	a := &Proc{PID: best}
	d.fillProc(a, d.bootTime())
	if a.Cmd == "" && a.State == "" {
		return
	}
	j.Agent = a
	d.keep[best] = true
}

// missingRanks compares LOCAL_WORLD_SIZE with the local ranks found.
func missingRanks(j *Job) []Missing {
	if j.LocalWorld <= 0 {
		return nil
	}
	have := map[int]bool{}
	base := -1
	for _, r := range j.Ranks {
		if r.LocalRank >= 0 {
			have[r.LocalRank] = true
			if base < 0 && r.Rank >= 0 {
				base = r.Rank - r.LocalRank
			}
		}
	}
	if gr, err := strconv.Atoi(j.Ranks[0].Env["GROUP_RANK"]); err == nil {
		base = gr * j.LocalWorld
	}
	var out []Missing
	for l := 0; l < j.LocalWorld; l++ {
		if !have[l] {
			m := Missing{LocalRank: l, Rank: -1}
			if base >= 0 {
				m.Rank = base + l
			}
			out = append(out, m)
		}
	}
	return out
}

// --- file descriptors ---

type fdLink struct {
	fd     string
	target string
}

func (d *discoverer) fds(pid int) []fdLink {
	names, err := d.r.readdir(pidPath(pid, "fd"))
	if err != nil {
		return nil
	}
	sort.Slice(names, func(a, b int) bool { x, _ := strconv.Atoi(names[a]); y, _ := strconv.Atoi(names[b]); return x < y })
	var out []fdLink
	for _, n := range names {
		t, err := d.r.readlink(pidPath(pid, "fd/"+n))
		if err == nil {
			out = append(out, fdLink{n, t})
		}
	}
	return out
}

// gpusOf turns a snapshot into the job model's GPUs.
func gpusOf(node *smi.Node) []GPU {
	var out []GPU
	for _, g := range node.GPUs {
		r := insight.ReadingOf(g)
		gg := GPU{Index: g.Index, UUID: g.UUID, BusID: g.BusID, Minor: g.Minor, Name: g.ShortName(), UtilPct: r.Util, PowerW: r.PowerW,
			LimitW: r.PowerLimit, MemMiB: g.Memory.Used.F(), MemTotal: g.Memory.Total.Or(0), TempC: g.Temp.GPU.Or(0),
			Procs: len(g.Processes), Activity: insight.Classify(r)}
		for _, p := range g.Processes {
			gg.HostPIDs = append(gg.HostPIDs, p.PID)
		}
		out = append(out, gg)
	}
	return out
}

// --- endpoints ---

var (
	reMetricLastStep = regexp.MustCompile(`(?m)^\w*_last_step(?:\{[^}]*\})? ([-+0-9.eE]+)`)
	reMetricLastAt   = regexp.MustCompile(`(?m)^\w*_last_step_timestamp_seconds(?:\{[^}]*\})? ([-+0-9.eE]+)`)
	reMetricCkpt     = regexp.MustCompile(`(?m)^\w*_checkpoint_step(?:\{[^}]*\})? ([-+0-9.eE]+)`)
	reMetricResumed  = regexp.MustCompile(`(?m)^\w*_resumed_from_step(?:\{[^}]*\})? ([-+0-9.eE]+)`)
	reMetricPhase    = regexp.MustCompile(`(?m)^\w*phase\{[^}]*phase="([^"]+)"[^}]*\} 1(?:\.0)?\s*$`)
)

// parseMetrics is ParseMetrics, replaceable by tests.
var parseMetrics = ParseMetrics

// ParseMetrics extracts training progress from Prometheus text (nil if none found).
func ParseMetrics(body string) *Metrics {
	m := &Metrics{LastStep: math.NaN(), LastStepAt: math.NaN(), CheckpointStep: math.NaN(), ResumedFrom: math.NaN()}
	found := false
	get := func(re *regexp.Regexp) float64 {
		if x := re.FindStringSubmatch(body); x != nil {
			if v, err := strconv.ParseFloat(x[1], 64); err == nil {
				found = true
				return v
			}
		}
		return math.NaN()
	}
	m.LastStep = get(reMetricLastStep)
	m.LastStepAt = get(reMetricLastAt)
	m.CheckpointStep = get(reMetricCkpt)
	m.ResumedFrom = get(reMetricResumed)
	if x := reMetricPhase.FindStringSubmatch(body); x != nil {
		m.Phase, found = x[1], true
	}
	if !found {
		return nil
	}
	return m
}

// ProbeTimeout is how long an endpoint probe waits for an answer. A healthy trainer's
// metrics endpoint answers in milliseconds; a frozen one never does, and every refresh
// would wait for it.
const ProbeTimeout = 400 * time.Millisecond

// listening reads the listening TCP sockets (by inode) and the start of the ephemeral
// port range.
func (d *discoverer) listening() map[string]tcpListen {
	out := map[string]tcpListen{}
	for _, f := range []string{"/proc/net/tcp", "/proc/net/tcp6"} {
		if b, err := d.r.read(f); err == nil {
			for _, l := range parseTCP(b) {
				out[l.Inode] = l
			}
		}
	}
	d.lowPort = 32768
	if b, err := d.r.read("/proc/sys/net/ipv4/ip_local_port_range"); err == nil {
		if f := strings.Fields(string(b)); len(f) > 0 {
			if n, err := strconv.Atoi(f[0]); err == nil {
				d.lowPort = n
			}
		}
		d.extra["/proc/sys/net/ipv4/ip_local_port_range"] = true
	}
	return out
}

// endpoints finds the ports each rank listens on and starts probing its HTTP endpoints
// in the background (wg). A stopped or exited process is not probed: it can't answer,
// and waiting for it would slow every refresh.
func (d *discoverer) endpoints(ctx context.Context, j *Job, o Options, wg *sync.WaitGroup) {
	for _, r := range j.Ranks {
		master, _ := strconv.Atoi(r.Env["MASTER_PORT"])
		seen := map[int]bool{}
		listen, via, ownNet := d.listen, "", false
		if l, ip, ok := d.podNet(r.PID); ok {
			listen, via, ownNet = l, ip, true
		}
		for _, f := range d.fds(r.PID) {
			ino, ok := strings.CutPrefix(f.target, "socket:[")
			if !ok {
				continue
			}
			l, ok := listen[strings.TrimSuffix(ino, "]")]
			if !ok || seen[l.Port] {
				continue
			}
			seen[l.Port] = true
			e := Endpoint{Addr: l.Addr, Port: l.Port, Name: portName(l.Port, master, r.Env)}
			// Probe only fixed (non-ephemeral) ports bound to every interface that are not
			// a known internal service: NCCL's bootstrap sockets (ephemeral ports), NCCL RAS
			// (localhost:28028) and the rendezvous store must not get stray HTTP requests.
			wild := l.Addr == "0.0.0.0" || l.Addr == "::"
			e.Probed = !o.NoProbe && wild && l.Port < d.lowPort && e.Name == "" && (!ownNet || via != "")
			if ownNet && wild {
				e.Via = via
			}
			r.Endpoints = append(r.Endpoints, e)
		}
		sort.Slice(r.Endpoints, func(a, b int) bool { return r.Endpoints[a].Port < r.Endpoints[b].Port })
		silent := ""
		switch r.State {
		case "T", "t":
			silent = "not answering (process stopped)"
		case "Z", "X":
			silent = "not answering (process exited)"
		}
		for i := range r.Endpoints {
			e := &r.Endpoints[i]
			if !e.Probed {
				continue
			}
			if silent != "" {
				e.Probe = &runx.ProbeResult{Err: silent}
				continue
			}
			wg.Add(1)
			go func() {
				defer wg.Done()
				defer func() { // a bug here must not take the whole view down
					if x := recover(); x != nil {
						e.Probe, e.Metrics = &runx.ProbeResult{Err: fmt.Sprintf("probe failed: %v", x)}, nil
					}
				}()
				host := e.Addr
				if host == "0.0.0.0" || host == "::" || host == "" {
					host = "127.0.0.1"
					if e.Via != "" {
						host = e.Via
					}
				}
				if strings.Contains(host, ":") || strings.HasPrefix(host, "[") {
					host = "[" + strings.Trim(host, "[]") + "]"
				}
				res := runx.ProcHTTP(ctx, fmt.Sprintf("http://%s:%d/metrics", host, e.Port), ProbeTimeout)
				e.Probe = &res
				if res.Err == "" {
					e.Metrics = parseMetrics(res.Body)
				}
			}()
		}
	}
}

// podNet: a rank in a network namespace of its own (a Kubernetes pod, a container on a
// bridge network) listens on sockets the host's /proc/net/tcp does not list, at an address
// the host can't reach as 127.0.0.1. Its own /proc/<pid>/net/tcp lists them, and the
// namespace's local address (/proc/<pid>/net/fib_trie) is where to probe them: the node
// reaches its pods' IPs. ok is false when the rank shares gpudx's network namespace.
func (d *discoverer) podNet(pid int) (listen map[string]tcpListen, ip string, ok bool) {
	self, err1 := d.r.readlink("/proc/self/ns/net")
	ns, err2 := d.r.readlink(pidPath(pid, "ns/net"))
	if err1 != nil || err2 != nil || self == ns {
		return nil, "", false
	}
	d.extra["/proc/self/ns/net"] = true
	listen = map[string]tcpListen{}
	for _, f := range []string{"net/tcp", "net/tcp6"} {
		if b, err := d.r.read(pidPath(pid, f)); err == nil {
			for _, l := range parseTCP(b) {
				listen[l.Inode] = l
			}
		}
	}
	if b, err := d.r.read(pidPath(pid, "net/fib_trie")); err == nil {
		ip = localIPv4(b)
	}
	return listen, ip, true
}

// localIPv4 is the first non-loopback local address in /proc/net/fib_trie
// ("|-- 10.42.2.68" followed by "/32 host LOCAL").
func localIPv4(b []byte) string {
	last := ""
	for _, l := range strings.Split(string(b), "\n") {
		t := strings.TrimSpace(l)
		if a, ok := strings.CutPrefix(t, "|-- "); ok {
			last = a
			continue
		}
		if strings.HasPrefix(t, "/32 host LOCAL") && last != "" && !strings.HasPrefix(last, "127.") {
			return last
		}
	}
	return ""
}

// portName names the internal ports gpudx must not probe.
func portName(port, master int, env map[string]string) string {
	ras := 28028
	if a := env["NCCL_RAS_ADDR"]; a != "" {
		if i := strings.LastIndexByte(a, ':'); i >= 0 {
			if n, err := strconv.Atoi(a[i+1:]); err == nil {
				ras = n
			}
		}
	}
	switch port {
	case master:
		return "rendezvous store (MASTER_PORT)"
	case ras:
		return "NCCL RAS"
	}
	return ""
}

// --- logs ---

// pipeReader finds the process reading a pipe (its fd 0 is that pipe).
func (d *discoverer) pipeReader(pipe string) int {
	if d.fd0 == nil {
		d.fd0 = map[string]int{}
		for _, pid := range d.pids {
			if t, err := runx.ProcReadlink(pidPath(pid, "fd/0")); err == nil && strings.HasPrefix(t, "pipe:") {
				if _, dup := d.fd0[t]; !dup {
					d.fd0[t] = pid
				}
			}
		}
	}
	pid := d.fd0[pipe]
	if pid > 0 {
		d.r.mu.Lock()
		d.r.links[pidPath(pid, "fd/0")] = pipe
		d.r.mu.Unlock()
	}
	return pid
}

func isFile(t string) bool {
	return strings.HasPrefix(t, "/") && !strings.HasPrefix(t, "/dev/") && !strings.HasPrefix(t, "/proc/") && !strings.HasSuffix(t, " (deleted)")
}

// follow traces where a process's fd goes, through at most 3 pipes.
func (d *discoverer) follow(j *Job, pid int, fd string, depth int, via string) *LogRef {
	t, err := d.r.readlink(pidPath(pid, "fd/"+fd))
	if err != nil {
		return nil
	}
	switch {
	case isFile(t):
		return &LogRef{Path: t, Via: via + "file", Kind: "file"}
	case strings.HasPrefix(t, "/dev/pts/") || strings.HasPrefix(t, "/dev/tty"):
		return &LogRef{Via: via + "a terminal (" + t + ")", Kind: "terminal"}
	case t == "/dev/null":
		return &LogRef{Via: via + "/dev/null (discarded)", Kind: "null"}
	case strings.HasPrefix(t, "socket:"):
		return &LogRef{Via: via + "a socket (journald or the container runtime: try journalctl, docker logs, kubectl logs)", Kind: "socket"}
	case strings.HasPrefix(t, "pipe:"):
		reader := d.pipeReader(t)
		if reader <= 0 {
			return &LogRef{Via: via + "a pipe read outside this PID namespace (the container runtime? try docker/kubectl logs)", Kind: "pipe"}
		}
		d.keep[reader] = true
		p := &Proc{PID: reader}
		d.fillProc(p, time.Time{})
		name := p.Cmd
		if f := strings.Fields(name); len(f) > 0 {
			name = f[0]
		}
		if strings.Contains(p.Cmd, "torchrun") || strings.Contains(p.Cmd, "torch.distributed.run") || (j.Agent != nil && reader == j.Agent.PID) {
			name = "torchrun"
		}
		hop := fmt.Sprintf("%spipe → %s (PID %d) → ", via, name, reader)
		if depth >= 3 {
			return &LogRef{Via: hop + "…", Kind: "pipe"}
		}
		if name != "torchrun" {
			for _, f := range d.fds(reader) {
				if n, _ := strconv.Atoi(f.fd); n < 3 || !isFile(f.target) {
					continue
				}
				if b, err := d.r.read(pidPath(reader, "fdinfo/"+f.fd)); err == nil && !writable(b) {
					continue
				}
				return &LogRef{Path: f.target, Via: hop + "file", Kind: "file"}
			}
		}
		return d.follow(j, reader, "1", depth+1, hop)
	}
	return &LogRef{Via: via + t, Kind: "other"}
}

// writable reads the access mode from /proc/<pid>/fdinfo/<fd>'s octal flags.
func writable(fdinfo []byte) bool {
	for _, l := range strings.Split(string(fdinfo), "\n") {
		if v, ok := strings.CutPrefix(l, "flags:"); ok {
			n, err := strconv.ParseInt(strings.TrimSpace(v), 8, 64)
			return err != nil || n&3 != 0
		}
	}
	return true
}

func (d *discoverer) logs(j *Job) {
	seen := map[string]bool{}
	for _, r := range j.Ranks {
		ref := d.follow(j, r.PID, "1", 1, "fd 1 → ")
		if ref == nil || ref.Path == "" {
			if r2 := d.follow(j, r.PID, "2", 1, "fd 2 → "); r2 != nil && (ref == nil || r2.Path != "") {
				ref = r2
			}
		}
		r.Log = ref
		if ref != nil && ref.Path != "" && !seen[ref.Path] {
			seen[ref.Path] = true
			j.Logs = append(j.Logs, ref.Path)
			if size, mt, err := runx.ProcStat(ref.Path); err == nil {
				runx.ProcRecordStat(ref.Path, size, mt)
			}
		}
	}
}

// pidfiles finds /tmp/*.pid files whose content is a rank's PID.
func (d *discoverer) pidfiles(jobs []*Job) {
	if len(jobs) == 0 {
		return
	}
	names, err := runx.ProcReadDir("/tmp")
	if err != nil {
		return
	}
	var pidNames []string
	byPID := map[int]*Rank{}
	for _, j := range jobs {
		for _, r := range j.Ranks {
			byPID[r.PID] = r
		}
	}
	for _, n := range names {
		if !strings.HasSuffix(n, ".pid") {
			continue
		}
		pidNames = append(pidNames, n)
		p := "/tmp/" + n
		b, err := runx.ProcRead(p)
		if err != nil {
			continue
		}
		pid, err := strconv.Atoi(strings.TrimSpace(string(b)))
		if r := byPID[pid]; err == nil && r != nil {
			r.Pidfile = p
			d.r.keep(p, b)
			d.extra[p] = true
		}
	}
	d.r.mu.Lock()
	d.r.dirs["/tmp"] = pidNames
	d.r.mu.Unlock()
	d.extra["/tmp"] = true
}

// flightRecorder works out where each rank's Flight Recorder dump goes, and finds the
// dumps already written.
func (d *discoverer) flightRecorder(j *Job) {
	env := j.Ranks[0].Env
	prefix := env["TORCH_NCCL_DEBUG_INFO_TEMP_FILE"]
	if prefix == "" {
		prefix = env["TORCH_FR_DUMP_TEMP_FILE"]
	}
	enabled := env["TORCH_NCCL_TRACE_BUFFER_SIZE"] != "" && env["TORCH_NCCL_TRACE_BUFFER_SIZE"] != "0" ||
		env["TORCH_FR_BUFFER_SIZE"] != "" && env["TORCH_FR_BUFFER_SIZE"] != "0"
	if prefix == "" && !enabled {
		return
	}
	if prefix == "" {
		prefix = "/tmp/nccl_trace_rank_"
	}
	j.FRPrefix = prefix
	dir, base := filepath.Dir(prefix), filepath.Base(prefix)
	names, _ := runx.ProcReadDir(dir)
	var dumps []string
	oldest := time.Time{}
	for _, r := range j.Ranks {
		if oldest.IsZero() || r.Started.Before(oldest) {
			oldest = r.Started
		}
	}
	for _, n := range names {
		rest, ok := strings.CutPrefix(n, base)
		if !ok {
			continue
		}
		if _, err := strconv.Atoi(rest); err != nil {
			continue
		}
		dumps = append(dumps, n)
		p := filepath.Join(dir, n)
		j.FRDumps = append(j.FRDumps, p)
		if size, mt, err := runx.ProcStat(p); err == nil {
			runx.ProcRecordStat(p, size, mt)
			if !oldest.IsZero() && mt.Before(oldest) {
				j.FRStale = true
			}
		}
		runx.ProcRecordFile(p)
	}
	runx.ProcRecordDir(dir, dumps)
	for _, r := range j.Ranks {
		r.FRDump = prefix + strconv.Itoa(r.Rank)
		for _, p := range j.FRDumps {
			if p == r.FRDump {
				r.FRDumpExists = true
			}
		}
	}
}

func firstLine(s string) string {
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		return s[:i]
	}
	return s
}
