// Package job discovers a distributed training job running on this node, from /proc and
// nvidia-smi: its rank processes (RANK/LOCAL_RANK/WORLD_SIZE in their environment), the
// torchrun agent that launched them, and for every rank its process state, CPU use,
// threads and wait channels, GPU, listening endpoints, log file (by following its
// stdout through pipes and tee), pidfile and Flight Recorder dump location.
//
// It is the shared model behind `gpudx rank`, `gpudx hang` (live mode) and `gpudx
// report`. Everything works from fixtures (GPUDX_RECORD / GPUDX_FIXTURES); only
// allowlisted environment variables are ever read into memory or recorded.
package job

import (
	"math"
	"time"

	"github.com/jadechip/gpudx/internal/insight"
	"github.com/jadechip/gpudx/internal/runx"
)

// Job is what runs on this node.
type Job struct {
	// ID identifies the job while it runs: its launcher's PID (torchrun's agent survives
	// restarts of the ranks), else its lowest rank PID.
	ID int `json:"id"`
	// Key is the job's identity while it runs, stable when ID's process exits: its
	// launcher ("launcher 6231"); without one (a torchrun that is PID 1 of a container),
	// its TORCHELASTIC_RUN_ID, then MASTER_ADDR:MASTER_PORT, then SLURM_JOB_ID; else its
	// lowest PID. Track a job across refreshes by Key, not ID.
	Key string `json:"key"`
	// Index is the job's number on this node as gpudx job N counts them (1 = the oldest:
	// jobs are numbered by start time, so a number stays while its job runs); JobsOnNode
	// is how many jobs run here.
	Index      int       `json:"index,omitempty"`
	JobsOnNode int       `json:"jobs_on_node,omitempty"`
	Host       string    `json:"host,omitempty"`
	At         time.Time `json:"observed_at"`
	Launcher   string    `json:"launcher"` // torchrun | mpi | slurm | unknown, or the process name (NoRankEnv)
	// NoRankEnv: GPU processes with no rank in their environment (a plain `python
	// train.py`, an inference server): ranks are numbered by GPU, not by the launcher.
	NoRankEnv    bool      `json:"no_rank_env,omitempty"`
	Agent        *Proc     `json:"agent,omitempty"`
	RunID        string    `json:"run_id,omitempty"`
	RestartCount int       `json:"restart_count"` // -1 when unknown
	MaxRestarts  int       `json:"max_restarts"`  // -1 when unknown
	World        int       `json:"world_size"`    // -1 when unknown
	LocalWorld   int       `json:"local_world_size"`
	Ranks        []*Rank   `json:"ranks"`
	Missing      []Missing `json:"missing_ranks,omitempty"`
	// Orphans are data-loader workers of this job whose rank exited (see Notes).
	Orphans    []Orphan `json:"orphans,omitempty"`
	FRPrefix   string   `json:"fr_prefix,omitempty"` // TORCH_NCCL_DEBUG_INFO_TEMP_FILE / TORCH_FR_DUMP_TEMP_FILE
	FRDumps    []string `json:"fr_dumps,omitempty"`  // dump files present now
	FRStale    bool     `json:"fr_dumps_stale,omitempty"`
	Logs       []string `json:"logs,omitempty"` // distinct log files the ranks write to
	GPUs       []GPU    `json:"gpus,omitempty"` // every GPU on the node
	Driver     string   `json:"driver_version,omitempty"`
	Container  string   `json:"container,omitempty"`
	Unreadable int      `json:"unreadable_environments,omitempty"`
	Notes      []string `json:"notes,omitempty"`
	Sources    []string `json:"sources,omitempty"`
}

// Missing is a rank expected on this node (LOCAL_WORLD_SIZE) but not found.
type Missing struct {
	LocalRank int `json:"local_rank"`
	Rank      int `json:"rank"` // -1 when it can't be inferred
}

// Proc is one process.
type Proc struct {
	PID     int       `json:"pid"`
	PPID    int       `json:"ppid"`
	PGID    int       `json:"pgid"`
	Cmd     string    `json:"cmd"` // redacted
	State   string    `json:"state"`
	Started time.Time `json:"started,omitzero"`
}

// Rank is one rank process on this node.
type Rank struct {
	Proc
	Rank         int    `json:"rank"`
	LocalRank    int    `json:"local_rank"`
	World        int    `json:"world_size"`
	StateMeaning string `json:"state_meaning"`
	// StateEnd is the state again at the end of the CPU sample (empty when none was
	// taken): a D state gone by then was a moment in the kernel, not a hang.
	StateEnd     string            `json:"state_end,omitempty"`
	CPU          float64           `json:"cpu_pct"`               // of one core, sampled; NaN when unknown
	Ticks        uint64            `json:"-"`                     // utime+stime (clock ticks), for live CPU deltas
	WorkerTicks  uint64            `json:"-"`                     // the same, summed over its worker processes
	WorkerCPU    float64           `json:"-"`                     // its workers' CPU, % of one core; NaN when unknown
	GPUMemMiB    float64           `json:"gpu_mem_mib,omitempty"` // GPU memory this process holds (0 = unknown)
	Threads      int               `json:"threads"`
	ThreadStates map[string]int    `json:"thread_states,omitempty"`
	Wchan        string            `json:"wchan,omitempty"` // main thread
	WchanMeaning string            `json:"wchan_meaning,omitempty"`
	ThreadWaits  []Wait            `json:"thread_waits,omitempty"` // threads grouped by wait channel
	SigUSR1      bool              `json:"sigusr1_handled"`        // a handler is installed (faulthandler)
	SigUSR1Ign   bool              `json:"sigusr1_ignored,omitempty"`
	RSSBytes     float64           `json:"rss_bytes"`
	NSpid        []int             `json:"nspid,omitempty"`
	Env          map[string]string `json:"env,omitempty"` // allowlisted only
	Workers      []int             `json:"workers,omitempty"`
	GPU          *GPU              `json:"gpu,omitempty"`
	GPUSource    string            `json:"gpu_source,omitempty"` // nvidia-smi | /dev/nvidiaN | CUDA_VISIBLE_DEVICES | LOCAL_RANK
	GPUNote      string            `json:"gpu_note,omitempty"`
	// ExtraGPUs are other GPUs the process also holds a CUDA context on (a stray context,
	// usually torch.cuda work before set_device).
	ExtraGPUs    []int      `json:"extra_gpus,omitempty"`
	HostPID      int        `json:"host_pid,omitempty"` // as nvidia-smi reports it
	Endpoints    []Endpoint `json:"endpoints,omitempty"`
	Log          *LogRef    `json:"log,omitempty"`
	Pidfile      string     `json:"pidfile,omitempty"`
	FRDump       string     `json:"fr_dump,omitempty"` // where this rank's dump goes
	FRDumpExists bool       `json:"fr_dump_exists,omitempty"`
}

// Wait is a group of threads blocked on the same kernel wait channel.
type Wait struct {
	Wchan   string `json:"wchan"`
	Meaning string `json:"meaning,omitempty"`
	State   string `json:"state"`
	Count   int    `json:"count"`
	Names   string `json:"names,omitempty"` // a few thread names
}

// GPU is one GPU with its live telemetry.
type GPU struct {
	Index    int             `json:"index"`
	UUID     string          `json:"uuid"`
	BusID    string          `json:"bus_id"`
	Minor    int             `json:"minor"`
	Name     string          `json:"name,omitempty"`
	UtilPct  float64         `json:"util_pct"`
	PowerW   float64         `json:"power_w"`
	LimitW   float64         `json:"power_limit_w"`
	MemMiB   float64         `json:"mem_used_mib"`
	MemTotal float64         `json:"mem_total_mib,omitempty"` // 0 = unknown
	TempC    float64         `json:"temp_c,omitempty"`        // 0 = unknown
	Procs    int             `json:"processes"`
	HostPIDs []int           `json:"host_pids,omitempty"`
	Activity insight.Verdict `json:"activity"`
}

// Endpoint is a TCP port a rank listens on, and whether it answers.
type Endpoint struct {
	Addr    string            `json:"addr"`
	Port    int               `json:"port"`
	Name    string            `json:"name,omitempty"` // a known internal service (not probed)
	Probed  bool              `json:"probed"`
	Via     string            `json:"via,omitempty"` // a rank in its own network namespace (a pod): the address probed
	Probe   *runx.ProbeResult `json:"probe,omitempty"`
	Metrics *Metrics          `json:"metrics,omitempty"`
}

// Answers reports whether the endpoint was probed and answered.
func (e Endpoint) Answers() bool { return e.Probed && e.Probe != nil && e.Probe.Err == "" }

// Metrics are the training-progress values found in a Prometheus endpoint's text
// (metric names ending in _last_step, _last_step_timestamp_seconds, _checkpoint_step, and
// a phase="…" label set to 1).
type Metrics struct {
	LastStep       float64 `json:"last_step"`
	LastStepAt     float64 `json:"last_step_timestamp_seconds"`
	CheckpointStep float64 `json:"checkpoint_step"`
	ResumedFrom    float64 `json:"resumed_from_step"`
	Phase          string  `json:"phase,omitempty"`
}

// LogRef is where a rank's output ends up, and how gpudx found it.
type LogRef struct {
	Path string `json:"path,omitempty"`
	Via  string `json:"via"` // "fd 1 → pipe → tee (PID 9440) → file"
	Kind string `json:"kind"`
}

// Rank returns the rank with global rank r (nil if not on this node).
func (j *Job) Rank(r int) *Rank {
	for _, x := range j.Ranks {
		if x.Rank == r {
			return x
		}
	}
	return nil
}

// Endpoint returns the rank's answering (or first probed) HTTP endpoint, if any.
func (r *Rank) Endpoint() *Endpoint {
	for i := range r.Endpoints {
		if r.Endpoints[i].Answers() {
			return &r.Endpoints[i]
		}
	}
	for i := range r.Endpoints {
		if r.Endpoints[i].Probed {
			return &r.Endpoints[i]
		}
	}
	return nil
}

// StartupWindow is how long after they start ranks count as starting up: CUDA init,
// rendezvous and loading put them in odd states (D inside the NVIDIA driver, an idle
// GPU, a silent endpoint) that would be alarming later.
const StartupWindow = 2 * time.Minute

// Young reports whether the rank started less than StartupWindow before at.
func (r *Rank) Young(at time.Time) bool {
	return !r.Started.IsZero() && at.Sub(r.Started) < StartupWindow
}

// Blocked reports whether the rank is in D state, and still was at the end of the CPU
// sample when one was taken (a D state gone by then was a moment in the kernel).
func (r *Rank) Blocked() bool { return r.State == "D" && (r.StateEnd == "" || r.StateEnd == "D") }

// InDriver reports whether the rank is in D state inside the NVIDIA driver (its main
// thread's wait channel, or a thread in D state there).
func (r *Rank) InDriver() bool {
	if r.State != "D" {
		return false
	}
	if InDriver(r.Wchan) {
		return true
	}
	for _, w := range r.ThreadWaits {
		if w.State == "D" && InDriver(w.Wchan) {
			return true
		}
	}
	return false
}

// Launched is when the job started: its launcher's start (which survives torchrun
// restarts), else its oldest rank's. Jobs are numbered by it, oldest first.
func (j *Job) Launched() time.Time {
	if j.Agent != nil && !j.Agent.Started.IsZero() {
		return j.Agent.Started
	}
	return j.Started()
}

// Started is when the job's oldest rank started (this attempt; zero if unknown).
func (j *Job) Started() time.Time {
	var t time.Time
	for _, r := range j.Ranks {
		if r.Started.IsZero() {
			continue
		}
		if t.IsZero() || r.Started.Before(t) {
			t = r.Started
		}
	}
	return t
}

// Starting reports whether a job is starting up: it has logged no step since its ranks
// started (this attempt), and they started less than StartupWindow ago. Past that it is
// never "starting": an attempt that has not stepped in two minutes counts as stuck.
func Starting(j *Job, p Progress) bool {
	if j == nil {
		return false
	}
	t := j.Started()
	if t.IsZero() {
		return false
	}
	if !p.LastStepAt.IsZero() && !p.LastStepAt.Before(t) {
		return false // a step in this attempt: it runs
	}
	return j.At.Sub(t) < StartupWindow
}

func nan() float64 { return math.NaN() }

// InKubernetes reports whether the job's ranks run in a Kubernetes pod, where the pod's
// controller (Job, JobSet) and its probes restart the job, not only torchrun.
func (j *Job) InKubernetes() bool {
	return j != nil && len(j.Ranks) > 0 && j.Ranks[0].Env["KUBERNETES_SERVICE_HOST"] != ""
}
