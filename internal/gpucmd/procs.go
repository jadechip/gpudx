package gpucmd

import (
	"context"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/spf13/cobra"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/insight"
	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
)

// NewProcsCommand builds `gpudx procs`.
func NewProcsCommand() *cobra.Command {
	cmd := &cobra.Command{
		Use:   "procs",
		Short: "Map GPU processes to ranks, local PIDs and GPUs (container-aware)",
		Long: `Answer "which rank runs on which GPU, and what is its PID here?".

gpudx combines nvidia-smi's compute processes with a scan of local processes whose
environment carries torchrun's RANK / LOCAL_RANK / WORLD_SIZE / CUDA_VISIBLE_DEVICES
(MPI and Slurm equivalents as a fallback). Data-loader workers that inherit a rank's
environment are folded into their rank.

Inside a container nvidia-smi reports HOST PIDs, which do not exist in the container's
PID namespace: you cannot py-spy or kill them from here. gpudx detects this and matches
host PIDs to local processes by GPU instead, so the PID column is the one to use
locally. Reading other users' /proc/<pid>/environ needs root.`,
		Example: `  gpudx procs
  sudo gpudx procs            # see ranks owned by other users
  gpudx procs --json | jq '.ranks[] | {rank, pid, gpu}'
  py-spy dump --pid "$(gpudx procs --json | jq '.ranks[] | select(.gpu==5) | .pid')"`,
		GroupID: app.GroupGPU,
		Args:    cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			return runProcs(cmd.Context())
		},
	}
	return cmd
}

// RankRow is one rank (or GPU process) in `gpudx procs`.
type RankRow struct {
	Rank      int      `json:"rank"`       // -1 when unknown
	LocalRank int      `json:"local_rank"` // -1 when unknown
	World     int      `json:"world_size"` // -1 when unknown
	PID       int      `json:"pid"`        // in our PID namespace; 0 when not visible
	HostPID   int      `json:"host_pid"`   // as nvidia-smi reports it; 0 when unmatched
	Match     string   `json:"match"`      // how HostPID was found: "same pid", "by GPU", ""
	GPU       int      `json:"gpu"`        // -1 when unknown
	GPUSource string   `json:"gpu_source"` // "nvidia-smi", "CUDA_VISIBLE_DEVICES", "LOCAL_RANK"
	UUID      string   `json:"gpu_uuid,omitempty"`
	UsedMiB   float64  `json:"used_mib"`
	Command   string   `json:"command"`
	Workers   []int    `json:"workers,omitempty"` // child processes sharing the rank's env
	NSpid     []int    `json:"nspid,omitempty"`
	Env       []string `json:"env,omitempty"`
}

// ProcsReport is `gpudx procs --json`.
type ProcsReport struct {
	Container  containerInfo     `json:"container"`
	PIDsHidden bool              `json:"nvidia_smi_pids_not_visible"`
	Findings   []insight.Finding `json:"findings"`
	Ranks      []RankRow         `json:"ranks"`
	Unmatched  []RankRow         `json:"unmatched_gpu_processes"`
	Unreadable int               `json:"unreadable_environments"`
}

func runProcs(ctx context.Context) error {
	n, err := smi.Snapshot(ctx)
	if err != nil {
		return fail(err)
	}
	rep := buildProcs(n)
	if app.Opts.JSON {
		return ui.JSON(rep)
	}
	hints := printFindings(rep.Findings, 0)

	rows := append(append([]RankRow(nil), rep.Ranks...), rep.Unmatched...)
	if len(rows) > 0 {
		ui.Println()
		pidHdr := "HOST PID"
		if !rep.PIDsHidden {
			pidHdr = "SMI PID"
		}
		t := ui.NewTable("RANK", "LOCAL", "PID", pidHdr, "GPU", "UUID", "MEM", "COMMAND").AlignRight(0, 1, 2, 3, 4, 6).Compact()
		for _, r := range rows {
			gpu := ui.Dim("?")
			if r.GPU >= 0 {
				gpu = strconv.Itoa(r.GPU)
				if r.GPUSource != "nvidia-smi" {
					gpu += ui.Dim("*")
				}
			}
			cmd := truncate(r.Command, 44)
			if len(r.Workers) > 0 {
				cmd += ui.Dim(fmt.Sprintf(" +%d worker", len(r.Workers)))
				if len(r.Workers) > 1 {
					cmd += ui.Dim("s")
				}
			}
			host := ui.Dim("-")
			if r.HostPID > 0 {
				host = strconv.Itoa(r.HostPID)
				if r.Match == "by GPU" {
					host += ui.Dim("≈")
				}
			}
			mem := ui.Dim("-")
			if r.UsedMiB > 0 {
				mem = ui.Bytes(r.UsedMiB * 1024 * 1024)
			}
			uuid := ui.Dim("-")
			if r.UUID != "" {
				uuid = ui.Dim(ui.Short(r.UUID))
			}
			t.Row(intOrDash(r.Rank), intOrDash(r.LocalRank), pidCell(r), host, gpu, uuid, mem, cmd)
		}
		var cap []string
		if rep.PIDsHidden {
			cap = append(cap, "PID = local PID (use it for py-spy/gdb here) · HOST PID = nvidia-smi's, ≈ matched by GPU")
		}
		for _, r := range rows {
			if r.GPU >= 0 && r.GPUSource != "nvidia-smi" {
				cap = append(cap, "* GPU inferred from LOCAL_RANK / CUDA_VISIBLE_DEVICES")
				break
			}
		}
		t.Caption(strings.Join(cap, "\n"))
		t.Print()
	}
	if len(rep.Ranks) > 0 {
		hints = append(hints, "`gpudx rank` adds each rank's process state, CPU, endpoint and log file; `gpudx rank N` its stack and last log lines")
	}
	printHints(hints, 3)
	return nil
}

func intOrDash(i int) string {
	if i < 0 {
		return ui.Dim("-")
	}
	return strconv.Itoa(i)
}

func pidCell(r RankRow) string {
	if r.PID <= 0 {
		return ui.Dim("-")
	}
	s := strconv.Itoa(r.PID)
	if len(r.NSpid) > 1 {
		s += ui.Dim(fmt.Sprintf(" (ctr %d)", r.NSpid[len(r.NSpid)-1]))
	}
	return s
}

// buildProcs does the mapping; split out so tests can call it on fixtures.
func buildProcs(n *smi.Node) ProcsReport {
	rep := ProcsReport{Container: detectContainer(), Ranks: []RankRow{}, Unmatched: []RankRow{}}

	// nvidia-smi's view: PID -> process, per GPU.
	type smiProc struct {
		p       smi.Process
		claimed bool
	}
	var smiProcs []*smiProc
	byPID := map[int]*smiProc{}
	for _, g := range n.GPUs {
		for _, p := range g.Processes {
			sp := &smiProc{p: p}
			smiProcs = append(smiProcs, sp)
			byPID[p.PID] = sp
		}
	}
	hidden := 0
	for _, sp := range smiProcs {
		if !pidVisible(sp.p.PID) {
			hidden++
		}
	}
	rep.PIDsHidden = hidden > 0 && hidden == len(smiProcs)

	// Local view: processes with a rank in their environment.
	infos := map[int]*procInfo{}
	for _, pid := range listPIDs() {
		pi, err := readProcInfo(pid)
		if err != nil {
			continue
		}
		if !pi.EnvReadable {
			if _, isGPU := byPID[pid]; isGPU || looksLikeTrainer(pi) {
				rep.Unreadable++
			}
			continue
		}
		infos[pid] = pi
	}
	cands := map[int]*procInfo{}
	for pid, pi := range infos {
		if _, ok := pi.rankOf(false); ok {
			cands[pid] = pi
		} else if _, ok := pi.Env["LOCAL_RANK"]; ok {
			cands[pid] = pi
		}
	}
	if len(cands) == 0 { // MPI / Slurm launchers: only trust processes that hold a GPU
		for pid, pi := range infos {
			if _, ok := pi.rankOf(true); ok {
				if _, isGPU := byPID[pid]; isGPU {
					cands[pid] = pi
				}
			}
		}
	}
	// Fold children that inherited the same rank env (data-loader workers) into the parent.
	key := func(p *procInfo) string {
		r, _ := p.rankOf(true)
		return fmt.Sprintf("%d/%d", r, p.localRank())
	}
	workers := map[int][]int{}
	var mains []*procInfo
	for _, pi := range cands {
		root := pi
		for {
			parent, ok := cands[root.PPID]
			if !ok || key(parent) != key(pi) {
				break
			}
			root = parent
		}
		if root != pi {
			workers[root.PID] = append(workers[root.PID], pi.PID)
			continue
		}
		mains = append(mains, pi)
	}

	gpuByIndex := map[int]smi.GPU{}
	for _, g := range n.GPUs {
		gpuByIndex[g.Index] = g
	}
	for _, pi := range mains {
		rank, _ := pi.rankOf(true)
		row := RankRow{Rank: rank, LocalRank: pi.localRank(), World: pi.envInt("WORLD_SIZE"), PID: pi.PID, GPU: -1,
			Command: shortCommand(pi.Cmdline), NSpid: pi.NSpid}
		if row.World < 0 {
			row.World = pi.envInt("SLURM_NTASKS")
		}
		for _, k := range sortedKeys(pi.Env) {
			row.Env = append(row.Env, k+"="+pi.Env[k])
		}
		w := workers[pi.PID]
		sort.Ints(w)
		row.Workers = w
		// Same PID namespace: nvidia-smi names the process (and its real GPU) directly.
		for _, pid := range append([]int{pi.PID}, w...) {
			if sp, ok := byPID[pid]; ok && !sp.claimed {
				sp.claimed = true
				row.HostPID, row.Match = pid, "same pid"
				row.GPU, row.GPUSource, row.UUID = sp.p.GPU, "nvidia-smi", sp.p.GPUUUID
				row.UsedMiB += sp.p.UsedMiB.Or(0)
			}
		}
		if row.GPU < 0 {
			row.GPU, row.GPUSource = gpuFromEnv(pi, n)
			if g, ok := gpuByIndex[row.GPU]; ok {
				row.UUID = g.UUID
			}
		}
		rep.Ranks = append(rep.Ranks, row)
		recordProc(pi)
	}
	sort.Slice(rep.Ranks, func(i, j int) bool {
		a, b := rep.Ranks[i], rep.Ranks[j]
		if a.Rank != b.Rank {
			return a.Rank < b.Rank
		}
		return a.PID < b.PID
	})

	// Different PID namespace: match host PIDs to ranks by GPU when unambiguous.
	for i := range rep.Ranks {
		r := &rep.Ranks[i]
		if r.HostPID > 0 || r.UUID == "" {
			continue
		}
		var on []*smiProc
		for _, sp := range smiProcs {
			if !sp.claimed && sp.p.GPUUUID == r.UUID {
				on = append(on, sp)
			}
		}
		if len(on) == 1 {
			on[0].claimed = true
			r.HostPID, r.Match, r.UsedMiB = on[0].p.PID, "by GPU", on[0].p.UsedMiB.Or(0)
		}
	}
	for _, sp := range smiProcs {
		if sp.claimed {
			continue
		}
		row := RankRow{Rank: -1, LocalRank: -1, World: -1, HostPID: sp.p.PID, GPU: sp.p.GPU, GPUSource: "nvidia-smi",
			UUID: sp.p.GPUUUID, UsedMiB: sp.p.UsedMiB.Or(0), Command: sp.p.Name}
		if pidVisible(sp.p.PID) {
			row.PID = sp.p.PID
			if pi, err := readProcInfo(sp.p.PID); err == nil {
				row.Command = shortCommand(pi.Cmdline)
			}
		} else if row.Command == "" {
			row.Command = ui.Dim("(not visible here)")
		}
		rep.Unmatched = append(rep.Unmatched, row)
	}
	rep.Findings = procsFindings(rep, n, len(smiProcs))
	return rep
}

func looksLikeTrainer(p *procInfo) bool {
	c := strings.ToLower(p.command())
	for _, k := range []string{"python", "torchrun", "torch.distributed", "deepspeed", "accelerate"} {
		if strings.Contains(c, k) {
			return true
		}
	}
	return false
}

// gpuFromEnv infers a rank's GPU: CUDA_VISIBLE_DEVICES (one entry, or the LOCAL_RANK-th
// entry), else LOCAL_RANK itself (torchrun's default device = cuda:LOCAL_RANK).
func gpuFromEnv(p *procInfo, n *smi.Node) (int, string) {
	lr := p.localRank()
	if cvd, ok := p.Env["CUDA_VISIBLE_DEVICES"]; ok && strings.TrimSpace(cvd) != "" {
		list := strings.Split(cvd, ",")
		pick := ""
		switch {
		case len(list) == 1:
			pick = list[0]
		case lr >= 0 && lr < len(list):
			pick = list[lr]
		}
		pick = strings.TrimSpace(pick)
		if i, err := strconv.Atoi(pick); err == nil {
			return i, "CUDA_VISIBLE_DEVICES"
		}
		if strings.HasPrefix(pick, "GPU-") {
			for _, g := range n.GPUs {
				if strings.HasPrefix(g.UUID, pick) {
					return g.Index, "CUDA_VISIBLE_DEVICES"
				}
			}
		}
		if pick != "" || len(list) > 1 {
			return -1, ""
		}
	}
	if lr >= 0 && lr < len(n.GPUs) {
		return lr, "LOCAL_RANK"
	}
	return -1, ""
}

func procsFindings(rep ProcsReport, n *smi.Node, nSMI int) []insight.Finding {
	var fs []insight.Finding
	if rep.PIDsHidden {
		var pids []string
		for _, r := range rep.Unmatched {
			pids = append(pids, strconv.Itoa(r.HostPID))
		}
		for _, r := range rep.Ranks {
			if r.HostPID > 0 {
				pids = append(pids, strconv.Itoa(r.HostPID))
			}
		}
		sort.Strings(pids)
		if len(pids) > 4 {
			pids = append(pids[:3], fmt.Sprintf("+%d more", len(pids)-3))
		}
		where := "a different PID namespace"
		if rep.Container.InContainer {
			where = "this container"
		}
		f := insight.Finding{Level: ui.Info, Code: "pid-namespace",
			Title: fmt.Sprintf("nvidia-smi reports host PIDs (%s) that do not exist in %s", strings.Join(pids, ", "), where),
			Why:   "the GPU driver sees the host's PID namespace; py-spy, gdb and kill here need the local PID, which gpudx matches by GPU"}
		if rep.Container.Evidence != "" {
			f.Why += " (container: " + rep.Container.Evidence + ")"
		}
		fs = append(fs, f)
	}
	if len(rep.Ranks) == 0 {
		switch {
		case nSMI == 0:
			fs = append(fs, insight.Finding{Level: ui.Info, Code: "no-procs", Title: "no GPU processes and no ranks (RANK/LOCAL_RANK) found"})
		case rep.Unreadable > 0:
			fs = append(fs, insight.Finding{Level: ui.Warn, Code: "env-unreadable",
				Title: fmt.Sprintf("%d GPU process(es), but %d candidate process environments are not readable", nSMI, rep.Unreadable),
				Hint:  "run as the job's user or with sudo to read /proc/<pid>/environ"})
		default:
			fs = append(fs, insight.Finding{Level: ui.Info, Code: "no-ranks",
				Title: fmt.Sprintf("%d GPU process(es), but no local process has RANK/LOCAL_RANK in its environment", nSMI),
				Why:   "not a torchrun/MPI job, launched in another container, or (in a replay) no /proc fixtures were recorded"})
		}
		return fs
	}

	// Ranks summary.
	var ranks, world []int
	worlds := map[int]bool{}
	for _, r := range rep.Ranks {
		if r.Rank >= 0 {
			ranks = append(ranks, r.Rank)
		}
		if r.World > 0 {
			worlds[r.World] = true
		}
	}
	for w := range worlds {
		world = append(world, w)
	}
	title := fmt.Sprintf("%d rank(s) on this node: %s", len(rep.Ranks), ui.Ranks(ranks))
	if len(world) == 1 {
		title = fmt.Sprintf("%d of %d ranks run on this node (ranks %s)", len(rep.Ranks), world[0], ui.Ranks(ranks))
		if len(rep.Ranks) < world[0] {
			title += ": a multi-node job"
		}
	}
	fs = append(fs, insight.Finding{Level: ui.Good, Code: "ranks", Title: title})

	// Two ranks on one GPU / ranks with no GPU memory / GPU processes with no rank.
	onGPU := map[int][]int{}
	var noMem []int
	for _, r := range rep.Ranks {
		if r.GPU >= 0 {
			onGPU[r.GPU] = append(onGPU[r.GPU], r.Rank)
		}
		if r.HostPID == 0 && nSMI > 0 {
			noMem = append(noMem, r.Rank)
		}
	}
	var gpus []int
	for g := range onGPU {
		gpus = append(gpus, g)
	}
	sort.Ints(gpus)
	for _, g := range gpus {
		if rs := onGPU[g]; len(rs) > 1 {
			fs = append(fs, insight.Finding{Level: ui.Warn, Code: "shared-gpu", GPUs: []int{g},
				Title: fmt.Sprintf("ranks %s share GPU %d", ui.Ranks(rs), g),
				Why:   "usually a missing torch.cuda.set_device(LOCAL_RANK) or a wrong CUDA_VISIBLE_DEVICES: ranks contend for one GPU while others sit idle"})
		}
	}
	if len(noMem) > 0 && !rep.PIDsHidden {
		fs = append(fs, insight.Finding{Level: ui.Warn, Code: "rank-no-gpu",
			Title: fmt.Sprintf("rank %s holds no GPU memory", ui.Ranks(noMem)),
			Why:   "it has not initialised CUDA yet (stuck before the first GPU call?) or runs on a GPU nvidia-smi attributes to another PID"})
	}
	if len(rep.Unmatched) > 0 && len(rep.Ranks) > 0 {
		var gs []int
		for _, u := range rep.Unmatched {
			gs = append(gs, u.GPU)
		}
		fs = append(fs, insight.Finding{Level: ui.Info, Code: "gpu-proc-no-rank", GPUs: gs,
			Title: fmt.Sprintf("%d GPU process(es) on %s not matched to a rank", len(rep.Unmatched), insight.GPUList(dedupe(gs)))})
	}
	insight.Sort(fs)
	return fs
}

func dedupe(xs []int) []int {
	seen := map[int]bool{}
	var out []int
	for _, x := range xs {
		if !seen[x] {
			seen[x] = true
			out = append(out, x)
		}
	}
	sort.Ints(out)
	return out
}
