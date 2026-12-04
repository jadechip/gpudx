package job

import (
	"fmt"
	"math"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/jadechip/gpudx/internal/insight"
	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
)

// Which GPU a process uses, and whose nvidia-smi's processes are.
//
// nvidia-smi lists the processes with a CUDA context on each GPU, and the memory each
// holds there, by PID. Inside a container those are host PIDs, which don't exist in our
// /proc. So:
//
//  1. Same PID namespace: the PID is the process.
//  2. Otherwise, the /dev/nvidiaN files a process holds open (N is nvidia-smi's
//     minor_number, not the index): ~23 handles on a GPU it has a context on, 3-7 on the
//     others (CUDA init, NCCL peers).
//  3. A process with contexts on several GPUs (torch.cuda work before set_device leaves a
//     small one on GPU 0) uses the one where nvidia-smi shows the most memory for the
//     processes on exactly those GPUs; LOCAL_RANK % GPUs when that does not decide.
//  4. Host PIDs are attributed to the processes here that explain them, by the set of
//     GPUs, then GPU by GPU; only the ones nobody here explains are other processes.
//
// Rank-less GPU processes in another PID namespace (a plain `python train.py` in a
// container) are found by scanning /proc/*/fd, only while nvidia-smi shows host PIDs
// nobody here explains, and re-reading only the processes that are new since last time.

var reDevNvidia = regexp.MustCompile(`^/dev/nvidia(\d+)$`)

// gpuMap is one nvidia-smi snapshot, indexed for mapping processes.
type gpuMap struct {
	node    *smi.Node
	gpus    []GPU
	index   map[int]int             // minor number → GPU index
	minor   map[int]int             // GPU index → minor number
	smi     map[int]map[int]float64 // nvidia-smi PID → GPU index → MiB (compute processes)
	name    map[int]string          // nvidia-smi PID → process name
	claimed map[int]bool            // nvidia-smi PIDs explained by a process here
}

func newGPUMap(node *smi.Node) *gpuMap {
	m := &gpuMap{node: node, gpus: gpusOf(node), index: map[int]int{}, minor: map[int]int{},
		smi: map[int]map[int]float64{}, name: map[int]string{}, claimed: map[int]bool{}}
	for _, g := range node.GPUs {
		if g.Minor >= 0 {
			m.index[g.Minor], m.minor[g.Index] = g.Index, g.Minor
		}
		for _, p := range g.Processes {
			if p.Type == "G" { // graphics (a display server): never a job
				continue
			}
			if m.smi[p.PID] == nil {
				m.smi[p.PID] = map[int]float64{}
			}
			m.smi[p.PID][g.Index] += p.UsedMiB.Or(0)
			if p.Name != "" {
				m.name[p.PID] = p.Name
			}
		}
	}
	return m
}

func total(gs map[int]float64) float64 {
	s := 0.0
	for _, v := range gs {
		s += v
	}
	return s
}

func gpuSet(gs map[int]float64) []int {
	out := make([]int, 0, len(gs))
	for g := range gs {
		out = append(out, g)
	}
	sort.Ints(out)
	return out
}

func setKey(idx []int) string { return fmt.Sprint(idx) }

// most is the GPU where a process holds the most memory. On a tie: prefer when it is
// one of the tied GPUs, else -1 (ambiguous).
func most(gs map[int]float64, prefer int) int {
	best, bv, tie := -1, math.Inf(-1), false
	for _, g := range gpuSet(gs) {
		switch v := gs[g]; {
		case v > bv:
			best, bv, tie = g, v, false
		case v == bv:
			tie = true
		}
	}
	if !tie {
		return best
	}
	if v, ok := gs[prefer]; ok && v == bv {
		return prefer
	}
	return -1
}

// gpuUser is a process here that holds GPU device files, for matching nvidia-smi's host
// PIDs.
type gpuUser struct {
	pid   int
	held  map[int]int // GPU index → /dev/nvidiaN handles
	ctx   []int       // the GPUs it has a CUDA context on (sorted)
	gpu   int         // the GPU decided for it (-1 unknown), for processes whose files can't be read
	host  int         // the nvidia-smi PID it explains (0 = none)
	exact bool        // host is surely its own (the only candidate)
	rank  *Rank       // nil for a rank-less process
}

// contexts are the GPUs a process has a context on: those it holds open more than half
// as often as its most-held one.
func contexts(held map[int]int) []int {
	top := 0
	for _, c := range held {
		top = max(top, c)
	}
	var out []int
	for g, c := range held {
		if c*2 > top {
			out = append(out, g)
		}
	}
	sort.Ints(out)
	return out
}

// held counts the GPU device files a process holds open, by GPU index.
func (d *discoverer) held(pid int, m *gpuMap) map[int]int {
	out := map[int]int{}
	for mn, c := range d.minorsHeld(pid) {
		if g, ok := m.index[mn]; ok {
			out[g] += c
		}
	}
	return out
}

// minorsHeld counts the /dev/nvidia<minor> files a process holds open (not nvidiactl,
// nvidia-uvm or nvidia-modeset).
func (d *discoverer) minorsHeld(pid int) map[int]int {
	out := map[int]int{}
	for _, f := range d.fds(pid) {
		if x := reDevNvidia.FindStringSubmatch(f.target); x != nil {
			n, _ := strconv.Atoi(x[1])
			out[n]++
		}
	}
	return out
}

// placement is where a process runs.
type placement struct {
	gpu      int // index, -1 unknown
	source   string
	note     string
	extra    []int   // other GPUs it holds a context on
	extraMiB float64 // memory it holds on them (NaN when unknown)
	mainMiB  float64 // memory it holds on its GPU (NaN when unknown)
	host     int     // its nvidia-smi PID, when resolved by PID
	user     *gpuUser
}

// place decides which GPU a process uses (pid, or alts: its workers, for the same-
// namespace case). lr and env are its LOCAL_RANK and environment (-1, nil for none).
func (d *discoverer) place(pid int, alts []int, lr int, env map[string]string, m *gpuMap) placement {
	pl := placement{gpu: -1, extraMiB: math.NaN(), mainMiB: math.NaN()}
	envIdx := gpuFromEnv(lr, env, m.gpus)
	// 1. Same PID namespace: nvidia-smi lists the process (or one of its workers).
	for _, p := range append([]int{pid}, alts...) {
		gs, ok := m.smi[p]
		if !ok || m.claimed[p] {
			continue
		}
		m.claimed[p] = true
		pl.host, pl.source = p, "nvidia-smi"
		if pl.gpu = most(gs, envIdx); pl.gpu < 0 {
			pl.gpu = gpuSet(gs)[0]
		}
		pl.extra, pl.extraMiB = extras(gs, pl.gpu)
		pl.mainMiB = gs[pl.gpu]
		if len(pl.extra) > 0 {
			pl.note = fmt.Sprintf("nvidia-smi lists it on %s; it holds the most memory on GPU %d (%.0f MiB)", insight.GPUList(gpuSet(gs)), pl.gpu, gs[pl.gpu])
		}
		return pl
	}
	// 2. The GPU device files it holds open.
	u := &gpuUser{pid: pid, held: d.held(pid, m), gpu: -1}
	u.ctx = contexts(u.held)
	pl.user = u
	dev := func(g int) string { return fmt.Sprintf("/dev/nvidia%d", m.minor[g]) }
	switch {
	case len(u.ctx) == 1:
		g := u.ctx[0]
		pl.gpu, pl.source = g, dev(g)
		if len(u.held) > 1 {
			second := 0
			for x, c := range u.held {
				if x != g {
					second = max(second, c)
				}
			}
			pl.note = fmt.Sprintf("holds %s open %d times vs at most %d for the other GPUs (peers, via NCCL)", dev(g), u.held[g], second)
		}
	case len(u.ctx) > 1:
		// 3. Contexts on several GPUs: nvidia-smi's memory for the processes on exactly
		// those GPUs says which one it works on (they all agree, or it does not decide).
		key, best, agree := setKey(u.ctx), -1, true
		extraMiB, bestMiB := math.NaN(), math.NaN()
		n := 0
		for _, h := range sortedPIDs(m.smi) {
			gs := m.smi[h]
			if m.claimed[h] || setKey(gpuSet(gs)) != key {
				continue
			}
			n++
			g := most(gs, -1)
			_, mib := extras(gs, g)
			switch {
			case g < 0 || (best >= 0 && g != best):
				agree = false
			case n == 1:
				best, extraMiB, bestMiB = g, mib, gs[g]
			default:
				if mib != extraMiB {
					extraMiB = math.NaN()
				}
				if gs[g] != bestMiB {
					bestMiB = math.NaN()
				}
			}
		}
		if agree && best >= 0 {
			pl.gpu, pl.source = best, dev(best)
			pl.extra = without(u.ctx, best)
			pl.extraMiB, pl.mainMiB = extraMiB, bestMiB
			pl.note = fmt.Sprintf("holds contexts on %s (%s open %d times each); nvidia-smi shows the most memory on GPU %d", insight.GPUList(u.ctx), devs(u.ctx, m), u.held[best], best)
			if !math.IsNaN(bestMiB) && !math.IsNaN(extraMiB) && len(pl.extra) == 1 {
				pl.note += fmt.Sprintf(" (%.0f MiB, against %.0f MiB on GPU %d)", bestMiB, extraMiB, pl.extra[0])
			}
			break
		}
		if contains(u.ctx, envIdx) {
			pl.gpu, pl.source = envIdx, envSource(env)
		} else {
			pl.gpu, pl.source = u.ctx[0], dev(u.ctx[0])
		}
		pl.extra = without(u.ctx, pl.gpu)
		pl.note = fmt.Sprintf("holds contexts on %s equally and nvidia-smi does not tell them apart", insight.GPUList(u.ctx))
	case envIdx >= 0:
		pl.gpu, pl.source = envIdx, envSource(env)
	}
	u.gpu = pl.gpu
	return pl
}

func extras(gs map[int]float64, main int) ([]int, float64) {
	var out []int
	mib := math.NaN()
	for _, g := range gpuSet(gs) {
		if g == main {
			continue
		}
		out = append(out, g)
		if len(out) == 1 {
			mib = gs[g]
		} else if gs[g] != mib {
			mib = math.NaN()
		}
	}
	return out, mib
}

func without(xs []int, x int) []int {
	var out []int
	for _, v := range xs {
		if v != x {
			out = append(out, v)
		}
	}
	return out
}

func contains(xs []int, x int) bool {
	for _, v := range xs {
		if v == x {
			return true
		}
	}
	return false
}

func devs(idx []int, m *gpuMap) string {
	var out []string
	for _, g := range idx {
		out = append(out, fmt.Sprintf("/dev/nvidia%d", m.minor[g]))
	}
	return strings.Join(out, ", ")
}

func sortedPIDs(m map[int]map[int]float64) []int {
	out := make([]int, 0, len(m))
	for p := range m {
		out = append(out, p)
	}
	sort.Ints(out)
	return out
}

// match attributes the nvidia-smi PIDs nobody claimed yet to processes here: first by
// the exact set of GPUs (a process with a stray context on GPU 0 is listed on GPU 0 and
// on its own), then GPU by GPU (the process holding that GPU's device file most often
// first). A process explains one nvidia-smi PID; it is surely its own (exact) when it
// was the only candidate.
func (m *gpuMap) match(users []*gpuUser) {
	hostsBy := map[string][]int{}
	for _, h := range sortedPIDs(m.smi) {
		if !m.claimed[h] {
			k := setKey(gpuSet(m.smi[h]))
			hostsBy[k] = append(hostsBy[k], h)
		}
	}
	usersBy := map[string][]*gpuUser{}
	var keys []string
	for _, u := range users {
		if u.host == 0 && len(u.ctx) > 0 {
			k := setKey(u.ctx)
			if usersBy[k] == nil {
				keys = append(keys, k)
			}
			usersBy[k] = append(usersBy[k], u)
		}
	}
	for _, k := range keys {
		us, hs := usersBy[k], hostsBy[k]
		sort.Slice(us, func(a, b int) bool { return us[a].pid < us[b].pid })
		for i := 0; i < len(us) && i < len(hs); i++ {
			us[i].host, us[i].exact = hs[i], len(us) == 1 && len(hs) == 1
			m.claimed[hs[i]] = true
		}
	}
	for _, g := range m.gpus {
		var hs []int
		for _, h := range sortedPIDs(m.smi) {
			if _, on := m.smi[h][g.Index]; on && !m.claimed[h] {
				hs = append(hs, h)
			}
		}
		var us []*gpuUser
		for _, u := range users {
			if u.host == 0 && (contains(u.ctx, g.Index) || (len(u.ctx) == 0 && u.gpu == g.Index)) {
				us = append(us, u)
			}
		}
		sort.SliceStable(us, func(a, b int) bool {
			if us[a].held[g.Index] != us[b].held[g.Index] {
				return us[a].held[g.Index] > us[b].held[g.Index]
			}
			return us[a].pid < us[b].pid
		})
		for i := 0; i < len(us) && i < len(hs); i++ {
			us[i].host, us[i].exact = hs[i], len(us) == 1 && len(hs) == 1
			m.claimed[hs[i]] = true
		}
	}
}

// mapGPUs maps every rank of j to its GPU and returns the ranks that still need their
// nvidia-smi (host) PID matched.
func (d *discoverer) mapGPUs(j *Job, m *gpuMap) []*gpuUser {
	j.Sources = append(j.Sources, fmt.Sprintf("%s: %d GPU(s)", d.gpuSrc, len(m.node.GPUs)))
	j.GPUs = gpusOf(m.node)
	byIndex := map[int]*GPU{}
	for i := range j.GPUs {
		byIndex[j.GPUs[i].Index] = &j.GPUs[i]
	}
	var users []*gpuUser
	for _, r := range j.Ranks {
		pl := d.place(r.PID, r.Workers, r.LocalRank, r.Env, m)
		if r.GPU = byIndex[pl.gpu]; r.GPU != nil {
			r.GPUSource, r.GPUNote = pl.source, pl.note
		}
		r.ExtraGPUs, r.HostPID = pl.extra, pl.host
		d.extraMiB[r.PID] = [2]float64{pl.extraMiB, pl.mainMiB}
		if pl.host > 0 {
			r.GPUMemMiB = total(m.smi[pl.host])
		}
		if pl.user != nil {
			pl.user.rank = r
			users = append(users, pl.user)
		}
	}
	return users
}

// matchRanks attributes host PIDs to the ranks of every job (another PID namespace).
func (d *discoverer) matchRanks(m *gpuMap, users []*gpuUser) {
	m.match(users)
	for _, u := range users {
		if u.exact && u.rank != nil {
			u.rank.HostPID, u.rank.GPUMemMiB = u.host, total(m.smi[u.host])
			if mib := extraOn(m.smi[u.host], u.rank.ExtraGPUs); !math.IsNaN(mib) && u.rank.GPU != nil {
				d.extraMiB[u.pid] = [2]float64{mib, m.smi[u.host][u.rank.GPU.Index]}
			}
		}
	}
}

func extraOn(gs map[int]float64, extra []int) float64 {
	if len(extra) == 0 {
		return math.NaN()
	}
	mib := gs[extra[0]]
	for _, g := range extra[1:] {
		if gs[g] != mib {
			return math.NaN()
		}
	}
	return mib
}

// strayNote says which ranks also hold a context on another GPU: "ranks 1-3,5-7 also
// hold a small context on GPU 0 (416 MiB each): usually torch.cuda work before
// set_device".
func (d *discoverer) strayNote(j *Job) {
	type key struct {
		gpus string
		mib  float64
	}
	groups := map[key][]int{}
	var order []key
	small := map[key]bool{}
	for _, r := range j.Ranks {
		if len(r.ExtraGPUs) == 0 || r.GPU == nil {
			continue
		}
		mm := d.extraMiB[r.PID]
		mib, main := mm[0], mm[1]
		k := key{insight.GPUList(r.ExtraGPUs), mib}
		if math.IsNaN(mib) {
			k.mib = -1
		}
		if groups[k] == nil {
			order = append(order, k)
			small[k] = true
		}
		groups[k] = append(groups[k], r.Rank)
		if math.IsNaN(mib) || math.IsNaN(main) || mib*2 > main {
			small[k] = false
		}
	}
	for _, k := range order {
		rs := groups[k]
		who, verb := "rank "+strconv.Itoa(rs[0]), "holds"
		if len(rs) > 1 {
			who, verb = "ranks "+ui.Ranks(rs), "hold"
		}
		what := "a context"
		if small[k] {
			what = "a small context"
		}
		mem := ""
		if k.mib >= 0 {
			mem = fmt.Sprintf(" (%.0f MiB", k.mib)
			if len(rs) > 1 {
				mem += " each"
			}
			mem += ")"
		}
		j.Notes = append(j.Notes, fmt.Sprintf("%s also %s %s on %s%s: usually torch.cuda work before set_device", who, verb, what, k.gpus, mem))
	}
}

// fdCache remembers which processes hold GPU device files (by PID and start time), so
// that a live view refreshing every 2 s re-reads the fds of new processes only.
var fdCache struct {
	sync.Mutex
	procs map[int]heldEntry
	key   string // the unexplained nvidia-smi PIDs at the last full scan
	scans int    // scans since the last full one
}

type heldEntry struct {
	start uint64
	held  map[int]int // minor number → handles
}

// minContextHandles: a process with a CUDA context holds its GPU's device file ~20
// times; NVML tools (nvidia-smi, DCGM, exporters, nvidia-persistenced) hold each GPU 1-4
// times and are no GPU job.
const minContextHandles = 8

// FullScanEvery is how many refreshes reuse the device-file scan of processes already
// seen before re-reading them all (gpudx job refreshes every 2 s). A change in the host
// PIDs nobody explains rescans at once.
const FullScanEvery = 15

// scanDevices finds the processes here that hold GPU device files (skip: ranks, their
// workers and launchers). foreign are the nvidia-smi PIDs nobody here explains.
func (d *discoverer) scanDevices(m *gpuMap, skip map[int]bool, foreign []int) []*gpuUser {
	key := fmt.Sprint(foreign)
	var known map[int]heldEntry
	cache := !runx.Replaying()
	if cache {
		fdCache.Lock()
		defer fdCache.Unlock()
		if fdCache.procs == nil || fdCache.key != key || fdCache.scans >= FullScanEvery {
			fdCache.procs, fdCache.key, fdCache.scans = map[int]heldEntry{}, key, 0
		}
		fdCache.scans++
		known = fdCache.procs
	}
	fresh := map[int]heldEntry{}
	self := os.Getpid()
	var out []*gpuUser
	for _, pid := range d.pids {
		if skip[pid] || pid <= 2 || (cache && pid == self) {
			continue
		}
		st, ok := d.stat(pid)
		if !ok || st.PPID == 2 { // gone, or a kernel thread
			continue
		}
		e, hit := known[pid]
		if !hit || e.start != st.StartTick {
			e = heldEntry{start: st.StartTick, held: d.minorsHeld(pid)}
		}
		fresh[pid] = e
		if len(e.held) == 0 {
			continue
		}
		u := &gpuUser{pid: pid, held: map[int]int{}, gpu: -1}
		for mn, c := range e.held {
			if g, ok := m.index[mn]; ok {
				u.held[g] += c
			}
		}
		u.ctx = contexts(u.held)
		top := 0
		for _, c := range u.held {
			top = max(top, c)
		}
		if top >= minContextHandles {
			out = append(out, u)
		}
	}
	if cache {
		fdCache.procs = fresh
	}
	return out
}

// foreign reports whether an nvidia-smi PID is not a process of this PID namespace: it
// does not exist here, or it does and holds no GPU device file (a different process
// with the same number). Another user's process (fds unreadable) is not foreign.
func (d *discoverer) foreign(pid int) bool {
	if _, ok := d.stat(pid); !ok {
		return true
	}
	if _, err := d.r.readdir(pidPath(pid, "fd")); err != nil {
		return false
	}
	return !d.holdsGPU(pid)
}

// holdsGPU reports whether a process has a /dev/nvidiaN device file open.
func (d *discoverer) holdsGPU(pid int) bool { return len(d.minorsHeld(pid)) > 0 }

// gpuProcesses turns the GPU processes no rank job explains into jobs (when they run
// here and we may read them) and the rest into Others. skip: rank processes, their
// workers and launchers.
func (d *discoverer) gpuProcesses(s *Scan, m *gpuMap, skip map[int]bool) {
	type gp struct {
		pid, gpu, host int
		mem            float64
		name, source   string
	}
	byPID := map[int]*gp{}
	// 1. nvidia-smi PIDs of this PID namespace that hold a GPU device file.
	var foreign []int
	for _, h := range sortedPIDs(m.smi) {
		if m.claimed[h] || skip[h] {
			continue
		}
		gs := m.smi[h]
		if _, ok := d.stat(h); ok && d.holdsGPU(h) {
			m.claimed[h] = true
			g := most(gs, -1)
			if g < 0 {
				g = gpuSet(gs)[0]
			}
			byPID[h] = &gp{pid: h, gpu: g, host: h, mem: total(gs), name: m.name[h], source: "nvidia-smi"}
			continue
		}
		if d.foreign(h) {
			foreign = append(foreign, h)
		}
	}
	// 2. Host PIDs nobody explains: the processes here that hold GPU device files.
	if len(foreign) > 0 {
		found := d.scanDevices(m, skip, foreign)
		m.match(found)
		for _, u := range found {
			if u.host == 0 {
				continue
			}
			gs := m.smi[u.host]
			g := most(gs, -1)
			if g < 0 || !contains(u.ctx, g) {
				g = u.ctx[0]
			}
			x := &gp{pid: u.pid, gpu: g, source: fmt.Sprintf("/dev/nvidia%d", m.minor[g])}
			if u.exact {
				x.host, x.mem, x.name = u.host, total(gs), m.name[u.host]
			}
			byPID[u.pid] = x
		}
	}
	if len(byPID) == 0 {
		return
	}
	mine := map[int]bool{}
	var order []int
	for pid := range byPID {
		mine[pid] = true
		order = append(order, pid)
	}
	sort.Ints(order)
	// Group by process tree: a process whose parent is also a GPU process belongs to
	// the parent's job (an inference server's tensor-parallel workers), and siblings
	// started by the same launcher belong together (multiprocessing.spawn, Ray) unless
	// that parent is a shell or a service manager (two runs started from one terminal).
	root := func(pid int) int {
		for i := 0; i < 64; i++ {
			pp := d.stats[pid].PPID
			if !mine[pp] {
				return pid
			}
			pid = pp
		}
		return pid
	}
	groupOf := func(pid int) int {
		r := root(pid)
		pp := d.stats[r].PPID
		if pp <= 1 {
			return r
		}
		if st, ok := d.stat(pp); ok && !shellish(st.Comm) {
			return -pp // keyed by the launcher (negative: never a member's PID)
		}
		return r
	}
	groups := map[int][]int{}
	var roots []int
	for _, pid := range order {
		r := groupOf(pid)
		if _, ok := groups[r]; !ok {
			roots = append(roots, r)
		}
		groups[r] = append(groups[r], pid)
	}
	boot := d.bootTime()
	children := d.childrenOf()
	for _, rt := range roots {
		ps := groups[rt]
		sort.Slice(ps, func(a, b int) bool {
			if byPID[ps[a]].gpu != byPID[ps[b]].gpu {
				return byPID[ps[a]].gpu < byPID[ps[b]].gpu
			}
			return ps[a] < ps[b]
		})
		j := &Job{At: d.at, RestartCount: -1, MaxRestarts: -1, World: len(ps), LocalWorld: len(ps), NoRankEnv: true, ID: ps[0]}
		low := ps[0]
		for _, p := range ps {
			low = min(low, p)
		}
		j.Key = fmt.Sprintf("pid %d", low)
		if rt < 0 { // the launcher of sibling GPU processes
			a := &Proc{PID: -rt}
			d.fillProc(a, boot)
			j.Agent, j.ID, j.Key = a, -rt, fmt.Sprintf("launcher %d", -rt)
			d.keep[-rt] = true
		}
		j.GPUs = gpusOf(m.node)
		byIdx := map[int]*GPU{}
		for i := range j.GPUs {
			byIdx[j.GPUs[i].Index] = &j.GPUs[i]
		}
		// Numbered by GPU, so that a process exiting does not renumber the others (rows
		// and events are keyed by rank); a second process on a GPU gets a number after
		// every GPU's.
		taken := map[int]bool{}
		next := len(m.gpus)
		for _, pid := range ps {
			next = max(next, byPID[pid].gpu+1)
		}
		for _, pid := range ps {
			n := byPID[pid].gpu
			if n < 0 || taken[n] {
				n, next = next, next+1
			}
			taken[n] = true
			env, _ := d.r.environ(pid)
			r := &Rank{Rank: n, LocalRank: n, World: len(ps), Env: env, CPU: math.NaN(), WorkerCPU: math.NaN()}
			r.PID = pid
			d.keep[pid] = true
			for _, c := range children[pid] {
				if !mine[c] {
					r.Workers = append(r.Workers, c)
					d.keep[c] = true
				}
			}
			d.fillProc(&r.Proc, boot)
			r.StateMeaning = StateMeaning(r.State)
			d.fillDetails(r)
			x := byPID[pid]
			r.GPU, r.GPUSource, r.HostPID, r.GPUMemMiB = byIdx[x.gpu], x.source, x.host, x.mem
			j.Ranks = append(j.Ranks, r)
		}
		j.Launcher = d.stats[ps[0]].Comm
		if j.Agent != nil {
			j.Launcher = d.stats[j.Agent.PID].Comm
		}
		if j.Launcher == "" {
			j.Launcher = "process"
		}
		j.Sources = append(j.Sources, fmt.Sprintf("nvidia-smi + /proc: %d GPU process(es) with no rank in their environment, numbered by GPU", len(ps)))
		s.Jobs = append(s.Jobs, j)
	}
}

// others lists the nvidia-smi processes nobody here explains: another user's, or in
// another PID namespace (another container, or the host).
func (d *discoverer) others(s *Scan, m *gpuMap) {
	for _, h := range sortedPIDs(m.smi) {
		if m.claimed[h] {
			continue
		}
		gs := m.smi[h]
		g := most(gs, -1)
		if g < 0 {
			g = gpuSet(gs)[0]
		}
		o := OtherProc{PID: h, GPU: g, Name: m.name[h], MemMiB: total(gs), UID: -1}
		if _, ok := d.stat(h); ok {
			o.Visible = true
			if b, err := d.r.read(pidPath(h, "status")); err == nil {
				o.UID = parseUID(b)
			}
		}
		s.Others = append(s.Others, o)
	}
}

// shellish: parents that start unrelated programs (a terminal's shell, a service
// manager, a container's init), so their children are not one job.
func shellish(comm string) bool {
	switch comm {
	case "bash", "sh", "zsh", "fish", "dash", "ksh", "tcsh", "csh", "tmux", "tmux: server", "screen", "sshd",
		"systemd", "init", "su", "sudo", "login", "nohup", "tini", "docker-init", "dumb-init", "containerd-shim",
		"containerd-shim-runc-v2", "conmon", "supervisord", "runsv", "s6-supervise", "jupyter-lab", "jupyter-notebook":
		return true
	}
	return false
}

// childrenOf maps every process to its children (reads every /proc/<pid>/stat once).
func (d *discoverer) childrenOf() map[int][]int {
	out := map[int][]int{}
	for _, pid := range d.pids {
		b, err := runx.ProcRead(pidPath(pid, "stat"))
		if err != nil {
			continue
		}
		if st, ok := parseStat(b); ok {
			out[st.PPID] = append(out[st.PPID], pid)
		}
	}
	return out
}

func envSource(env map[string]string) string {
	if strings.TrimSpace(env["CUDA_VISIBLE_DEVICES"]) != "" {
		return "CUDA_VISIBLE_DEVICES"
	}
	return "LOCAL_RANK"
}

// gpuFromEnv: CUDA_VISIBLE_DEVICES (one entry, or the LOCAL_RANK-th, modulo the list),
// else LOCAL_RANK modulo the GPUs (torchrun's convention: cuda:LOCAL_RANK, and
// LOCAL_RANK % device_count when there are more ranks than GPUs). -1 when it can't tell.
func gpuFromEnv(lr int, env map[string]string, gpus []GPU) int {
	if cvd := strings.TrimSpace(env["CUDA_VISIBLE_DEVICES"]); cvd != "" {
		list := strings.Split(cvd, ",")
		pick := ""
		switch {
		case len(list) == 1:
			pick = list[0]
		case lr >= 0:
			pick = list[lr%len(list)]
		}
		pick = strings.TrimSpace(pick)
		if i, err := strconv.Atoi(pick); err == nil {
			return i
		}
		if strings.HasPrefix(pick, "GPU-") {
			for _, g := range gpus {
				if strings.HasPrefix(g.UUID, pick) {
					return g.Index
				}
			}
		}
		return -1
	}
	if lr >= 0 && len(gpus) > 0 {
		return gpus[lr%len(gpus)].Index
	}
	return -1
}
