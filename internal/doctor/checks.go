// Package doctor answers "is this node ready to run and debug GPU training jobs?" (gpudx
// doctor) and installs what is missing (gpudx setup).
package doctor

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/jadechip/gpudx/internal/dcgm"
	"github.com/jadechip/gpudx/internal/health"
	"github.com/jadechip/gpudx/internal/nccltest"
	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/ui"
	"github.com/jadechip/gpudx/internal/xid"
)

// Categories, in display order.
const (
	CatDriver    = "Driver & GPUs"
	CatDCGM      = "DCGM"
	CatNCCL      = "NCCL & benchmarks"
	CatDebug     = "Debuggability"
	CatContainer = "Container & permissions"
	CatNetwork   = "Network"
)

// Categories lists the categories in display order.
var Categories = []string{CatDriver, CatDCGM, CatNCCL, CatDebug, CatContainer, CatNetwork}

// Setup components a check can point at.
const (
	CompDCGM      = "dcgm"
	CompNCCLTests = "nccl-tests"
	CompPySpy     = "py-spy"
)

// Check is one readiness check.
type Check struct {
	Category  string   `json:"category"`
	Name      string   `json:"name"`
	Level     ui.Level `json:"-"`
	Detail    string   `json:"detail"`
	Explain   string   `json:"explain,omitempty"`   // why it matters, in plain words
	Fix       string   `json:"fix,omitempty"`       // what to run or change
	Component string   `json:"component,omitempty"` // gpudx setup <component> fixes it
}

// MarshalJSON adds the status word.
func (c Check) MarshalJSON() ([]byte, error) {
	type plain Check
	return json.Marshal(struct {
		plain
		Status string `json:"status"`
	}{plain(c), c.Level.String()})
}

// facts is the shared, lazily computed state checks read. Each fact is computed once even
// when several checks running in parallel ask for it.
type facts struct {
	ctx context.Context

	smiOnce sync.Once
	smiRows []health.Row
	smiErr  error

	hdrOnce sync.Once
	cudaVer string // driver's CUDA version, e.g. "12.8"

	linksOnce sync.Once
	links     []health.GPULinks
	linksErr  error

	discOnce sync.Once
	disc     *dcgm.Discovery
	discErr  error

	binOnce sync.Once
	bins    map[string]string

	capOnce sync.Once
	caps    uint64
	uid0    bool
	capErr  error

	ibOnce sync.Once
	ibDevs []string

	nvccOnce sync.Once
	nvcc     NVCC

	ncclOnce sync.Once
	nccl     []NCCLLib

	klogOnce sync.Once
	klogSrc  string
	klogErr  error
}

func (f *facts) gpus() ([]health.Row, error) {
	f.smiOnce.Do(func() {
		f.smiRows, _, f.smiErr = health.QueryGPU(f.ctx, "index", "name", "uuid", "driver_version", "persistence_mode",
			"ecc.mode.current", "mig.mode.current", "compute_cap")
	})
	return f.smiRows, f.smiErr
}

var cudaHdr = regexp.MustCompile(`CUDA Version:\s*([0-9.]+)`)

// cuda returns the highest CUDA version the driver supports ("12.8"), from nvidia-smi's banner.
func (f *facts) cuda() string {
	f.hdrOnce.Do(func() {
		if res, err := runx.Run(f.ctx, "nvidia-smi"); err == nil || res.Stdout != "" {
			if m := cudaHdr.FindStringSubmatch(res.Stdout); m != nil {
				f.cudaVer = m[1]
			}
		}
	})
	return f.cudaVer
}

func (f *facts) nvlinks() ([]health.GPULinks, error) {
	f.linksOnce.Do(func() { f.links, f.linksErr = health.NVLinks(f.ctx) })
	return f.links, f.linksErr
}

func (f *facts) discovery() (*dcgm.Discovery, error) {
	f.discOnce.Do(func() {
		if !f.has("dcgmi") {
			f.discErr = dcgm.ErrNotInstalled
			return
		}
		f.disc, f.discErr = dcgm.Discover(f.ctx)
	})
	return f.disc, f.discErr
}

func (f *facts) has(name string) bool {
	f.binOnce.Do(func() { f.bins = which(f.ctx, toolNames...) })
	_, ok := f.bins[name]
	return ok
}

func (f *facts) path(name string) string {
	f.has(name)
	return f.bins[name]
}

func (f *facts) capEff() (uint64, error) {
	f.capOnce.Do(func() { f.caps, f.uid0, f.capErr = procStatusCaps() })
	return f.caps, f.capErr
}

// restricted reports whether processes here, nv-hostengine included, lack CAP_SYS_ADMIN:
// in a container, or as root (root on a VM or bare metal has every capability, so root
// without it is a container even when no container marker is visible). A normal user on a
// VM lacks it too, but there nv-hostengine runs as a root service, so it doesn't matter.
func (f *facts) restricted() bool {
	caps, err := f.capEff()
	return err == nil && !hasCap(caps, capSysAdmin) && (f.uid0 || containerKind() != "")
}

func (f *facts) rdma() []string {
	f.ibOnce.Do(func() { f.ibDevs, _ = listDir("/sys/class/infiniband") })
	return f.ibDevs
}

func (f *facts) kernelLog() (string, error) {
	f.klogOnce.Do(func() { _, f.klogSrc, f.klogErr = xid.ReadKernelLog(f.ctx) })
	return f.klogSrc, f.klogErr
}

// Run runs every check (in parallel) and returns them in display order.
func Run(ctx context.Context) []Check {
	f := &facts{ctx: ctx}
	groups := []func(*facts) []Check{driverChecks, dcgmChecks, ncclChecks, debugChecks, containerChecks, networkChecks}
	out := make([][]Check, len(groups))
	var wg sync.WaitGroup
	for i, g := range groups {
		wg.Add(1)
		go func(i int, g func(*facts) []Check) {
			defer wg.Done()
			defer func() {
				if r := recover(); r != nil {
					out[i] = []Check{{Category: Categories[i], Name: "internal error", Level: ui.Unknown,
						Detail: fmt.Sprint(r), Fix: "please report this at the gpudx issue tracker"}}
				}
			}()
			out[i] = g(f)
		}(i, g)
	}
	wg.Wait()
	var all []Check
	for i, cs := range out {
		for _, c := range cs {
			c.Category = Categories[i]
			all = append(all, c)
		}
	}
	return all
}

// --- Driver & GPUs ----------------------------------------------------------------------

func driverChecks(f *facts) []Check {
	rows, err := f.gpus()
	if err != nil {
		c := Check{Name: "nvidia-smi", Level: ui.Bad, Detail: shortErr(err),
			Explain: "Without a working driver and nvidia-smi nothing else can be checked.",
			Fix:     "install the NVIDIA driver on the host; in a container, start it with --gpus all (NVIDIA Container Toolkit)"}
		if errors.Is(err, runx.ErrNotFound) {
			c.Detail = "nvidia-smi not found"
		}
		return []Check{c}
	}
	var cs []Check
	drv := rows[0]["driver_version"]
	detail := "driver " + drv
	if cv := f.cuda(); cv != "" {
		detail += " · supports CUDA ≤ " + cv
	}
	cs = append(cs, Check{Name: "nvidia-smi", Level: ui.Good, Detail: detail})

	// GPU count and model
	models := map[string][]int{}
	var caps []string
	for _, r := range rows {
		i, _ := r.Int("index")
		models[r["name"]] = append(models[r["name"]], int(i))
		if cc := r["compute_cap"]; cc != "" && !contains(caps, cc) {
			caps = append(caps, cc)
		}
	}
	if len(models) == 1 {
		d := fmt.Sprintf("%d× %s", len(rows), rows[0]["name"])
		if len(caps) == 1 {
			d += " (sm_" + strings.ReplaceAll(caps[0], ".", "") + ")"
		}
		cs = append(cs, Check{Name: "GPUs", Level: ui.Good, Detail: d})
	} else {
		var parts []string
		for m, ids := range models {
			parts = append(parts, fmt.Sprintf("%s on GPU %s", m, ui.Ranks(ids)))
		}
		sort.Strings(parts)
		cs = append(cs, Check{Name: "GPUs", Level: ui.Warn, Detail: "mixed models: " + strings.Join(parts, "; "),
			Explain: "A job spanning different GPU models runs at the speed of the slowest one."})
	}

	cs = append(cs, perGPU(rows, "persistence_mode", "Persistence mode",
		Check{Level: ui.Warn, Explain: "Without it the driver tears down GPU state when no process uses it, so every job start pays seconds of initialisation.",
			Fix: "on the host: nvidia-smi -pm 1, or run nvidia-persistenced"}))
	cs = append(cs, perGPU(rows, "ecc.mode.current", "ECC",
		Check{Level: ui.Warn, Explain: "With ECC off, memory bit flips silently corrupt training data instead of being reported.",
			Fix: "on the host: nvidia-smi -e 1, then reboot"}))

	var mig []int
	for _, r := range rows {
		if r.Yes("mig.mode.current") {
			i, _ := r.Int("index")
			mig = append(mig, int(i))
		}
	}
	switch {
	case len(mig) > 0:
		cs = append(cs, Check{Name: "MIG", Level: ui.Info, Detail: "on for GPU " + ui.Ranks(mig),
			Explain: "Jobs see MIG slices, not whole GPUs; NCCL cannot use NVLink between slices."})
	case rows[0].Has("mig.mode.current"):
		cs = append(cs, Check{Name: "MIG", Level: ui.Good, Detail: "off"})
	}

	cs = append(cs, nvlinkCheck(f))
	if c, ok := fabricCheck(f, len(rows)); ok {
		cs = append(cs, c)
	}
	return cs
}

// perGPU checks a yes/no field on every GPU; bad is the check to return when some GPU says no.
func perGPU(rows []health.Row, field, name string, bad Check) Check {
	var off []int
	known := 0
	for _, r := range rows {
		if !r.Has(field) {
			continue
		}
		known++
		if !r.Yes(field) {
			i, _ := r.Int("index")
			off = append(off, int(i))
		}
	}
	switch {
	case known == 0:
		return Check{Name: name, Level: ui.Info, Detail: "not supported on these GPUs"}
	case len(off) == 0:
		return Check{Name: name, Level: ui.Good, Detail: "on for all GPUs"}
	}
	bad.Name = name
	bad.Detail = "off on GPU " + ui.Ranks(off)
	return bad
}

func nvlinkCheck(f *facts) Check {
	links, err := f.nvlinks()
	if err != nil {
		return Check{Name: "NVLink", Level: ui.Unknown, Detail: "nvidia-smi nvlink failed: " + shortErr(err)}
	}
	if !health.HasNVLink(links) {
		return Check{Name: "NVLink", Level: ui.Info, Detail: "none: GPUs talk over PCIe"}
	}
	up, total := 0, 0
	var downGPUs []int
	speed := 0.0
	for _, l := range links {
		up += l.ActiveCount()
		total += len(l.Links)
		if len(l.Inactive()) > 0 {
			downGPUs = append(downGPUs, l.GPU)
		}
		for _, x := range l.Links {
			if x.Active && speed == 0 {
				speed = x.SpeedGBs
			}
		}
	}
	switch {
	case up == 0:
		return Check{Name: "NVLink", Level: ui.Warn, Detail: fmt.Sprintf("all %d links down", total),
			Explain: "NCCL will fall back to PCIe or host memory. On NVSwitch systems this usually means the fabric manager is not running.",
			Fix:     "gpudx health (per-link detail); check nvidia-fabricmanager on the host"}
	case len(downGPUs) > 0:
		return Check{Name: "NVLink", Level: ui.Bad, Detail: fmt.Sprintf("%d/%d links up; links down on GPU %s", up, total, ui.Ranks(downGPUs)),
			Explain: "A down link cuts GPU-to-GPU bandwidth and usually needs a GPU reset or hardware service.",
			Fix:     "gpudx health"}
	}
	per := total / max(1, len(links))
	return Check{Name: "NVLink", Level: ui.Good, Detail: fmt.Sprintf("%d/%d links up (%d per GPU × %s GB/s)", up, total, per, strconv.FormatFloat(speed, 'f', -1, 64))}
}

var (
	fabricState = regexp.MustCompile(`(?m)^\s*State\s*:\s*(.+?)\s*$`)
	// nvswitchDev matches one switch's device node. /dev/nvidia-nvswitchctl is not one: the
	// driver creates it on PCIe-only machines too.
	nvswitchDev = regexp.MustCompile(`^nvidia-nvswitch[0-9]+$`)
)

// fabricCheck reports on the NVSwitch fabric manager, only when NVSwitches are present.
func fabricCheck(f *facts, ngpu int) (Check, bool) {
	switches := 0
	if d, err := f.discovery(); err == nil {
		switches = d.NvSwitches // DCGM enumerates the switches: trust it
	} else if devs, err := listDir("/dev"); err == nil {
		for _, d := range devs {
			if nvswitchDev.MatchString(d) {
				switches++
			}
		}
	}
	if switches == 0 {
		return Check{Name: "Fabric manager", Level: ui.Info, Detail: "not needed (no NVSwitch)"}, true
	}
	res, err := runx.Run(f.ctx, "nvidia-smi", "-q")
	if err != nil {
		return Check{Name: "Fabric manager", Level: ui.Unknown, Detail: fmt.Sprintf("%d NVSwitches; fabric state unknown", switches)}, true
	}
	// "Fabric" section: State : Completed / In Progress / Not Started / N/A
	idx := strings.Index(res.Stdout, "    Fabric\n")
	state := ""
	if idx >= 0 {
		if m := fabricState.FindStringSubmatch(res.Stdout[idx:]); m != nil {
			state = m[1]
		}
	}
	switch strings.ToLower(state) {
	case "completed":
		return Check{Name: "Fabric manager", Level: ui.Good, Detail: fmt.Sprintf("fabric ready (%d NVSwitches)", switches)}, true
	case "", "n/a", "not supported":
		// GPUs before Hopper don't report a fabric state, so N/A is not a fault.
		return Check{Name: "Fabric manager", Level: ui.Unknown, Detail: fmt.Sprintf("%d NVSwitches; the GPUs don't report a fabric state", switches),
			Fix: "systemctl status nvidia-fabricmanager"}, true
	}
	return Check{Name: "Fabric manager", Level: ui.Bad, Detail: "fabric state: " + state,
		Explain: "On NVSwitch systems GPUs cannot use NVLink until the fabric manager has set up the fabric; CUDA may refuse to start.",
		Fix:     "on the host: systemctl enable --now nvidia-fabricmanager (its version must match the driver exactly)"}, true
}

// --- DCGM -------------------------------------------------------------------------------

func dcgmChecks(f *facts) []Check {
	if !f.has("dcgmi") {
		return []Check{{Name: "dcgmi", Level: ui.Warn, Detail: "not installed",
			Explain:   "No DCGM means no health watches, no active diagnostics and no Xid events when the kernel log is unreadable.",
			Fix:       "gpudx setup dcgm",
			Component: CompDCGM}}
	}
	var cs []Check
	v, err := dcgm.Version(f.ctx)
	if err != nil {
		cs = append(cs, Check{Name: "dcgmi", Level: ui.Good, Detail: "installed (version unknown)"})
	} else {
		cs = append(cs, Check{Name: "dcgmi", Level: ui.Good, Detail: "version " + v})
	}
	d, err := f.discovery()
	if err != nil {
		lvl, det := ui.Warn, shortErr(err)
		if errors.Is(err, dcgm.ErrHostEngine) {
			det = "nv-hostengine not running or not reachable"
		}
		cs = append(cs, Check{Name: "Host engine", Level: lvl, Detail: det,
			Explain:   "dcgmi talks to the nv-hostengine daemon; without it DCGM health and diagnostics do nothing.",
			Fix:       "gpudx setup dcgm   (or: nv-hostengine -b 127.0.0.1)",
			Component: CompDCGM})
		return cs
	}
	cs = append(cs, Check{Name: "Host engine", Level: ui.Good, Detail: fmt.Sprintf("reachable; sees %d GPUs, %d NVSwitches", len(d.GPUs), d.NvSwitches)})

	if ws, err := dcgm.HealthWatches(f.ctx); err != nil {
		cs = append(cs, Check{Name: "Health watches", Level: ui.Unknown, Detail: shortErr(err)})
	} else {
		on := dcgm.WatchesOn(ws)
		var off []string
		for _, w := range ws {
			if !w.On {
				off = append(off, w.System)
			}
		}
		switch {
		case on == 0:
			cs = append(cs, Check{Name: "Health watches", Level: ui.Warn, Detail: "off",
				Explain: "DCGM only records health incidents (ECC, PCIe, NVLink, thermal, Xids) for systems it watches, from the moment they are enabled.",
				Fix:     "dcgmi health -s a"})
		case len(off) > 0:
			cs = append(cs, Check{Name: "Health watches", Level: ui.Good, Detail: fmt.Sprintf("%d/%d systems watched (off: %s)", on, len(ws), strings.Join(off, ", "))})
		default:
			cs = append(cs, Check{Name: "Health watches", Level: ui.Good, Detail: fmt.Sprintf("all %d systems watched", on)})
		}
	}

	if ok, err := dcgm.ProfilingStatus(f.ctx); ok {
		cs = append(cs, Check{Name: "Profiling metrics", Level: ui.Good, Detail: "SM / tensor activity (fields 1002, 1004) available"})
	} else {
		c := Check{Name: "Profiling metrics", Level: ui.Warn, Detail: "unavailable: " + shortErr(err),
			Explain: "SM_ACTIVE and TENSOR_ACTIVE tell real compute from a rank spinning in NCCL at 100% utilisation; without them gpudx falls back to power draw."}
		if errors.Is(err, dcgm.ErrModuleNotLoaded) {
			noCap := f.restricted()
			missing, known := f.missingPkgs(dcgmProfilingPkgs(f.cudaMajor())...)
			switch {
			case known && len(missing) > 0:
				c.Detail = "profiling module not installed (DCGM's -proprietary packages)"
				c.Fix = "gpudx setup dcgm"
				c.Component = CompDCGM
				if noCap {
					c.Fix += ", and run the container with --cap-add SYS_ADMIN"
				}
			case noCap:
				c.Detail = "profiling module not loaded (no CAP_SYS_ADMIN)"
				c.Fix = "run the container with --cap-add SYS_ADMIN, or read these metrics from the host's DCGM / dcgm-exporter"
			default:
				c.Detail = "profiling module not loaded"
				c.Fix = "restart the host engine so it loads the module: " + restartEngineCmd(f)
			}
		}
		cs = append(cs, c)
	}
	return cs
}

// --- NCCL & benchmarks ------------------------------------------------------------------

func ncclChecks(f *facts) []Check {
	var cs []Check
	cs = append(cs, ncclLibCheck(f))

	inst := nccltest.Installed()
	if p, ok := inst["all_reduce"]; ok {
		others := len(inst) - 1
		d := "all_reduce_perf"
		if others > 0 {
			d += fmt.Sprintf(" + %d more", others)
		}
		if strings.Contains(p, "/") {
			d += " (" + p[:strings.LastIndex(p, "/")] + ")"
		}
		cs = append(cs, Check{Name: "nccl-tests", Level: ui.Good, Detail: d})
	} else {
		cs = append(cs, Check{Name: "nccl-tests", Level: ui.Warn, Detail: "not installed",
			Explain:   "nccl-tests measures the real GPU-to-GPU bandwidth; gpudx nccl bench / compare need it.",
			Fix:       "gpudx setup nccl-tests",
			Component: CompNCCLTests})
	}

	n := f.toolkit()
	switch {
	case n.Path == "":
		cs = append(cs, Check{Name: "CUDA toolkit", Level: ui.Info, Detail: "nvcc not found (only needed to build nccl-tests)"})
	case n.Version != "" && f.cuda() != "" && majorOf(n.Version) > majorOf(f.cuda()):
		cs = append(cs, Check{Name: "CUDA toolkit", Level: ui.Warn, Detail: fmt.Sprintf("nvcc %s needs a newer driver (it supports CUDA %s)", n.Version, f.cuda()),
			Explain: fmt.Sprintf("Binaries built with CUDA %d fail at start-up on a CUDA %d driver (\"CUDA driver version is insufficient\").", majorOf(n.Version), majorOf(f.cuda())),
			Fix:     fmt.Sprintf("use a CUDA %d toolkit, or upgrade the driver", majorOf(f.cuda()))})
	case n.Version != "" && f.cuda() != "" && versionLess(f.cuda(), n.Version):
		// CUDA minor-version compatibility: anything built with 13.x runs on a 13.0 driver.
		cs = append(cs, Check{Name: "CUDA toolkit", Level: ui.Good, Detail: fmt.Sprintf("nvcc %s (%s); runs on the driver's CUDA %s (same major version)", n.Version, n.Home, f.cuda())})
	default:
		cs = append(cs, Check{Name: "CUDA toolkit", Level: ui.Good, Detail: fmt.Sprintf("nvcc %s (%s)", n.Version, n.Home)})
	}
	return cs
}

func ncclLibCheck(f *facts) Check {
	libs := f.ncclLibs()
	if len(libs) == 0 {
		return Check{Name: "NCCL library", Level: ui.Warn, Detail: "not found (no system libnccl, no PyTorch wheel NCCL)",
			Explain: "PyTorch distributed and nccl-tests need NCCL.",
			Fix:     "pip install torch (bundles NCCL), or apt-get install libnccl2 libnccl-dev"}
	}
	var parts []string
	lvl := ui.Good
	explain := ""
	cv := f.cuda()
	for _, l := range libs {
		s := l.Source + " " + orQ(l.Version)
		if l.CUDA != "" {
			s += " (CUDA " + l.CUDA + ")"
		}
		parts = append(parts, s)
		if cv != "" && l.CUDA != "" && majorOf(l.CUDA) > majorOf(cv) {
			lvl = ui.Warn
			explain = fmt.Sprintf("The %s NCCL is built for CUDA %s but the driver supports CUDA %s: programs that load it fail with \"unhandled cuda error\". Make sure jobs and nccl-tests load the PyTorch wheel's NCCL (gpudx setup nccl-tests does).", l.Source, l.CUDA, cv)
		}
	}
	return Check{Name: "NCCL library", Level: lvl, Detail: strings.Join(parts, "; "), Explain: explain}
}

// --- Debuggability ----------------------------------------------------------------------

// recommendedEnv is the launch-time "pre-arm" set from docs/DESIGN.md and the hang report.
const recommendedEnv = `export TORCH_FR_BUFFER_SIZE=2000        # Flight Recorder ring of recent collectives
export TORCH_NCCL_DUMP_ON_TIMEOUT=1      # every rank dumps it when one rank times out
export TORCH_NCCL_DESYNC_DEBUG=1         # watchdog names the rank that fell behind
export TORCH_NCCL_DEBUG_INFO_PIPE_FILE=/tmp/nccl_trace_pipe_  # on-demand dumps
export NCCL_DEBUG=WARN                   # NCCL errors with detail (INFO shows transports)`

func debugChecks(f *facts) []Check {
	var cs []Check
	ws, unreadable, err := Workers(f.ctx)
	switch {
	case err != nil:
		cs = append(cs, Check{Name: "PyTorch jobs", Level: ui.Unknown, Detail: "cannot list processes: " + shortErr(err)})
	case len(ws) == 0:
		d := "no running PyTorch job to inspect"
		if unreadable > 0 {
			d += fmt.Sprintf(" (%d Python processes not readable: other user)", unreadable)
		}
		cs = append(cs, Check{Name: "Pre-arm settings", Level: ui.Info, Detail: d,
			Explain: "Hang diagnosis needs these set at launch; they cannot be switched on in a hung process.",
			Fix:     "add to your launcher:\n" + recommendedEnv})
	default:
		var ranks []int
		for _, w := range ws {
			if r := w.Rank(); r >= 0 {
				ranks = append(ranks, r)
			}
		}
		cs = append(cs, Check{Name: "PyTorch jobs", Level: ui.Info, Detail: fmt.Sprintf("%d worker process(es), rank %s (%s)", len(ws), ui.Ranks(ranks), ws[0].Cmd)})
		cs = append(cs, envChecks(ws)...)
	}
	cs = append(cs, pyspyCheck(f, ws))
	cs = append(cs, ptraceCheck(f))
	cs = append(cs, kernelLogCheck(f))
	return cs
}

// envValues returns the distinct values of key across workers ("" = unset).
func envValues(ws []Worker, key string) []string {
	var vals []string
	for _, w := range ws {
		v := w.Env[key]
		if !contains(vals, v) {
			vals = append(vals, v)
		}
	}
	sort.Strings(vals)
	return vals
}

func envChecks(ws []Worker) []Check {
	var cs []Check
	one := func(key string) (string, bool) { // value if all workers agree
		v := envValues(ws, key)
		if len(v) == 1 {
			return v[0], true
		}
		return strings.Join(v, "|"), false
	}

	// Flight Recorder
	fr, ok := one("TORCH_FR_BUFFER_SIZE")
	if fr == "" && ok {
		fr, ok = one("TORCH_NCCL_TRACE_BUFFER_SIZE")
	}
	switch n, err := strconv.Atoi(fr); {
	case !ok:
		cs = append(cs, Check{Name: "Flight Recorder", Level: ui.Warn, Detail: "differs between ranks: " + fr})
	case fr == "":
		cs = append(cs, Check{Name: "Flight Recorder", Level: ui.Info, Detail: "buffer size not set: PyTorch's default applies (2000 entries in recent versions, 0 = off in older ones)",
			Fix: "export TORCH_FR_BUFFER_SIZE=2000"})
	case err == nil && n > 0:
		cs = append(cs, Check{Name: "Flight Recorder", Level: ui.Good, Detail: fmt.Sprintf("on (%d entries)", n)})
	default:
		cs = append(cs, Check{Name: "Flight Recorder", Level: ui.Warn, Detail: "disabled (buffer size " + fr + ")",
			Explain: "Without the Flight Recorder a hang leaves no record of which collective each rank was in.",
			Fix:     "export TORCH_FR_BUFFER_SIZE=2000"})
	}

	switch v, ok := one("TORCH_NCCL_DUMP_ON_TIMEOUT"); {
	case ok && (v == "1" || strings.EqualFold(v, "true")):
		cs = append(cs, Check{Name: "Dump on timeout", Level: ui.Good, Detail: "TORCH_NCCL_DUMP_ON_TIMEOUT=" + v})
	case ok && v == "":
		cs = append(cs, Check{Name: "Dump on timeout", Level: ui.Warn, Detail: "TORCH_NCCL_DUMP_ON_TIMEOUT not set",
			Explain: "PyTorch's source defaults it on but its docs say off; set it so every rank dumps the Flight Recorder when one times out.",
			Fix:     "export TORCH_NCCL_DUMP_ON_TIMEOUT=1"})
	default:
		cs = append(cs, Check{Name: "Dump on timeout", Level: ui.Warn, Detail: "TORCH_NCCL_DUMP_ON_TIMEOUT=" + v,
			Fix: "export TORCH_NCCL_DUMP_ON_TIMEOUT=1"})
	}

	switch v, _ := one("TORCH_NCCL_DESYNC_DEBUG"); v {
	case "1", "true":
		cs = append(cs, Check{Name: "Desync debug", Level: ui.Good, Detail: "TORCH_NCCL_DESYNC_DEBUG=1"})
	default:
		cs = append(cs, Check{Name: "Desync debug", Level: ui.Info, Detail: "off",
			Explain: "With it the NCCL watchdog reports which rank fell behind when a collective times out.",
			Fix:     "export TORCH_NCCL_DESYNC_DEBUG=1"})
	}

	switch v, _ := one("NCCL_DEBUG"); strings.ToUpper(v) {
	case "WARN", "INFO", "TRACE":
		cs = append(cs, Check{Name: "NCCL_DEBUG", Level: ui.Good, Detail: "NCCL_DEBUG=" + v})
	case "":
		cs = append(cs, Check{Name: "NCCL_DEBUG", Level: ui.Warn, Detail: "not set",
			Explain: "NCCL errors then arrive as a bare \"unhandled system error\"; WARN costs nothing and says why (INFO also logs the transport).",
			Fix:     "export NCCL_DEBUG=WARN"})
	default:
		cs = append(cs, Check{Name: "NCCL_DEBUG", Level: ui.Info, Detail: "NCCL_DEBUG=" + v})
	}

	if v, _ := one("TORCH_NCCL_DEBUG_INFO_PIPE_FILE"); v != "" {
		cs = append(cs, Check{Name: "FR dump pipe", Level: ui.Good, Detail: "TORCH_NCCL_DEBUG_INFO_PIPE_FILE=" + v})
	}
	if v, _ := one("TORCH_NCCL_ENABLE_TIMING"); v == "1" || v == "true" {
		cs = append(cs, Check{Name: "NCCL timing", Level: ui.Warn, Detail: "TORCH_NCCL_ENABLE_TIMING=1",
			Explain: "PyTorch's source warns it can increase the chance of a watchdog hang; leave it off in production."})
	}
	return cs
}

func pyspyCheck(f *facts, ws []Worker) Check {
	if p := f.path("py-spy"); p != "" {
		return Check{Name: "py-spy", Level: ui.Good, Detail: p}
	}
	// a venv the job uses may have it without being on PATH
	for _, w := range ws {
		if v := w.Env["VIRTUAL_ENV"]; v != "" && runx.Has(v+"/bin/py-spy") {
			return Check{Name: "py-spy", Level: ui.Good, Detail: v + "/bin/py-spy (not on PATH)"}
		}
	}
	for _, l := range f.ncclLibs() {
		if l.Venv != "" && runx.Has(l.Venv+"/bin/py-spy") {
			return Check{Name: "py-spy", Level: ui.Good, Detail: l.Venv + "/bin/py-spy (not on PATH)"}
		}
	}
	return Check{Name: "py-spy", Level: ui.Warn, Detail: "not installed",
		Explain:   "py-spy dumps every rank's Python stack without stopping it: the fastest way to see where a hung job waits.",
		Fix:       "gpudx setup py-spy",
		Component: CompPySpy}
}

func ptraceCheck(f *facts) Check {
	caps, err := f.capEff()
	if err == nil && hasCap(caps, capSysPtrace) {
		return Check{Name: "ptrace", Level: ui.Good, Detail: "CAP_SYS_PTRACE: py-spy and gdb can attach to any process"}
	}
	scope := -1
	if b, err := runx.ReadFile("/proc/sys/kernel/yama/ptrace_scope"); err == nil {
		scope, _ = strconv.Atoi(strings.TrimSpace(string(b)))
	}
	noCap := "no CAP_SYS_PTRACE"
	if err != nil {
		noCap = "capabilities unknown"
	}
	switch scope {
	case -1, 0:
		return Check{Name: "ptrace", Level: ui.Good, Detail: "same-user attach allowed (ptrace_scope 0 / no Yama)"}
	case 1:
		return Check{Name: "ptrace", Level: ui.Warn, Detail: "ptrace_scope=1 and " + noCap + ": py-spy can only attach to its own children",
			Explain: "py-spy dump on a running rank fails with \"Permission denied\". Workarounds: run py-spy from the job's parent (torchrun), or arm faulthandler at launch.",
			Fix:     "start the container with --cap-add SYS_PTRACE (Kubernetes: securityContext.capabilities.add: [SYS_PTRACE])"}
	}
	return Check{Name: "ptrace", Level: ui.Bad, Detail: fmt.Sprintf("ptrace_scope=%d: attaching is restricted to admins or disabled", scope),
		Explain: "No live stack dumps of hung ranks; only faulthandler signals or Flight Recorder dumps remain.",
		Fix:     "start the container with --cap-add SYS_PTRACE (scope 2), or lower kernel.yama.ptrace_scope on the host"}
}

func kernelLogCheck(f *facts) Check {
	src, err := f.kernelLog()
	if err == nil {
		return Check{Name: "Kernel log", Level: ui.Good, Detail: "readable via " + src + ": Xid errors are visible"}
	}
	why := strings.TrimSuffix(strings.TrimPrefix(err.Error(), "kernel log not readable ("), ")")
	c := Check{Name: "Kernel log", Level: ui.Warn, Detail: "not readable: " + why,
		Explain: "Xid errors (the driver's GPU fault reports) land in the kernel log; from here they are invisible.",
		Fix:     "check on the host (dmesg | grep NVRM), or give the container CAP_SYSLOG"}
	if _, derr := f.discovery(); derr == nil {
		c.Level = ui.Info
		c.Explain = "Xid errors land in the kernel log; gpudx health and xid --scan use DCGM's last-Xid field instead."
	}
	return c
}

// --- Container & permissions ------------------------------------------------------------

func containerChecks(f *facts) []Check {
	var cs []Check
	kind := containerKind()
	if kind == "" && f.restricted() {
		kind = "container" // root without CAP_SYS_ADMIN: no VM or bare-metal root looks like that
	}
	pid1 := ""
	if b, err := runx.ReadFile("/proc/1/comm"); err == nil {
		pid1 = strings.TrimSpace(string(b))
	}
	init := "systemd"
	if !exists("/run/systemd/system") {
		init = "no systemd"
		if pid1 != "" {
			init += ", PID 1 is " + pid1
		}
	}
	if kind == "" {
		cs = append(cs, Check{Name: "Environment", Level: ui.Good, Detail: "bare metal or VM (" + init + ")"})
	} else {
		cs = append(cs, Check{Name: "Environment", Level: ui.Info, Detail: kind + " (" + init + ")"})
	}

	// Outside a container nv-hostengine runs as a root service, so this shell's
	// capabilities don't matter for profiling.
	if kind != "" {
		cs = append(cs, capSysAdminCheck(f))
	}
	cs = append(cs, memlockCheck(f))
	cs = append(cs, shmCheck(f))
	return cs
}

func capSysAdminCheck(f *facts) Check {
	caps, err := f.capEff()
	switch {
	case err != nil:
		return Check{Name: "CAP_SYS_ADMIN", Level: ui.Unknown, Detail: shortErr(err)}
	case hasCap(caps, capSysAdmin):
		return Check{Name: "CAP_SYS_ADMIN", Level: ui.Good, Detail: "present"}
	}
	return Check{Name: "CAP_SYS_ADMIN", Level: ui.Warn, Detail: "missing",
		Explain: "DCGM profiling metrics (SM and tensor-core activity) need it; everything else works without.",
		Fix:     "--cap-add SYS_ADMIN (only if you need profiling metrics inside the container)"}
}

func containerKind() string {
	switch {
	case exists("/var/run/secrets/kubernetes.io"):
		return "Kubernetes pod"
	case exists("/.dockerenv"):
		return "Docker container"
	case exists("/run/.containerenv"):
		return "Podman container"
	}
	if b, err := runx.ReadFile("/proc/1/cgroup"); err == nil {
		s := string(b)
		switch {
		case strings.Contains(s, "kubepods"):
			return "Kubernetes pod"
		case strings.Contains(s, "docker"), strings.Contains(s, "containerd"):
			return "container"
		}
	}
	return ""
}

var memlockRe = regexp.MustCompile(`(?m)^Max locked memory\s+(\S+)\s+(\S+)`)

func memlockCheck(f *facts) Check {
	b, err := runx.ReadFile("/proc/self/limits")
	if err != nil {
		return Check{Name: "Locked memory", Level: ui.Unknown, Detail: "cannot read limits: " + shortErr(err)}
	}
	m := memlockRe.FindStringSubmatch(string(b))
	if m == nil {
		return Check{Name: "Locked memory", Level: ui.Unknown, Detail: "not reported"}
	}
	if m[1] == "unlimited" {
		return Check{Name: "Locked memory", Level: ui.Good, Detail: "ulimit -l unlimited"}
	}
	n, _ := strconv.ParseFloat(m[1], 64)
	d := "ulimit -l " + ui.Bytes(n)
	if len(f.rdma()) == 0 {
		return Check{Name: "Locked memory", Level: ui.Info, Detail: d + " (only matters for RDMA, none here)"}
	}
	return Check{Name: "Locked memory", Level: ui.Warn, Detail: d,
		Explain: "InfiniBand/RoCE pins memory; a low limit makes NCCL fail to register buffers or fall back to sockets.",
		Fix:     "docker run --ulimit memlock=-1, or set memlock unlimited in /etc/security/limits.conf"}
}

func shmCheck(f *facts) Check {
	res, err := runx.Run(f.ctx, "df", "-h", "/dev/shm")
	if err != nil && res.Stdout == "" {
		return Check{Name: "/dev/shm", Level: ui.Unknown, Detail: "cannot read size: " + shortErr(err)}
	}
	size := int64(-1)
	for _, l := range strings.Split(res.Stdout, "\n")[1:] {
		fs := strings.Fields(l)
		if len(fs) >= 2 {
			size = parseHuman(fs[1])
			break
		}
	}
	switch {
	case size < 0:
		return Check{Name: "/dev/shm", Level: ui.Unknown, Detail: "size not reported"}
	case size < 1<<30:
		return Check{Name: "/dev/shm", Level: ui.Bad, Detail: ui.Bytes(float64(size)),
			Explain: "NCCL's shared-memory transport and PyTorch DataLoader workers need far more; jobs die with \"No space left on device\" or bus errors (Docker's default is 64 MiB).",
			Fix:     "docker run --shm-size=16g (or --ipc=host); Kubernetes: an emptyDir with medium: Memory mounted at /dev/shm"}
	case size < 8<<30:
		return Check{Name: "/dev/shm", Level: ui.Warn, Detail: ui.Bytes(float64(size)),
			Explain: "Enough for NCCL, but DataLoader workers with large batches can run out.",
			Fix:     "docker run --shm-size=16g"}
	}
	return Check{Name: "/dev/shm", Level: ui.Good, Detail: ui.Bytes(float64(size))}
}

// parseHuman parses df -h sizes: "251G", "64M", "1.5T", "0".
func parseHuman(s string) int64 {
	s = strings.TrimSpace(s)
	if s == "" {
		return -1
	}
	mult := float64(1)
	switch s[len(s)-1] {
	case 'K', 'k':
		mult = 1 << 10
	case 'M':
		mult = 1 << 20
	case 'G':
		mult = 1 << 30
	case 'T':
		mult = 1 << 40
	}
	if mult > 1 {
		s = s[:len(s)-1]
	}
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return -1
	}
	return int64(v * mult)
}

// --- Network ----------------------------------------------------------------------------

func networkChecks(f *facts) []Check {
	devs := f.rdma()
	if len(devs) == 0 {
		return []Check{{Name: "RDMA devices", Level: ui.Info, Detail: "none (no InfiniBand/RoCE): multi-node NCCL would use TCP sockets; fine on one node"}}
	}
	var cs []Check
	var up, down []string
	for _, d := range devs {
		base := "/sys/class/infiniband/" + d + "/ports/1/"
		state := readTrim(base + "state")
		layer := readTrim(base + "link_layer")
		rate := readTrim(base + "rate")
		desc := d
		if layer == "Ethernet" {
			desc += " RoCE"
		}
		if rate != "" {
			desc += " " + strings.Fields(rate)[0] + "Gb/s"
		}
		if strings.Contains(state, "ACTIVE") {
			up = append(up, desc)
		} else {
			down = append(down, d+" ("+orQ(state)+")")
		}
	}
	if len(down) == 0 {
		cs = append(cs, Check{Name: "RDMA devices", Level: ui.Good, Detail: strings.Join(up, ", ")})
	} else {
		cs = append(cs, Check{Name: "RDMA devices", Level: ui.Warn, Detail: fmt.Sprintf("%d active, down: %s", len(up), strings.Join(down, ", ")),
			Explain: "NCCL skips ports that are down; multi-node jobs lose bandwidth or fall back to TCP.",
			Fix:     "ibstat on the host; check cables and the subnet manager"})
	}
	if b, err := runx.ReadFile("/proc/modules"); err == nil {
		if strings.Contains(string(b), "nvidia_peermem") {
			cs = append(cs, Check{Name: "GPUDirect RDMA", Level: ui.Good, Detail: "nvidia_peermem loaded"})
		} else {
			cs = append(cs, Check{Name: "GPUDirect RDMA", Level: ui.Warn, Detail: "nvidia_peermem not loaded",
				Explain: "Without GPUDirect RDMA (nvidia_peermem or dma-buf) NCCL stages every network transfer through host memory.",
				Fix:     "on the host: modprobe nvidia-peermem"})
		}
	}
	if f.has("ibstat") {
		if res, err := runx.Run(f.ctx, "ibstat"); err == nil {
			active := strings.Count(res.Stdout, "State: Active")
			cs = append(cs, Check{Name: "ibstat", Level: ui.Info, Detail: fmt.Sprintf("%d port(s) Active", active)})
		}
	}
	return cs
}

func readTrim(path string) string {
	b, err := runx.ReadFile(path)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

// --- helpers ----------------------------------------------------------------------------

func shortErr(err error) string {
	if err == nil {
		return ""
	}
	s := err.Error()
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		s = s[:i]
	}
	if len(s) > 120 {
		s = s[:119] + "…"
	}
	return s
}

func contains(ss []string, s string) bool {
	for _, x := range ss {
		if x == s {
			return true
		}
	}
	return false
}

func orQ(s string) string {
	if s == "" {
		return "?"
	}
	return s
}

// cudaMajor is the driver's CUDA major version ("13"), or "12" when unknown.
func (f *facts) cudaMajor() string {
	if cv := f.cuda(); cv != "" {
		return strings.SplitN(cv, ".", 2)[0]
	}
	return "12"
}

// dcgmProfilingPkgs are DCGM 4's packages for the profiling module (SM / tensor activity).
// They are separate from -core and -cuda<N>, and only come with --install-recommends.
func dcgmProfilingPkgs(major string) []string {
	return []string{"datacenter-gpu-manager-4-proprietary", "datacenter-gpu-manager-4-proprietary-cuda" + major}
}

// missingPkgs asks dpkg or rpm which of pkgs are not installed. known is false when there
// is no package manager to ask.
func (f *facts) missingPkgs(pkgs ...string) (missing []string, known bool) {
	ok := map[string]bool{}
	// dpkg-query exits 1 when a package is unknown but still prints the known ones.
	if res, err := runx.Run(f.ctx, "dpkg-query", append([]string{"-W", "-f=${Package} ${Status}\n"}, pkgs...)...); !errors.Is(err, runx.ErrNotFound) {
		known = true
		for _, l := range strings.Split(res.Stdout, "\n") {
			if name, st, _ := strings.Cut(strings.TrimSpace(l), " "); st == "install ok installed" {
				ok[strings.SplitN(name, ":", 2)[0]] = true
			}
		}
	} else if res, err := runx.Run(f.ctx, "rpm", append([]string{"-q", "--qf", "%{NAME}\n"}, pkgs...)...); !errors.Is(err, runx.ErrNotFound) {
		known = true // "package X is not installed" for the others
		for _, l := range strings.Split(res.Stdout, "\n") {
			ok[strings.TrimSpace(l)] = true
		}
	}
	if !known {
		return nil, false
	}
	for _, p := range pkgs {
		if !ok[p] {
			missing = append(missing, p)
		}
	}
	return missing, true
}

// restartEngineCmd restarts nv-hostengine the way it was most likely started.
func restartEngineCmd(f *facts) string {
	switch {
	case exists("/run/systemd/system"):
		return "systemctl restart nvidia-dcgm"
	case f.has("supervisorctl") && exists("/etc/supervisor/conf.d/nv-hostengine.conf"):
		return "supervisorctl restart nv-hostengine"
	}
	engine := f.path("nv-hostengine")
	if engine == "" {
		engine = "/usr/bin/nv-hostengine"
	}
	return engine + " --term; " + engine + " -b 127.0.0.1"
}

func majorOf(v string) int {
	n, _ := strconv.Atoi(strings.SplitN(v, ".", 2)[0])
	return n
}

// versionLess compares dotted versions numerically: "12.8" < "13.0".
func versionLess(a, b string) bool {
	pa, pb := strings.Split(a, "."), strings.Split(b, ".")
	for i := 0; i < len(pa) || i < len(pb); i++ {
		var x, y int
		if i < len(pa) {
			x, _ = strconv.Atoi(pa[i])
		}
		if i < len(pb) {
			y, _ = strconv.Atoi(pb[i])
		}
		if x != y {
			return x < y
		}
	}
	return false
}
