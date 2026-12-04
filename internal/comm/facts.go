// Package comm answers "why is GPU communication slower than expected? Is it PCIe,
// NVLink, NCCL or the network?" with small probes (topology, links, P2P, NCCL settings,
// a benchmark) and experiments that pin down the cause. Each probe returns a
// *report.Section, so `gpudx report` can compose them; Investigate runs them all.
package comm

import (
	"context"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"

	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/smi"
)

// facts gathers what the probes need, each source once (probes share one facts value in
// Investigate, so nvidia-smi runs once per source).
type facts struct {
	ctx context.Context

	topoOnce sync.Once
	topo     *smi.Topology
	topoErr  error

	nodeOnce sync.Once
	node     *smi.Node
	nodeErr  error

	nvOnce sync.Once
	nv     []smi.NVLinkGPU
	nvErr  error

	p2pOnce      sync.Once
	p2pR, p2pW   *smi.P2PMatrix
	p2pErr       error
	envOnce      sync.Once
	env          map[string]string // NCCL_* (and HOME) of this shell
	nicOnce      sync.Once
	rdma         []RDMADevice
	rdmaErr      error // /sys/class/infiniband not listable (absent, or no fixture)
	ifaces       []string
	peermem      *bool
	ncclLibsOnce sync.Once
	ncclLibs     []string
}

func newFacts(ctx context.Context) *facts { return &facts{ctx: ctx} }

// prefetch collects the static sources in parallel.
func (f *facts) prefetch() {
	var wg sync.WaitGroup
	for _, fn := range []func(){
		func() { f.topology() },
		func() { f.snapshot() },
		func() { f.nvlinks() },
		func() { f.p2p() },
		func() { f.network() },
	} {
		wg.Add(1)
		go func(fn func()) { defer wg.Done(); fn() }(fn)
	}
	wg.Wait()
}

func (f *facts) topology() (*smi.Topology, error) {
	f.topoOnce.Do(func() { f.topo, f.topoErr = smi.Topo(f.ctx) })
	return f.topo, f.topoErr
}

func (f *facts) snapshot() (*smi.Node, error) {
	f.nodeOnce.Do(func() { f.node, f.nodeErr = smi.Snapshot(f.ctx) })
	return f.node, f.nodeErr
}

func (f *facts) nvlinks() ([]smi.NVLinkGPU, error) {
	f.nvOnce.Do(func() { f.nv, f.nvErr = smi.NVLinks(f.ctx) })
	return f.nv, f.nvErr
}

func (f *facts) p2p() (r, w *smi.P2PMatrix, err error) {
	f.p2pOnce.Do(func() {
		f.p2pR, f.p2pErr = smi.P2P(f.ctx, "r")
		if f.p2pErr == nil {
			f.p2pW, _ = smi.P2P(f.ctx, "w")
		}
	})
	return f.p2pR, f.p2pW, f.p2pErr
}

// gpus returns the GPUs from the snapshot (nil when nvidia-smi failed).
func (f *facts) gpus() []smi.GPU {
	if n, err := f.snapshot(); err == nil {
		return n.GPUs
	}
	return nil
}

// --- environment ------------------------------------------------------------------------

// envFixture is where the shell's NCCL_* settings are recorded (runx records commands
// and files, not the environment).
const envFixture = "gpudx-env-nccl"

var secretKey = regexp.MustCompile(`(?i)token|key|secret|passw`)

// shellEnv returns this shell's NCCL_* variables plus HOME: live from os.Environ (and
// recorded with GPUDX_RECORD), or from the fixture when replaying.
func (f *facts) shellEnv() map[string]string {
	f.envOnce.Do(func() {
		f.env = map[string]string{}
		if dir := os.Getenv("GPUDX_FIXTURES"); dir != "" {
			b, _ := os.ReadFile(filepath.Join(dir, "files", envFixture))
			for _, l := range strings.Split(string(b), "\n") {
				if k, v, ok := strings.Cut(strings.TrimSpace(l), "="); ok {
					f.env[k] = v
				}
			}
			return
		}
		for _, kv := range os.Environ() {
			k, v, _ := strings.Cut(kv, "=")
			if strings.HasPrefix(k, "NCCL_") || k == "HOME" {
				if secretKey.MatchString(k) {
					v = "<redacted>"
				}
				f.env[k] = v
			}
		}
		if dir := os.Getenv("GPUDX_RECORD"); dir != "" {
			var lines []string
			for k, v := range f.env {
				lines = append(lines, k+"="+v)
			}
			sort.Strings(lines)
			_ = os.MkdirAll(filepath.Join(dir, "files"), 0o755)
			_ = os.WriteFile(filepath.Join(dir, "files", envFixture), []byte(strings.Join(lines, "\n")+"\n"), 0o644)
		}
	})
	return f.env
}

// --- directory listings -----------------------------------------------------------------

var unsafeChars = regexp.MustCompile(`[^A-Za-z0-9._=,+-]+`)

// listDir returns the names in a directory, sorted, following runx's record/replay
// conventions (<fixtures>/files/<path>.ls, the same format gpudx doctor uses).
func listDir(path string) ([]string, error) {
	name := unsafeChars.ReplaceAllString(strings.TrimPrefix(path, "/"), "-") + ".ls"
	if dir := os.Getenv("GPUDX_FIXTURES"); dir != "" {
		b, err := os.ReadFile(filepath.Join(dir, "files", name))
		if err != nil {
			return nil, err
		}
		var out []string
		for _, l := range strings.Split(string(b), "\n") {
			if l = strings.TrimSpace(l); l != "" {
				out = append(out, l)
			}
		}
		return out, nil
	}
	ents, err := os.ReadDir(path)
	if err != nil {
		return nil, err
	}
	var out []string
	for _, e := range ents {
		out = append(out, e.Name())
	}
	sort.Strings(out)
	if dir := os.Getenv("GPUDX_RECORD"); dir != "" {
		_ = os.MkdirAll(filepath.Join(dir, "files"), 0o755)
		_ = os.WriteFile(filepath.Join(dir, "files", name), []byte(strings.Join(out, "\n")+"\n"), 0o644)
	}
	return out, nil
}

func readTrim(path string) string {
	b, err := runx.ReadFile(path)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

// --- network ----------------------------------------------------------------------------

// RDMADevice is one InfiniBand/RoCE device from /sys/class/infiniband (port 1).
type RDMADevice struct {
	Name      string `json:"name"`
	State     string `json:"state,omitempty"`      // "4: ACTIVE"
	Rate      string `json:"rate,omitempty"`       // "200 Gb/sec (4X HDR)"
	LinkLayer string `json:"link_layer,omitempty"` // InfiniBand / Ethernet (RoCE)
}

// Active reports whether port 1 is up.
func (d RDMADevice) Active() bool { return strings.Contains(strings.ToUpper(d.State), "ACTIVE") }

func (f *facts) network() ([]RDMADevice, []string) {
	f.nicOnce.Do(func() {
		devs, err := listDir("/sys/class/infiniband")
		f.rdmaErr = err
		for _, d := range devs {
			base := "/sys/class/infiniband/" + d + "/ports/1/"
			f.rdma = append(f.rdma, RDMADevice{Name: d, State: readTrim(base + "state"),
				Rate: readTrim(base + "rate"), LinkLayer: readTrim(base + "link_layer")})
		}
		ifs, _ := listDir("/sys/class/net")
		for _, i := range ifs {
			if i == "lo" || strings.HasPrefix(i, "veth") || strings.HasPrefix(i, "docker") || strings.HasPrefix(i, "cali") || strings.HasPrefix(i, "flannel") || strings.HasPrefix(i, "cni") {
				continue
			}
			f.ifaces = append(f.ifaces, i)
		}
		if len(f.rdma) > 0 {
			if b, err := runx.ReadFile("/proc/modules"); err == nil {
				ok := strings.Contains(string(b), "nvidia_peermem")
				f.peermem = &ok
			}
		}
	})
	return f.rdma, f.ifaces
}

// --- installed NCCL ---------------------------------------------------------------------

// wheelGlobs are where pip/uv put the nvidia-nccl-cuXX wheel PyTorch depends on (the same
// list gpudx doctor checks, so both replay from one fixture).
var wheelGlobs = []string{
	"/venv/*/lib/python3*/site-packages/nvidia_nccl_cu*.dist-info",
	"/opt/conda/lib/python3*/site-packages/nvidia_nccl_cu*.dist-info",
	"/opt/conda/envs/*/lib/python3*/site-packages/nvidia_nccl_cu*.dist-info",
	"/usr/local/lib/python3*/dist-packages/nvidia_nccl_cu*.dist-info",
	"/usr/lib/python3/dist-packages/nvidia_nccl_cu*.dist-info",
	"/root/.venv/lib/python3*/site-packages/nvidia_nccl_cu*.dist-info",
}

var distInfoRe = regexp.MustCompile(`nvidia_nccl_cu(\d+)-([0-9][0-9.]*)\.dist-info$`)

// installedNCCL lists PyTorch-wheel NCCL versions ("2.30.7 (PyTorch wheel, /venv/lab)").
func (f *facts) installedNCCL() []string {
	f.ncclLibsOnce.Do(func() {
		res, _ := runx.Run(f.ctx, "sh", "-c", "ls -d "+strings.Join(wheelGlobs, " ")+" 2>/dev/null; true")
		for _, p := range strings.Split(res.Stdout, "\n") {
			m := distInfoRe.FindStringSubmatch(strings.TrimSpace(p))
			if m == nil {
				continue
			}
			where := filepath.Dir(strings.TrimSpace(p))
			if i := strings.Index(where, "/lib/python"); i > 0 {
				where = where[:i]
			}
			f.ncclLibs = append(f.ncclLibs, m[2]+" (PyTorch wheel, "+where+")")
		}
	})
	return f.ncclLibs
}
