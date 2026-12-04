package nccltest

import (
	"context"
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"github.com/jadechip/gpudx/internal/health"
	"github.com/jadechip/gpudx/internal/ui"
)

// Expectation is what the GPUs' interconnect can carry per direction, per GPU: the ceiling
// for nccl-tests' bus bandwidth.
type Expectation struct {
	Fabric  string  `json:"fabric"`    // "NVLink", "PCIe" or "unknown"
	LimitGB float64 `json:"limit_gbs"` // theoretical per-direction bandwidth
	Desc    string  `json:"desc"`      // "12 NVLinks × 25 GB/s"
}

// PCIeLaneGBs is the usable per-lane, per-direction bandwidth of each PCIe generation.
var PCIeLaneGBs = map[int64]float64{1: 0.25, 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938, 6: 7.563}

var topoNV = regexp.MustCompile(`^NV(\d+)$`)

// ParseTopo parses `nvidia-smi topo -m` into the GPU-to-GPU connection matrix:
// conn[i][j] = "NV12", "SYS", "PHB", ...
func ParseTopo(out string) map[int]map[int]string {
	conn := map[int]map[int]string{}
	var cols []int
	for _, raw := range strings.Split(out, "\n") {
		line := stripANSI(raw)
		f := strings.Fields(line)
		if len(f) == 0 {
			continue
		}
		if cols == nil && strings.HasPrefix(f[0], "GPU") && len(f) > 1 && strings.HasPrefix(f[1], "GPU") {
			for _, h := range f {
				if n, err := strconv.Atoi(strings.TrimPrefix(h, "GPU")); err == nil && strings.HasPrefix(h, "GPU") {
					cols = append(cols, n)
				} else {
					break
				}
			}
			continue
		}
		if cols == nil || !strings.HasPrefix(f[0], "GPU") {
			continue
		}
		i, err := strconv.Atoi(strings.TrimPrefix(f[0], "GPU"))
		if err != nil || len(f) < len(cols)+1 {
			continue
		}
		conn[i] = map[int]string{}
		for k, j := range cols {
			conn[i][j] = f[k+1]
		}
	}
	return conn
}

var ansi = regexp.MustCompile(`\x1b\[[0-9;]*m`)

func stripANSI(s string) string { return ansi.ReplaceAllString(s, "") }

// AllNVLink reports whether every pair of the first n GPUs is joined by NVLink.
func AllNVLink(conn map[int]map[int]string, n int) bool {
	if len(conn) == 0 {
		return false
	}
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			if i == j {
				continue
			}
			if !topoNV.MatchString(conn[i][j]) {
				return false
			}
		}
	}
	return true
}

// ExpectFrom computes the expectation for the first n GPUs from link state, topology and
// PCIe rows (each may be empty).
func ExpectFrom(links []health.GPULinks, conn map[int]map[int]string, rows []health.Row, n int) Expectation {
	if n < 1 {
		n = 1
	}
	nvl := len(conn) == 0 || AllNVLink(conn, n) // no topo: trust nvlink -s alone
	if nvl && health.HasNVLink(links) {
		best := -1.0
		var bl health.GPULinks
		for _, l := range links {
			if l.GPU >= n {
				continue
			}
			if bw := l.Bandwidth(); best < 0 || bw < best {
				best, bl = bw, l
			}
		}
		if best > 0 {
			per := 0.0
			for _, x := range bl.Links {
				if x.Active {
					per = x.SpeedGBs
					break
				}
			}
			return Expectation{Fabric: "NVLink", LimitGB: best,
				Desc: fmt.Sprintf("%d NVLinks × %s GB/s = %s GB/s per direction", bl.ActiveCount(), trimF(per), trimF(best))}
		}
	}
	// PCIe: the slowest GPU's max link
	best := -1.0
	var gen, width int64
	for _, r := range rows {
		idx, _ := r.Int("index")
		if int(idx) >= n {
			continue
		}
		g, ok1 := r.Int("pcie.link.gen.max")
		w, ok2 := r.Int("pcie.link.width.max")
		if !ok1 || !ok2 {
			continue
		}
		if c, ok := r.Int("pcie.link.width.current"); ok && c > 0 && c < w {
			w = c // a link trained narrower than max stays narrow under load
		}
		bw := PCIeLaneGBs[g] * float64(w)
		if bw > 0 && (best < 0 || bw < best) {
			best, gen, width = bw, g, w
		}
	}
	if best > 0 {
		return Expectation{Fabric: "PCIe", LimitGB: best, Desc: fmt.Sprintf("PCIe Gen%d x%d ≈ %s GB/s per direction", gen, width, trimF(best))}
	}
	return Expectation{Fabric: "unknown", Desc: "topology unknown"}
}

// Expect reads the node's topology for the first n GPUs.
func Expect(ctx context.Context, n int) Expectation {
	links, _ := health.NVLinks(ctx)
	var conn map[int]map[int]string
	if res, err := runxRun(ctx, "nvidia-smi", "topo", "-m"); err == nil {
		conn = ParseTopo(res)
	}
	rows, _, _ := health.QueryGPU(ctx, "index", "pcie.link.gen.max", "pcie.link.width.max", "pcie.link.width.current")
	return ExpectFrom(links, conn, rows, n)
}

func trimF(f float64) string {
	s := strconv.FormatFloat(f, 'f', 1, 64)
	return strings.TrimSuffix(s, ".0")
}

// Verdict is the judgement of one run.
type Verdict struct {
	Level ui.Level `json:"-"`
	Word  string   `json:"level"`
	// Kind is what the verdict is about: "failed", "wrong" (corrupted results), "fallback"
	// (NVLink not used), "ratio" (bandwidth vs the reference: a preliminary rule of thumb)
	// or "unknown" (no reference).
	Kind    string  `json:"kind"`
	Summary string  `json:"summary"`
	Explain string  `json:"explain,omitempty"`
	Ratio   float64 `json:"ratio,omitempty"` // peak busbw / limit
}

// Hard reports whether the verdict is a fact (failed run, wrong results, NVLink unused)
// rather than the preliminary bandwidth comparison.
func (v Verdict) Hard() bool { return v.Kind == "failed" || v.Kind == "wrong" || v.Kind == "fallback" }

// Judge compares a run against the expectation. explicitEnv says the user changed NCCL
// settings on purpose (then a non-NVLink transport is not a fault).
func Judge(r *Result, e Expectation, explicitEnv bool) Verdict {
	v := judge(r, e, explicitEnv)
	v.Word = v.Level.String()
	return v
}

func judge(r *Result, e Expectation, explicitEnv bool) Verdict {
	if len(r.Rows) == 0 {
		msg := "no results"
		if len(r.Errors) > 0 {
			msg = r.Errors[0]
		}
		return Verdict{Level: ui.Bad, Kind: "failed", Summary: "benchmark failed: " + msg, Explain: errorHint(r)}
	}
	if r.Wrong > 0 {
		return Verdict{Level: ui.Bad, Kind: "wrong", Summary: fmt.Sprintf("%d wrong results: data was corrupted in flight", r.Wrong),
			Explain: "nccl-tests checks every result. Wrong values point at a bad GPU, NVLink or memory: run gpudx health."}
	}
	peak := fmt.Sprintf("peak busbw %s GB/s at %s", trimF(r.PeakBusBW), HumanSize(r.PeakSize))
	t := r.MainTransport()
	if e.Fabric == "NVLink" && t.Class != "" && t.Class != "P2P" && t.Class != "NVLS" {
		if explicitEnv {
			return Verdict{Level: ui.Info, Kind: "fallback", Summary: fmt.Sprintf("%s via %s (NVLink deliberately not used)", peak, t.Name)}
		}
		return Verdict{Level: ui.Bad, Kind: "fallback", Summary: fmt.Sprintf("%s: NCCL is NOT using NVLink (transport %s)", peak, t.Name),
			Explain: "The GPUs have NVLink, but NCCL fell back to " + Describe(t, true) + ". Look for NCCL_P2P_DISABLE / NCCL_SHM_DISABLE / NCCL_P2P_LEVEL in the environment, or a container without IPC between processes."}
	}
	if e.LimitGB <= 0 {
		return Verdict{Level: ui.Info, Kind: "unknown", Summary: peak + " (topology unknown, so no target to compare with)"}
	}
	ratio := r.PeakBusBW / e.LimitGB
	pct := fmt.Sprintf("%.0f%% of the %s GB/s %s limit", ratio*100, trimF(e.LimitGB), e.Fabric)
	good, warn := 0.6, 0.3
	small := r.PeakSize < 512<<20 && len(r.Rows) > 0 && r.Rows[len(r.Rows)-1].Size < 512<<20
	if small {
		good = 0.5 // small messages never reach peak
	}
	if e.Fabric == "PCIe" {
		good, warn = 0.5, 0.25
	}
	v := Verdict{Ratio: ratio, Kind: "ratio"}
	switch {
	case ratio >= good:
		v.Level, v.Summary = ui.Good, peak+", "+pct
	case ratio >= warn:
		v.Level, v.Summary = ui.Warn, peak+", only "+pct
		v.Explain = "Below what this interconnect usually reaches."
	default:
		v.Level, v.Summary = ui.Bad, peak+", just "+pct
		v.Explain = "Far below the interconnect's capacity: check gpudx health (NVLink down? PCIe downgraded?) and other jobs sharing the GPUs."
	}
	if small {
		v.Explain = strings.TrimSpace(v.Explain + " The largest message was " + HumanSize(r.Rows[len(r.Rows)-1].Size) + "; peak needs ~1 GiB (--max 1G).")
	}
	return v
}

func errorHint(r *Result) string {
	all := strings.ToLower(strings.Join(r.Errors, " "))
	switch {
	case strings.Contains(all, "unhandled cuda error"):
		return "Often an NCCL built for a newer CUDA than the driver supports (e.g. a system libnccl for CUDA 13 on a 12.x driver). gpudx doctor shows the NCCL versions on this node; build nccl-tests against PyTorch's NCCL with gpudx setup nccl-tests."
	case strings.Contains(all, "invalid number of gpus"), strings.Contains(all, "no cuda-capable"):
		return "Fewer GPUs are visible than requested: check CUDA_VISIBLE_DEVICES and --gpus."
	case strings.Contains(all, "unhandled system error"):
		return "NCCL could not set up a transport (shared memory too small? /dev/shm, ulimit -l). Rerun with -v and look at the NCCL WARN lines."
	}
	return ""
}
