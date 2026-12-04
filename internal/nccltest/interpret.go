package nccltest

import (
	"context"
	"fmt"
	"strings"

	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/smi"
)

// ExpectFor works out the reference bandwidth for the first n GPUs from nvidia-smi data:
// the per-direction bandwidth of the bottleneck link. When every pair is joined by NVLink
// that is the smallest NV# bond × the link speed; otherwise it is the slowest GPU's PCIe
// link (max generation × lanes; a link trained narrower than its max stays narrow under
// load, so the current width counts). Any input may be nil.
func ExpectFor(t *smi.Topology, gpus []smi.GPU, links []smi.NVLinkGPU, n int) Expectation {
	if n < 1 {
		n = 1
	}
	if n > 1 && t != nil {
		minNV, allNV := 0, true
		for i := 0; i < n && allNV; i++ {
			for j := i + 1; j < n; j++ {
				k, c := smi.ConnKind(t.Conn(fmt.Sprintf("GPU%d", i), fmt.Sprintf("GPU%d", j)))
				if k != "NV" {
					allNV = false
					break
				}
				if minNV == 0 || c < minNV {
					minNV = c
				}
			}
		}
		if allNV && minNV > 0 {
			speed := 0.0
			for _, g := range links {
				if g.Index >= n {
					continue
				}
				// links that are down shrink the bond: the slowest GPU sets the pace
				if a, total := g.ActiveLinks(); total > 0 && a > 0 && a < minNV {
					minNV = a
				}
				for _, l := range g.Links {
					if l.Active && l.SpeedGBs.OK() && (speed == 0 || l.SpeedGBs.F() < speed) {
						speed = l.SpeedGBs.F()
					}
				}
			}
			if speed > 0 {
				bw := float64(minNV) * speed
				return Expectation{Fabric: "NVLink", LimitGB: bw,
					Desc: fmt.Sprintf("NVLink %d links × %s GB/s, per direction", minNV, trimF(speed))}
			}
			return Expectation{Fabric: "NVLink", Desc: fmt.Sprintf("NVLink NV%d (link speed not reported)", minNV)}
		}
	}
	best := -1.0
	var gen, width int
	for _, g := range gpus {
		if g.Index >= n {
			continue
		}
		gm, wm := g.PCIe.MaxGen, g.PCIe.MaxWidth
		if !gm.OK() {
			gm = g.PCIe.Gen
		}
		if !wm.OK() {
			wm = g.PCIe.Width
		}
		if !gm.OK() || !wm.OK() {
			continue
		}
		w := wm.F()
		if c := g.PCIe.Width; c.OK() && c.F() > 0 && c.F() < w {
			w = c.F()
		}
		bw := PCIeLaneGBs[int64(gm.F())] * w
		if bw > 0 && (best < 0 || bw < best) {
			best, gen, width = bw, int(gm.F()), int(w)
		}
	}
	if best > 0 {
		return Expectation{Fabric: "PCIe", LimitGB: best, Desc: fmt.Sprintf("PCIe Gen%d x%d, per direction", gen, width)}
	}
	return Expectation{Fabric: "unknown", Desc: "topology unknown"}
}

// ExpectSMI reads topology, PCIe and NVLink state with nvidia-smi and calls ExpectFor.
func ExpectSMI(ctx context.Context, n int) Expectation {
	t, _ := smi.Topo(ctx)
	var gpus []smi.GPU
	if node, err := smi.Snapshot(ctx); err == nil {
		gpus = node.GPUs
	}
	links, _ := smi.NVLinkStatus(ctx)
	return ExpectFor(t, gpus, links, n)
}

// BusBWFactor is nccl-tests' busbw/algbw ratio for an op on n ranks.
func BusBWFactor(op string, n int) (float64, string) {
	if n < 1 {
		n = 1
	}
	f := float64(n)
	switch strings.TrimSuffix(op, "_perf") {
	case "all_reduce":
		return 2 * (f - 1) / f, "2(n−1)/n"
	case "all_gather", "reduce_scatter", "alltoall":
		return (f - 1) / f, "(n−1)/n"
	}
	return 1, "1"
}

// AlgBusLine explains algbw vs busbw in one line.
func AlgBusLine(op string, n int) string {
	_, expr := BusBWFactor(op, n)
	return fmt.Sprintf("algbw = message size ÷ time; busbw = algbw × %s for %s on %d GPUs, so it can be compared with a link's speed", expr, op, n)
}

// Thresholds of busbw/reference for the preliminary verdict.
func thresholds(fabric string) (good, low float64) {
	if fabric == "PCIe" {
		return 0.5, 0.25
	}
	return 0.6, 0.3
}

// Interpret is the preliminary comparison of a run's peak busbw with the reference link.
// It is a rule of thumb, never a proof, and is marked Preliminary.
func Interpret(r *Result, e Expectation) report.Finding {
	f := report.Finding{Area: "nccl", Preliminary: true}
	if r == nil || len(r.Rows) == 0 {
		f.Severity, f.Title = report.Info, "No bandwidth measured"
		return f
	}
	src := r.Command
	if len(r.Env) > 0 && !strings.HasPrefix(src, "env ") {
		src = strings.Join(r.Env, " ") + " " + src
	}
	obs := fmt.Sprintf("Observed %s GB/s bus bandwidth (%s, %s)", trimF(r.PeakBusBW), r.Op, HumanSize(r.PeakSize))
	ev := report.Evidence{Source: src, Measured: fmt.Sprintf("peak busbw %s GB/s at %s", trimF(r.PeakBusBW), HumanSize(r.PeakSize))}
	f.Detail = "NCCL's algbw/busbw and raw link bandwidth aren't directly interchangeable; ring all-reduce busbw approaches ~75–85% of the slowest link.\n" + AlgBusLine(r.Op, r.GPUs)
	if e.LimitGB <= 0 {
		f.Severity = report.Info
		f.Title = obs + "; no reference: " + e.Desc
		f.Evidence = []report.Evidence{ev}
		return f
	}
	ratio := r.PeakBusBW / e.LimitGB
	ref := fmt.Sprintf("reference ≈%s GB/s (%s)", trimF(e.LimitGB), e.Desc)
	ev.Expected = fmt.Sprintf("≈%s GB/s (%s)", trimF(e.LimitGB), e.Desc)
	good, low := thresholds(e.Fabric)
	var verdict string
	switch {
	case ratio >= good:
		f.Severity, verdict = report.OK, "in line with this link"
	case ratio >= low:
		f.Severity, verdict = report.Info, "below what this link usually reaches"
	default:
		f.Severity, verdict = report.Warn, "warrants investigation"
	}
	f.Title = fmt.Sprintf("%s; %s; %.0f%% of reference — %s", obs, ref, ratio*100, verdict)
	ev.Note = fmt.Sprintf("%.0f%% of reference", ratio*100)
	f.Evidence = []report.Evidence{ev}
	if last := r.Rows[len(r.Rows)-1].Size; last < 256<<20 {
		f.Detail += fmt.Sprintf("\nThe largest message was %s; bus bandwidth usually peaks at ≥256 MiB (raise --max).", HumanSize(last))
	}
	return f
}

// PathMeaning explains an NCCL topology path type in plain words.
func PathMeaning(t string) string {
	switch strings.ToUpper(t) {
	case "LOC":
		return "the same device"
	case "NVL":
		return "NVLink"
	case "NVB":
		return "NVLink through another GPU"
	case "C2C":
		return "chip-to-chip link"
	case "PIX":
		return "one PCIe switch"
	case "PXB":
		return "several PCIe switches, no CPU"
	case "PXN":
		return "through a GPU on the NIC's PCIe switch"
	case "P2C":
		return "PCIe to the CPU and C2C"
	case "PHB":
		return "through the CPU's PCIe host bridge"
	case "SYS":
		return "across CPU sockets"
	case "NET":
		return "the network"
	}
	return t
}

// LogEvidence turns what NCCL logged about its decisions into evidence lines.
func LogEvidence(r *Result) []report.Evidence {
	if r == nil {
		return nil
	}
	src := "NCCL_DEBUG=INFO log of " + r.Command
	var out []report.Evidence
	l := r.Log
	if l.P2PCheck != "" {
		e := report.Evidence{Source: src, Measured: "Check P2P Type " + l.P2PCheck}
		p2p := r.MainTransport().Class == "P2P"
		switch {
		case l.AllDirectP2P != nil && !*l.AllDirectP2P && l.AllCudaP2P != nil && *l.AllCudaP2P:
			e.Note = "CUDA allows P2P between every pair, but NCCL decided not to use direct P2P between all of them"
		case l.AllDirectP2P != nil && *l.AllDirectP2P && p2p:
			e.Note = "NCCL uses direct P2P between every pair"
		case l.AllCudaP2P != nil && !*l.AllCudaP2P:
			e.Note = "CUDA does not allow P2P between every pair"
		}
		out = append(out, e)
	}
	if l.GraphType != "" {
		intra, _, _ := strings.Cut(l.GraphType, "/")
		out = append(out, report.Evidence{Source: src, Measured: "graph search: type " + l.GraphType,
			Note: "NCCL's topology search connects these GPUs " + PathMeaning(intra) + " (" + intra + ")"})
	}
	for _, kv := range l.EnvSet {
		if strings.HasPrefix(kv, "NCCL_DEBUG") {
			continue
		}
		out = append(out, report.Evidence{Source: src, Measured: strings.Replace(kv, "=", " set by environment to ", 1)})
	}
	for _, n := range l.Notes {
		out = append(out, report.Evidence{Source: src, Measured: n})
	}
	return out
}

// TransportFinding states which transport NCCL picked in a run, with the log lines that
// explain it. nvlink says whether all the GPUs are joined by NVLink.
func TransportFinding(r *Result, nvlink bool) report.Finding {
	f := report.Finding{Area: "nccl"}
	t := r.MainTransport()
	if t.Name == "" {
		f.Severity = report.Info
		f.Title = "NCCL did not log its transport (no \"Channel .. via ..\" lines)"
		f.Detail = "rerun with NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT to see it"
		return f
	}
	total := 0
	for _, x := range r.Transports {
		total += x.Channels
	}
	on := fmt.Sprintf("on %d of %d channel connections", t.Channels, total)
	if t.Channels == total {
		on = fmt.Sprintf("on all %d channel connections", total)
	}
	f.Title = fmt.Sprintf("NCCL used %s %s", t.Name, on)
	for _, o := range r.Transports[1:] {
		f.Title += fmt.Sprintf(", %s on %d", o.Name, o.Channels)
	}
	f.Title += ": " + Describe(t, nvlink)
	single := r.SingleNode()
	switch t.Class {
	case "P2P", "NVLS":
		f.Severity = report.OK
	case "SHM":
		f.Severity = report.Info
		if nvlink {
			f.Severity = report.Bad
			f.Detail = "These GPUs have NVLink, but NCCL went through host memory: look for NCCL_P2P_DISABLE / NCCL_P2P_LEVEL in the environment"
		}
	case "NET/Socket", "NET":
		f.Severity = report.Info
		if single {
			f.Severity = report.Warn
			f.Detail = "TCP sockets between GPUs of one node: both P2P and shared memory were ruled out (NCCL_P2P_DISABLE, NCCL_SHM_DISABLE, or a /dev/shm too small)"
			if r.Log.Nodes > 1 {
				f.Detail += fmt.Sprintf("; NCCL counted %d nodes of one rank each, so it treats every GPU as a separate host", r.Log.Nodes)
			}
		}
	case "NET/IB":
		f.Severity = report.OK
		if !strings.Contains(t.Name, "GDRDMA") {
			f.Severity = report.Info
			f.Detail = "InfiniBand/RoCE without GPUDirect RDMA: every message is staged through host memory"
		}
	default:
		f.Severity = report.Info
	}
	f.Evidence = append([]report.Evidence{{Source: "NCCL_DEBUG=INFO log of " + r.Command,
		Measured: fmt.Sprintf("Channel .. via %s ×%d", t.Name, t.Channels)}}, LogEvidence(r)...)
	return f
}
