package insight

import (
	"fmt"
	"sort"
	"strings"

	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
)

// TopoFindings explains `nvidia-smi topo -m` in plain words: how GPU pairs talk to each
// other (and what NCCL can do with that), whether each NIC has a GPU close enough for
// GPUDirect RDMA, and how GPUs split across NUMA nodes.
func TopoFindings(t *smi.Topology) []Finding {
	if t == nil {
		return nil
	}
	var out []Finding
	gpus := t.GPUs()
	pairs := t.GPUPairs()
	switch len(gpus) {
	case 0:
		return []Finding{{Level: ui.Warn, Code: "topo-empty", Title: "no GPUs in the topology matrix"}}
	case 1:
		out = append(out, Finding{Level: ui.Info, Code: "single-gpu", Title: "a single GPU: no GPU-to-GPU links to check"})
	}

	byKind := map[string][]smi.Pair{}
	nvCounts := map[int]int{}
	for _, p := range pairs {
		k, n := smi.ConnKind(p.Conn)
		byKind[k] = append(byKind[k], p)
		if k == "NV" {
			nvCounts[n]++
		}
	}
	np := len(pairs)
	pairWord := func(n int) string {
		if n == 1 {
			return "1 GPU pair"
		}
		return fmt.Sprintf("%d GPU pairs", n)
	}
	allOf := func(n int) string {
		if n == np && n > 1 {
			return "all " + pairWord(n)
		}
		return pairWord(n)
	}

	if nv := byKind["NV"]; len(nv) > 0 {
		var counts []int
		for c := range nvCounts {
			counts = append(counts, c)
		}
		sort.Sort(sort.Reverse(sort.IntSlice(counts)))
		desc := ""
		if len(counts) == 1 {
			desc = fmt.Sprintf("NV%d: %d bonded links each", counts[0], counts[0])
			if counts[0] == 1 {
				desc = "NV1: a single link"
			}
		} else {
			var parts []string
			for _, c := range counts {
				parts = append(parts, fmt.Sprintf("NV%d on %d", c, nvCounts[c]))
			}
			desc = "uneven: " + strings.Join(parts, ", ")
		}
		lvl := ui.Good
		if len(counts) > 1 {
			lvl = ui.Info
		}
		who := allOf(len(nv))
		if np == 1 {
			who = fmt.Sprintf("GPU%d↔GPU%d", smi.GPUIndex(nv[0].A), smi.GPUIndex(nv[0].B))
		}
		f := Finding{Level: lvl, Code: "nvlink-pairs",
			Title: fmt.Sprintf("%s connected by NVLink (%s): NCCL can use P2P over NVLink", who, desc),
			Hint:  "`gpudx nvlink` checks the links are up and error-free; `gpudx nvlink --watch` shows traffic"}
		if len(counts) > 1 {
			f.Why = "collectives run at the speed of the slowest hop in NCCL's ring/tree"
		}
		out = append(out, f)
	}
	if sw := append(byKind["PIX"], byKind["PXB"]...); len(sw) > 0 {
		out = append(out, Finding{Level: ui.Info, Code: "pcie-switch-pairs",
			Title: fmt.Sprintf("%s through PCIe switches (PIX/PXB): P2P works without the CPU, at PCIe speed", allOf(len(sw))),
			Why:   "fine for small jobs; much slower than NVLink for gradient all-reduce"})
	}
	if hb := append(byKind["PHB"], byKind["NODE"]...); len(hb) > 0 {
		out = append(out, Finding{Level: ui.Warn, Code: "host-bridge-pairs", GPUs: pairGPUs(hb),
			Title: fmt.Sprintf("%s only through the CPU's PCIe host bridges (PHB/NODE): %s", allOf(len(hb)), examplePairs(hb)),
			Why:   "P2P through a host bridge is often slow or disabled; NCCL then stages data through host memory (SHM)",
			Hint:  "`gpudx logs transport <log>` shows which transport NCCL actually picked"})
	}
	if sys := byKind["SYS"]; len(sys) > 0 {
		lvl := ui.Warn
		out = append(out, Finding{Level: lvl, Code: "sys-pairs", GPUs: pairGPUs(sys),
			Title: fmt.Sprintf("%s cross CPU sockets (SYS): %s", allOf(len(sys)), examplePairs(sys)),
			Why:   "traffic between these GPUs goes over the inter-socket link through host memory: the slowest path; keep tightly-coupled ranks on one socket",
			Hint:  "`gpudx logs transport <log>` to confirm NCCL's transport; `NCCL_P2P_LEVEL` only if you know why"})
	}

	// NICs: GPUDirect RDMA wants a GPU behind the same PCIe switch (PIX/PXB).
	var farNICs []string
	for _, nic := range t.NICs() {
		_, conn := t.Closest(nic)
		if k, _ := smi.ConnKind(conn); k != "PIX" && k != "PXB" {
			farNICs = append(farNICs, fmt.Sprintf("%s (best %s)", t.NICName(nic), conn))
		}
	}
	if n := len(t.NICs()); n > 0 {
		if len(farNICs) == 0 {
			out = append(out, Finding{Level: ui.Good, Code: "nic-locality",
				Title: fmt.Sprintf("every NIC (%d) shares a PCIe switch with a GPU: GPUDirect RDMA has a short path", n)})
		} else {
			out = append(out, Finding{Level: ui.Warn, Code: "nic-locality",
				Title: fmt.Sprintf("%d of %d NICs have no GPU on their PCIe switch: %s", len(farNICs), n, strings.Join(farNICs, ", ")),
				Why:   "NCCL disables GPUDirect RDMA when the path crosses the CPU (by default), so inter-node traffic through these NICs is staged in host memory",
				Hint:  "check NCCL_NET_GDR_LEVEL and which NIC each rank uses (NCCL_DEBUG=INFO, `gpudx logs transport`)"})
		}
	}

	// NUMA: where each GPU's CPUs are.
	numa := map[string][]int{}
	var order []string
	for _, g := range gpus {
		a := t.Affinity[g]
		if a.NUMA == "" {
			continue
		}
		if _, ok := numa[a.NUMA]; !ok {
			order = append(order, a.NUMA)
		}
		numa[a.NUMA] = append(numa[a.NUMA], smi.GPUIndex(g))
	}
	if len(order) > 1 {
		var parts []string
		for _, n := range order {
			parts = append(parts, fmt.Sprintf("%s on NUMA %s", GPUList(numa[n]), n))
		}
		out = append(out, Finding{Level: ui.Info, Code: "numa",
			Title: strings.Join(parts, ", "),
			Why:   "a rank's data loader and pinned buffers should live on its GPU's NUMA node; cross-node memory traffic slows input pipelines",
			Hint:  "pin ranks with `numactl --cpunodebind=<node> --membind=<node>` (or your launcher's NUMA binding option)"})
	} else if len(order) == 1 && len(gpus) > 1 {
		out = append(out, Finding{Level: ui.Info, Code: "numa", Title: fmt.Sprintf("all GPUs on NUMA node %s", order[0])})
	}
	Sort(out)
	return out
}

func pairGPUs(ps []smi.Pair) []int {
	seen := map[int]bool{}
	var out []int
	for _, p := range ps {
		for _, d := range []string{p.A, p.B} {
			if i := smi.GPUIndex(d); i >= 0 && !seen[i] {
				seen[i] = true
				out = append(out, i)
			}
		}
	}
	sort.Ints(out)
	return out
}

func examplePairs(ps []smi.Pair) string {
	var s []string
	for i, p := range ps {
		if i == 3 {
			s = append(s, fmt.Sprintf("+%d more", len(ps)-3))
			break
		}
		s = append(s, fmt.Sprintf("%d↔%d", smi.GPUIndex(p.A), smi.GPUIndex(p.B)))
	}
	return strings.Join(s, ", ")
}
