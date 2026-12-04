package comm

import (
	"context"
	"fmt"
	"sort"
	"strings"

	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
)

// ProbeTopology explains how the GPUs, CPUs and NICs are wired (nvidia-smi topo -m) and
// which RDMA devices exist (/sys/class/infiniband).
func ProbeTopology(ctx context.Context) *report.Section { return topologySection(newFacts(ctx)) }

// TopoData is the topology probe's structured result.
type TopoData struct {
	Topology   *smi.Topology  `json:"topology"`
	PairKinds  map[string]int `json:"pair_kinds"` // NV / PIX / PXB / PHB / NODE / SYS -> pairs
	RDMA       []RDMADevice   `json:"rdma_devices"`
	Interfaces []string       `json:"interfaces,omitempty"`
}

// connWords is a connection type in plain words, with what it means for NCCL.
func connWords(kind string) string {
	switch kind {
	case "NV":
		return "NVLink: direct GPU-to-GPU links (NV12 = 12 bonded links), the fastest path; NCCL uses P2P over it"
	case "PIX":
		return "one PCIe switch: P2P without touching the CPU"
	case "PXB":
		return "several PCIe switches, no CPU: P2P works, a little slower than PIX"
	case "PHB":
		return "through the CPU's PCIe host bridge: P2P crosses the CPU, and NCCL may not use it by default"
	case "NODE":
		return "between the CPU's PCIe host bridges in one NUMA node: P2P crosses the CPU, and NCCL may not use it by default"
	case "SYS":
		return "across CPU sockets (QPI/UPI/Infinity Fabric): the slowest path; P2P is often slow or refused"
	}
	return smi.ConnMeaning(kind)
}

func connPhrase(kind string) string {
	switch kind {
	case "PIX":
		return "share one PCIe switch (PIX)"
	case "PXB":
		return "connect through PCIe switches without the CPU (PXB)"
	case "PHB":
		return "meet at a CPU PCIe host bridge (PHB)"
	case "NODE":
		return "meet only at the CPU's PCIe host bridges (NODE)"
	case "SYS":
		return "cross CPU sockets (SYS)"
	}
	return "are connected by " + kind
}

// connSeverity colours a matrix cell by path quality.
func connSeverity(cell string) report.Severity {
	switch k, _ := smi.ConnKind(cell); k {
	case "NV":
		return report.OK
	case "PIX", "PXB":
		return report.Info
	case "PHB", "NODE":
		return report.Warn
	case "SYS":
		return report.Bad
	}
	return report.None
}

func pairName(p smi.Pair) string {
	return fmt.Sprintf("GPU%d↔GPU%d", smi.GPUIndex(p.A), smi.GPUIndex(p.B))
}

func pairsPhrase(ps []smi.Pair, total int) string {
	switch {
	case len(ps) == 1 && total == 1:
		return pairName(ps[0])
	case len(ps) == total:
		return fmt.Sprintf("All %d GPU pairs", total)
	}
	var ex []string
	for i, p := range ps {
		if i == 3 {
			ex = append(ex, "…")
			break
		}
		ex = append(ex, fmt.Sprintf("%d↔%d", smi.GPUIndex(p.A), smi.GPUIndex(p.B)))
	}
	return fmt.Sprintf("%d of %d GPU pairs (%s)", len(ps), total, strings.Join(ex, ", "))
}

func topologySection(f *facts) *report.Section {
	s := &report.Section{ID: "topology", Title: "Topology"}
	s.Source("nvidia-smi topo -m", "/sys/class/infiniband")
	t, err := f.topology()
	if err != nil {
		s.Skipped = "nvidia-smi topo -m: " + firstLine(err.Error())
		return s
	}
	rdma, ifaces := f.network()
	data := &TopoData{Topology: t, PairKinds: map[string]int{}, RDMA: rdma, Interfaces: ifaces}
	s.Data = data

	gpus := t.GPUs()
	pairs := t.GPUPairs()
	byKind := map[string][]smi.Pair{}
	nvCounts := map[int]bool{}
	for _, p := range pairs {
		k, n := smi.ConnKind(p.Conn)
		byKind[k] = append(byKind[k], p)
		data.PairKinds[k]++
		if k == "NV" {
			nvCounts[n] = true
		}
	}
	var sum []string
	for _, k := range []string{"NV", "PIX", "PXB", "PHB", "NODE", "SYS"} {
		if n := len(byKind[k]); n > 0 {
			sum = append(sum, fmt.Sprintf("%d %s", n, k))
		}
	}
	s.Summary = fmt.Sprintf("%d GPUs", len(gpus))
	if len(sum) > 0 {
		s.Summary += " · pairs: " + strings.Join(sum, ", ")
	}

	// GPU <-> GPU paths in plain words, fastest first.
	if len(gpus) == 1 {
		s.Add(report.Finding{Severity: report.Info, Area: "link", Title: "A single GPU: no GPU-to-GPU communication on this node"})
	}
	ev := func(ps []smi.Pair) []report.Evidence {
		var parts []string
		for i, p := range ps {
			if i == 6 {
				parts = append(parts, fmt.Sprintf("+%d more", len(ps)-6))
				break
			}
			parts = append(parts, pairName(p)+" "+p.Conn)
		}
		return []report.Evidence{{Source: "nvidia-smi topo -m", Measured: strings.Join(parts, ", ")}}
	}
	if nv := byKind["NV"]; len(nv) > 0 {
		var cs []int
		for c := range nvCounts {
			cs = append(cs, c)
		}
		sort.Ints(cs)
		bond := fmt.Sprintf("NV%d", cs[0])
		sev := report.OK
		if len(cs) > 1 {
			bond = fmt.Sprintf("NV%d–NV%d, uneven", cs[0], cs[len(cs)-1])
			sev = report.Info
		}
		f := report.Finding{Severity: sev, Area: "link", Title: fmt.Sprintf("%s joined by NVLink (%s)", pairsPhrase(nv, len(pairs)), bond),
			Detail: connWords("NV"), Evidence: ev(nv)}
		if len(nv) < len(pairs) {
			f.Severity = report.Warn
			f.Detail += "\nThe other pairs have no NVLink: a ring through them runs at PCIe speed"
		}
		s.Add(f)
	}
	for _, k := range []string{"PIX", "PXB", "PHB", "NODE", "SYS"} {
		ps := byKind[k]
		if len(ps) == 0 {
			continue
		}
		title := pairsPhrase(ps, len(pairs)) + " " + connPhrase(k)
		if len(ps) == len(pairs) {
			switch k {
			case "PHB", "NODE", "SYS":
				title += ": no NVLink, no shared PCIe switch"
			default:
				title += ": no NVLink"
			}
		}
		s.Add(report.Finding{Severity: report.Info, Area: "link", Title: title, Detail: connWords(k), Evidence: ev(ps)})
	}

	// NUMA / CPU affinity.
	numa := map[string][]int{}
	cpus := map[string]string{}
	var order []string
	for _, g := range gpus {
		a := t.Affinity[g]
		key := a.NUMA
		if key == "" {
			continue
		}
		if _, ok := numa[key]; !ok {
			order = append(order, key)
			cpus[key] = a.CPUs
		}
		numa[key] = append(numa[key], smi.GPUIndex(g))
	}
	switch {
	case len(order) == 1 && len(gpus) > 1:
		s.Add(report.Finding{Severity: report.Info, Area: "link",
			Title:    fmt.Sprintf("%s on NUMA node %s (CPU affinity %s)", upperFirst(allGPUs(len(gpus))), order[0], orDash(cpus[order[0]])),
			Detail:   "GPU-to-GPU traffic never crosses CPU sockets; pin each rank's CPU threads to these cores",
			Evidence: []report.Evidence{{Source: "nvidia-smi topo -m", Measured: "NUMA Affinity " + order[0] + ", CPU Affinity " + orDash(cpus[order[0]])}}})
	case len(order) > 1:
		var parts []string
		for _, n := range order {
			parts = append(parts, fmt.Sprintf("GPU %s on NUMA %s (CPUs %s)", ui.Ranks(numa[n]), n, orDash(cpus[n])))
		}
		s.Add(report.Finding{Severity: report.Info, Area: "link", Title: strings.Join(parts, "; "),
			Detail: "pairs on different NUMA nodes cross the CPU interconnect; keep each rank's data loader and pinned memory on its GPU's node (numactl --cpunodebind/--membind)"})
	}

	// NICs and RDMA, for multi-node jobs (static hints only).
	s.Add(networkFinding(f, t, rdma, ifaces))

	// Matrix table.
	hdr := append([]string{""}, gpus...)
	hdr = append(hdr, "CPU AFFINITY", "NUMA")
	m := report.NewTable(hdr...)
	m.Title = "GPU ↔ GPU"
	kinds := map[string]bool{}
	for _, a := range gpus {
		row := []report.Cell{{Text: a}}
		for _, b := range gpus {
			c := t.Conn(a, b)
			k, _ := smi.ConnKind(c)
			kinds[k] = true
			row = append(row, report.C(connSeverity(c), c))
		}
		aff := t.Affinity[a]
		row = append(row, report.Cell{Text: orDash(aff.CPUs)}, report.Cell{Text: orDash(aff.NUMA)})
		m.RowCells(row...)
	}
	s.AddTable(m)
	if nics := t.NICs(); len(nics) > 0 {
		nt := report.NewTable("NIC", "DEVICE", "CLOSEST GPUs", "PATH")
		nt.Title = "GPU ↔ NIC"
		for _, nic := range nics {
			gs, via := t.Closest(nic)
			var idx []int
			for _, g := range gs {
				idx = append(idx, smi.GPUIndex(g))
			}
			k, _ := smi.ConnKind(via)
			kinds[k] = true
			nt.RowCells(report.Cell{Text: nic}, report.Cell{Text: t.NICName(nic)}, report.Cell{Text: "GPU " + ui.Ranks(idx)}, report.C(connSeverity(via), via))
		}
		nt.Caption = "GPUDirect RDMA wants each rank's NIC behind the same PCIe switch as its GPU (PIX/PXB)"
		s.AddTable(nt)
	}
	for _, k := range []string{"NV", "PIX", "PXB", "PHB", "NODE", "SYS"} {
		if kinds[k] {
			label := k
			if k == "NV" {
				label = "NV#"
			}
			s.Notes = append(s.Notes, fmt.Sprintf("%-4s = %s", label, connWords(k)))
		}
	}
	return s
}

func networkFinding(f *facts, t *smi.Topology, rdma []RDMADevice, ifaces []string) report.Finding {
	src := []report.Evidence{{Source: "/sys/class/infiniband", Measured: fmt.Sprintf("%d RDMA device(s)", len(rdma))}}
	if f.rdmaErr != nil {
		src[0].Measured = "not readable"
	}
	if len(ifaces) > 0 {
		src = append(src, report.Evidence{Source: "/sys/class/net", Measured: strings.Join(ifaces, ", ")})
	}
	var topoNICs []string
	for _, n := range t.NICs() {
		topoNICs = append(topoNICs, t.NICName(n))
	}
	if len(rdma) == 0 {
		fd := report.Finding{Severity: report.Info, Area: "network", Evidence: src}
		switch {
		case len(topoNICs) > 0 && f.rdmaErr != nil:
			fd.Title = fmt.Sprintf("Multi-node: %d NIC(s) next to the GPUs (%s); their RDMA state is unknown (/sys/class/infiniband not readable)", len(topoNICs), strings.Join(topoNICs, ", "))
			fd.Detail = nicLocality(t)
		case len(topoNICs) > 0:
			fd.Title = fmt.Sprintf("Multi-node: %d NIC(s) in the GPU topology (%s), but no RDMA device is visible here", len(topoNICs), strings.Join(topoNICs, ", "))
			fd.Detail = "a container without the IB devices (/dev/infiniband) cannot use them: NCCL would fall back to TCP sockets across nodes\n" + nicLocality(t)
		default:
			fd.Title = "Multi-node: no RDMA devices (InfiniBand/RoCE), so NCCL across nodes would use TCP sockets"
			fd.Detail = "Fine on one node (GPUs talk over P2P or shared memory). Across nodes, NET/Socket is ~10× slower than NET/IB with GPUDirect RDMA; set NCCL_SOCKET_IFNAME to the fastest interface"
		}
		fd.Detail = strings.TrimSpace(fd.Detail)
		return fd
	}
	var up, down []string
	for _, d := range rdma {
		desc := d.Name
		if d.LinkLayer == "Ethernet" {
			desc += " (RoCE)"
		}
		if r := strings.Fields(d.Rate); len(r) > 0 {
			desc += " " + r[0] + " Gb/s"
		}
		if d.Active() {
			up = append(up, desc)
		} else {
			down = append(down, d.Name+" ("+orDash(d.State)+")")
		}
		src = append(src, report.Evidence{Source: "/sys/class/infiniband/" + d.Name + "/ports/1", Measured: strings.TrimSpace(d.State + " " + d.Rate + " " + d.LinkLayer)})
	}
	fd := report.Finding{Severity: report.OK, Area: "network", Evidence: src,
		Title: fmt.Sprintf("Multi-node: %d RDMA device(s) active: %s", len(up), strings.Join(up, ", "))}
	var notes []string
	if len(down) > 0 {
		fd.Severity = report.Warn
		fd.Title = fmt.Sprintf("Multi-node: RDMA ports down: %s (%d active)", strings.Join(down, ", "), len(up))
		notes = append(notes, "NCCL skips ports that are down; check cables and the subnet manager (ibstat on the host)")
	}
	if f.peermem != nil && !*f.peermem {
		fd.Severity = report.Worst(fd.Severity, report.Info)
		notes = append(notes, "nvidia_peermem is not loaded: without GPUDirect RDMA (or dma-buf) NCCL stages network traffic through host memory; a healthy job logs \"via NET/IB/…/GDRDMA\"")
	}
	if l := nicLocality(t); l != "" {
		notes = append(notes, l)
	}
	fd.Detail = strings.Join(notes, "\n")
	return fd
}

// nicLocality says whether each NIC has a GPU on its PCIe switch (what GPUDirect RDMA wants).
func nicLocality(t *smi.Topology) string {
	nics := t.NICs()
	if len(nics) == 0 {
		return ""
	}
	far := 0
	for _, nic := range nics {
		if _, via := t.Closest(nic); connSeverity(via) != report.Info {
			far++
		}
	}
	if far > 0 {
		return fmt.Sprintf("%d of %d NIC(s) have no GPU on their PCIe switch (PIX/PXB): NCCL disables GPUDirect RDMA on longer paths by default (NCCL_NET_GDR_LEVEL)", far, len(nics))
	}
	return "every NIC shares a PCIe switch with GPUs (PIX/PXB): GPUDirect RDMA has a short path; a healthy multi-node job logs \"via NET/IB/…/GDRDMA\""
}

// allGPUs is "both GPUs" or "all 4 GPUs".
func allGPUs(n int) string {
	if n == 2 {
		return "both GPUs"
	}
	return fmt.Sprintf("all %d GPUs", n)
}

func upperFirst(s string) string {
	if s == "" {
		return s
	}
	return strings.ToUpper(s[:1]) + s[1:]
}

func orDash(s string) string {
	if s == "" {
		return "-"
	}
	return s
}

func firstLine(s string) string {
	s = strings.TrimSpace(s)
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		return s[:i]
	}
	return s
}
