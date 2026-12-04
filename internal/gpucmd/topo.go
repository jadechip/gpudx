package gpucmd

import (
	"context"

	"github.com/spf13/cobra"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/insight"
	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
)

// NewTopoCommand builds `gpudx topo`.
func NewTopoCommand() *cobra.Command {
	cmd := &cobra.Command{
		Use:   "topo",
		Short: "How GPUs, NICs and CPUs are wired together, explained",
		Long: `Read 'nvidia-smi topo -m' and explain it: a colour-coded GPU matrix (NVLink green,
PCIe switch yellow, CPU host bridge orange, cross-socket red), what each connection
type means for NCCL, each GPU's CPU and NUMA affinity, and for every NIC the GPUs
closest to it (what GPUDirect RDMA needs).`,
		Example: `  gpudx topo
  gpudx topo --json | jq '.findings[].title'
  GPUDX_FIXTURES=testdata/synthetic/dgx-a100x8-hang gpudx topo   # 8 GPUs + 4 NICs`,
		GroupID: app.GroupGPU,
		Args:    cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			return runTopo(cmd.Context())
		},
	}
	return cmd
}

// TopoReport is `gpudx topo --json`.
type TopoReport struct {
	*smi.Topology
	Findings []insight.Finding `json:"findings"`
	NICs     []NICLocality     `json:"nic_locality,omitempty"`
}

// NICLocality is a NIC and the GPUs closest to it.
type NICLocality struct {
	NIC     string `json:"nic"`
	Device  string `json:"device"`
	Closest []int  `json:"closest_gpus"`
	Via     string `json:"via"`
	NUMA    string `json:"numa,omitempty"`
}

func runTopo(ctx context.Context) error {
	t, err := smi.Topo(ctx)
	if err != nil {
		return fail(err)
	}
	rep := TopoReport{Topology: t, Findings: insight.TopoFindings(t)}
	for _, nic := range t.NICs() {
		gs, via := t.Closest(nic)
		l := NICLocality{NIC: nic, Device: t.NICName(nic), Via: via}
		for _, g := range gs {
			l.Closest = append(l.Closest, smi.GPUIndex(g))
		}
		if k, _ := smi.ConnKind(via); (k == "PIX" || k == "PXB") && len(gs) > 0 {
			l.NUMA = t.Affinity[gs[0]].NUMA
		}
		rep.NICs = append(rep.NICs, l)
	}
	if app.Opts.JSON {
		return ui.JSON(rep)
	}

	hints := printFindings(rep.Findings, 0)
	ui.Println()

	// GPU x GPU matrix, coloured by connection quality.
	gpus := t.GPUs()
	hdr := append([]string{""}, gpus...)
	hdr = append(hdr, "CPU AFFINITY", "NUMA")
	m := ui.NewTable(hdr...).Title("GPU ↔ GPU")
	kinds := map[string]bool{}
	for _, a := range gpus {
		row := []string{ui.Bold(a)}
		for _, b := range gpus {
			c := t.Conn(a, b)
			k, _ := smi.ConnKind(c)
			kinds[k] = true
			row = append(row, connCell(c))
		}
		aff := t.Affinity[a]
		row = append(row, orNA(aff.CPUs), orNA(aff.NUMA))
		m.Row(row...)
	}
	m.Print()

	// Legend: only the kinds shown (matrix + NIC table), in plain words.
	for _, l := range rep.NICs {
		k, _ := smi.ConnKind(l.Via)
		kinds[k] = true
	}
	var legend [][2]string
	for _, k := range []string{"NV", "PIX", "PXB", "PHB", "NODE", "SYS"} {
		if kinds[k] {
			label := k
			if k == "NV" {
				label = "NV#"
			}
			legend = append(legend, [2]string{connCell(label), smi.ConnMeaning(k)})
		}
	}
	if len(legend) > 0 {
		ui.Println()
		ui.KV(legend...)
	}

	if len(rep.NICs) > 0 {
		ui.Println()
		named := false // newer drivers call NICs NIC0.. and map them to mlx5_0.. in a legend
		for _, l := range rep.NICs {
			named = named || l.NIC != l.Device
		}
		cols := []string{"NIC", "CLOSEST GPUs", "VIA", "NUMA"}
		if named {
			cols = append([]string{"NIC", "DEVICE"}, cols[1:]...)
		}
		nt := ui.NewTable(cols...).Title("NICs")
		for _, l := range rep.NICs {
			row := []string{ui.Bold(l.Device)}
			if named {
				row = []string{l.NIC, ui.Bold(l.Device)}
			}
			nt.Row(append(row, insight.GPUList(l.Closest), connCell(l.Via), orNA(l.NUMA))...)
		}
		nt.Caption("GPUDirect RDMA wants each rank's NIC behind the same PCIe switch as its GPU (PIX/PXB)")
		nt.Print()
	}
	printHints(hints, 3)
	return nil
}

// connCell colours a topology cell by how fast the path is.
func connCell(c string) string {
	k, _ := smi.ConnKind(c)
	switch k {
	case "X":
		return ui.Dim("X")
	case "NV":
		return ui.C(ui.Good, c)
	case "PIX", "PXB":
		return ui.C(ui.Info, c)
	case "PHB", "NODE":
		return ui.C(ui.Warn, c)
	case "SYS":
		return ui.C(ui.Bad, c)
	}
	if c == "" {
		return ui.Dim("?")
	}
	return c
}
