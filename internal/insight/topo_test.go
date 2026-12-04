package insight

import (
	"strings"
	"testing"

	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
)

func TestTopoFindingsHostBridgeAndFarNIC(t *testing.T) {
	out := "\tGPU0\tGPU1\tGPU2\tNIC0\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\n" +
		"GPU0\t X \tPHB\tNODE\tSYS\t0-15\t0\t\tN/A\n" +
		"GPU1\tPHB\t X \tNODE\tSYS\t0-15\t0\t\tN/A\n" +
		"GPU2\tNODE\tNODE\t X \tSYS\t0-15\t0\t\tN/A\n" +
		"NIC0\tSYS\tSYS\tSYS\t X \n\nNIC Legend:\n\n  NIC0: mlx5_0\n"
	tp, err := smi.ParseTopo(out)
	if err != nil {
		t.Fatal(err)
	}
	fs := TopoFindings(tp)
	if codes(fs) != "host-bridge-pairs,nic-locality,numa" {
		t.Fatalf("codes %s", codes(fs))
	}
	if fs[0].Level != ui.Warn || !strings.Contains(fs[0].Title, "all 3 GPU pairs only through the CPU's PCIe host bridges") {
		t.Errorf("host bridge: %+v", fs[0])
	}
	if !strings.Contains(fs[1].Title, "1 of 1 NICs have no GPU on their PCIe switch: mlx5_0 (best SYS)") {
		t.Errorf("far NIC: %+v", fs[1])
	}
	if fs := TopoFindings(nil); fs != nil {
		t.Errorf("nil topology")
	}
	one, _ := smi.ParseTopo("\tGPU0\tCPU Affinity\tNUMA Affinity\nGPU0\t X \t0-7\t0\n")
	if fs := TopoFindings(one); codes(fs) != "single-gpu" {
		t.Errorf("single: %s", codes(fs))
	}
	uneven, _ := smi.ParseTopo("\tGPU0\tGPU1\tGPU2\tCPU Affinity\tNUMA Affinity\nGPU0\t X \tNV2\tNV1\t0-7\t0\nGPU1\tNV2\t X \tNV1\t0-7\t0\nGPU2\tNV1\tNV1\t X \t0-7\t0\n")
	if fs := TopoFindings(uneven); fs[0].Code != "nvlink-pairs" || !strings.Contains(fs[0].Title, "uneven: NV2 on 1, NV1 on 2") {
		t.Errorf("uneven: %+v", fs[0])
	}
}
