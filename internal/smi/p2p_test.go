package smi

import (
	"context"
	"strings"
	"testing"
)

func TestParseP2P(t *testing.T) {
	out := " \t\x1b[4mGPU0\tGPU1\tGPU2\t\x1b[0m\n GPU0\tX\tOK\tCNS\t\n GPU1\tOK\tX\tOK\t\n GPU2\tCNS\tOK\tX\t\n\nLegend:\n\n  X    = Self\n  OK   = Status Ok\n  CNS  = Chipset not supported\n"
	m, err := ParseP2P(out)
	if err != nil {
		t.Fatal(err)
	}
	if len(m.Devices) != 3 || m.Get(0, 1) != "OK" || m.Get(2, 0) != "CNS" || m.Get(1, 1) != "X" {
		t.Fatalf("matrix = %+v", m)
	}
	if m.AllOK(0) || !m.AllOK(2) {
		t.Error("AllOK")
	}
	if !strings.Contains(P2PMeaning("CNS"), "chipset") {
		t.Error("meaning")
	}
	t.Setenv("GPUDX_FIXTURES", "../../testdata/vast-a100x4/comm")
	r, err := P2P(context.Background(), "r")
	if err != nil || !r.AllOK(4) || r.Kind != "r" {
		t.Fatalf("replay = %+v, %v", r, err)
	}
}
