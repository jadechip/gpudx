package dcgm

import (
	"os"
	"strings"
	"testing"
)

func TestCompressNVLinkDown(t *testing.T) {
	b, err := os.ReadFile("../../testdata/vast-a100x4/idle/dcgmi__health_-c.txt")
	if err != nil {
		t.Fatal(err)
	}
	h := ParseHealth(string(b))
	if h.Overall != "Failure" || len(h.GPUs) != 4 {
		t.Fatalf("report = %+v", h)
	}
	for _, g := range h.GPUs {
		if len(g.Incidents) != 1 || !strings.EqualFold(g.Incidents[0].System, "NVLINK") {
			t.Fatalf("gpu %d incidents = %+v", g.ID, g.Incidents)
		}
		msg := g.Incidents[0].Message
		links, only := LinksDown(msg)
		if len(links) != 12 || links[0] != 0 || links[11] != 11 || !only {
			t.Fatalf("gpu %d: links %v only %v in %q", g.ID, links, only, msg)
		}
		c := CompressMessage(msg)
		if !strings.HasPrefix(c, "NVLink links 0-11 down") || len(c) > 120 || strings.Count(c, "Reset") > 0 {
			t.Fatalf("compressed = %q", c)
		}
	}
}

func TestCompressOther(t *testing.T) {
	for in, want := range map[string]string{
		"GPU 1's NvLink link 3 is currently down Check DCGM and system logs for errors. Reset GPU. Restart DCGM. Rerun diagnostics.": "NVLink link 3 down (DCGM advises: check logs, reset GPU, restart DCGM, rerun diagnostics)",
		"Detected 3 PCIe replays. Detected 3 PCIe replays.":                                                                          "Detected 3 PCIe replays",
		"": "",
	} {
		if got := CompressMessage(in); got != want {
			t.Errorf("CompressMessage(%q) = %q, want %q", in, got, want)
		}
	}
	if _, only := LinksDown("GPU 0's NvLink link 2 is currently down. CRC errors on link 4"); only {
		t.Error("a message with more than link-down text is not only link-down")
	}
}
