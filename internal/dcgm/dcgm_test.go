package dcgm

import (
	"context"
	"errors"
	"os"
	"testing"

	"github.com/jadechip/gpudx/internal/ui"
)

const vast = "../../testdata/vast-a100x2"

func read(t *testing.T, p string) string {
	t.Helper()
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func TestReplayVast(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", vast)
	ctx := context.Background()
	v, err := Version(ctx)
	if err != nil || v != "4.8.0" {
		t.Fatalf("version = %q, %v", v, err)
	}
	d, err := Discover(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if len(d.GPUs) != 2 || d.NvSwitches != 0 || d.ConnectX != 0 {
		t.Fatalf("discovery = %+v", d)
	}
	if g := d.GPUs[1]; g.ID != 1 || g.PCIBusID != "00000000:57:00.0" || g.UUID != "GPU-6161e0f3-67ae-555b-f069-dbe4b0f787e2" || g.Name != "NVIDIA A100-SXM4-80GB" {
		t.Fatalf("gpu1 = %+v", g)
	}
	ws, err := HealthWatches(ctx)
	if err != nil || len(ws) != 12 || WatchesOn(ws) != 11 {
		t.Fatalf("watches = %v (%d on), %v", ws, WatchesOn(ws), err)
	}
	h, err := HealthCheck(ctx)
	if err != nil || h.Overall != "Healthy" || len(h.GPUs) != 0 {
		t.Fatalf("health = %+v, %v", h, err)
	}
	if g, ok := h.GPU(1); !ok || g.Status != "Healthy" {
		t.Fatalf("GPU(1) = %+v %v", g, ok)
	}
	diag, err := Diag(ctx, 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(diag.Tests) != 1 || diag.Tests[0].Name != "software" || diag.Tests[0].Result != "Pass" || len(diag.Tests[0].GPUs) != 2 {
		t.Fatalf("diag = %+v", diag)
	}
	if diag.Metadata["DCGM Version"] != "4.8.0" || diag.Worst() != ui.Good {
		t.Fatalf("diag metadata = %v", diag.Metadata)
	}
	s, err := Dmon(ctx, []int{155, 203, 100, 150, 230}, 3)
	if err != nil {
		t.Fatal(err)
	}
	if v, ok := s.GPUValue(1, 155); !ok || v != "382.909" {
		t.Fatalf("last power GPU1 = %q", v)
	}
	if _, ok := s.GPUValue(0, FieldXID); ok {
		t.Fatal("N/A Xid should be reported as missing")
	}
	ok, err := ProfilingStatus(ctx)
	if ok || !errors.Is(err, ErrModuleNotLoaded) {
		t.Fatalf("profiling = %v, %v; want ErrModuleNotLoaded", ok, err)
	}
}

func TestNotInstalled(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", t.TempDir())
	if Installed() {
		t.Fatal("dcgmi should be missing")
	}
	if _, err := Discover(context.Background()); !errors.Is(err, ErrNotInstalled) {
		t.Fatalf("err = %v, want ErrNotInstalled", err)
	}
}

func TestHostEngineDown(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(dir+"/dcgmi__discovery_-l.txt", nil, 0o644); err != nil {
		t.Fatal(err)
	}
	meta := "exit=255\nError: unable to establish a connection to the specified host: localhost\nError: Unable to connect to host engine. Host engine connection invalid/disconnected.\n"
	if err := os.WriteFile(dir+"/dcgmi__discovery_-l.txt.meta", []byte(meta), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("GPUDX_FIXTURES", dir)
	if _, err := Discover(context.Background()); !errors.Is(err, ErrHostEngine) {
		t.Fatalf("err = %v, want ErrHostEngine", err)
	}
}

func TestParseHealthFailure(t *testing.T) {
	h := ParseHealth(read(t, "../../testdata/synthetic/sick-node/dcgmi__health_-c.txt"))
	if h.Overall != "Failure" || len(h.GPUs) != 2 {
		t.Fatalf("health = %+v", h)
	}
	g0 := h.GPUs[0]
	if g0.ID != 0 || g0.Status != "Failure" || len(g0.Incidents) != 1 || g0.Incidents[0].System != "Memory" {
		t.Fatalf("gpu0 = %+v", g0)
	}
	if want := "A volatile double-bit ECC error has occurred on GPU 0. Drain the GPU and reset it or reboot the node."; g0.Incidents[0].Message != want {
		t.Fatalf("message = %q", g0.Incidents[0].Message)
	}
	if g3 := h.GPUs[1]; g3.ID != 3 || g3.Incidents[0].System != "NVLink" || StatusLevel(g3.Status) != ui.Warn {
		t.Fatalf("gpu3 = %+v", g3)
	}
	if g, ok := h.GPU(2); !ok || g.Status != "Healthy" {
		t.Fatalf("unlisted GPU should be healthy: %+v", g)
	}
}

func TestParseHealthOldLayout(t *testing.T) {
	out := `+----------------------------------------------------------------------------+
| Health Monitor Report                                                      |
+==================+=========================================================+
| Overall Health:  | Warning                                                 |
| GPU ID: 0        | Warning                                                 |
|                  | PCIe system: Warning - Detected more than 8 PCIe        |
|                  | replays per minute for GPU 0: 13                        |
| GPU ID: 1        | Warning                                                 |
|                  | InfoROM system: Warning - A corrupt InfoROM has been    |
|                  | detected in GPU 1.                                      |
+------------------+---------------------------------------------------------+`
	h := ParseHealth(out)
	if h.Overall != "Warning" || len(h.GPUs) != 2 {
		t.Fatalf("health = %+v", h)
	}
	inc := h.GPUs[0].Incidents[0]
	if inc.System != "PCIe" || inc.Status != "Warning" || inc.Message != "Detected more than 8 PCIe replays per minute for GPU 0: 13" {
		t.Fatalf("incident = %+v", inc)
	}
	if h.GPUs[1].Incidents[0].System != "InfoROM" {
		t.Fatalf("gpu1 = %+v", h.GPUs[1])
	}
}

func TestParseDiagFailure(t *testing.T) {
	out := `Successfully ran diagnostic for group.
+---------------------------+------------------------------------------------+
| Diagnostic                | Result                                         |
+===========================+================================================+
|-----  Metadata  ----------+------------------------------------------------|
| DCGM Version              | 4.8.0                                          |
|-----  Deployment  --------+------------------------------------------------|
| software                  | Pass                                           |
|                           | GPU0: Pass                                     |
|                           | GPU1: Pass                                     |
|-----  Integration  -------+------------------------------------------------|
| pcie                      | Fail                                           |
|                           | GPU0: Pass                                     |
|                           | GPU1: Fail                                     |
| Warning: GPU1             | GPU 1 GPU to Host bandwidth too low. 2.36 < 5. |
|                           | Check the PCIe link.                           |
|-----  Hardware  ----------+------------------------------------------------|
| memory                    | Skip                                           |
+---------------------------+------------------------------------------------+`
	d := ParseDiag(out)
	if len(d.Tests) != 3 {
		t.Fatalf("tests = %+v", d.Tests)
	}
	p := d.Tests[1]
	if p.Category != "Integration" || p.Name != "pcie" || p.Result != "Fail" || len(p.GPUs) != 2 || p.GPUs[1].Result != "Fail" {
		t.Fatalf("pcie = %+v", p)
	}
	if len(p.Messages) != 1 || p.Messages[0] != "Warning: GPU1: GPU 1 GPU to Host bandwidth too low. 2.36 < 5. Check the PCIe link." {
		t.Fatalf("messages = %q", p.Messages)
	}
	if d.Worst() != ui.Bad || StatusLevel(d.Tests[2].Result) != ui.Info {
		t.Fatalf("worst = %v", d.Worst())
	}
}
