package insight

import (
	"context"
	"encoding/json"
	"math"
	"strings"
	"testing"

	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
)

var nan = math.NaN()

func TestClassify(t *testing.T) {
	cases := []struct {
		name string
		r    Reading
		want Activity
		lvl  ui.Level
	}{
		{"training (measured 325-360 W)", Reading{Util: 100, PowerW: 335, PowerLimit: 400, Procs: 1}, Compute, ui.Good},
		{"NCCL spin victim (measured 89 W)", Reading{Util: 100, PowerW: 89, PowerLimit: 400, Procs: 1}, Spin, ui.Warn},
		{"culprit idle in job (measured 66 W)", Reading{Util: 0, PowerW: 66, PowerLimit: 400, Procs: 1}, Idle, ui.Warn},
		{"idle, nothing running", Reading{Util: 0, PowerW: 60, PowerLimit: 400, Procs: 0}, Idle, ui.Unknown},
		{"idle, procs unknown", Reading{Util: 0, PowerW: 60, PowerLimit: 400, Procs: -1}, Idle, ui.Info},
		{"MIG: util N/A", Reading{Util: nan, PowerW: 200, PowerLimit: 700, Procs: 3}, Unknown, ui.Unknown},
		{"power N/A", Reading{Util: 100, PowerW: nan, PowerLimit: nan, Procs: 1}, Compute, ui.Info},
		{"partial load, low power is not spin", Reading{Util: 40, PowerW: 100, PowerLimit: 400, Procs: 1}, Compute, ui.Good},
		{"exactly at spin power threshold", Reading{Util: 95, PowerW: 140, PowerLimit: 400, Procs: 1}, Compute, ui.Good},
	}
	for _, c := range cases {
		v := Classify(c.r)
		if v.Activity != c.want || v.Level != c.lvl || v.Reason == "" {
			t.Errorf("%s: got %+v, want %s/%s", c.name, v, c.want, c.lvl)
		}
	}
	b, err := json.Marshal(Classify(cases[1].r))
	if err != nil || !strings.Contains(string(b), `"level":"warn"`) || !strings.Contains(string(b), `"activity":"spin?"`) {
		t.Errorf("json %s %v", b, err)
	}
}

func classifyAll(rs []Reading) []Verdict {
	vs := make([]Verdict, len(rs))
	for i, r := range rs {
		vs[i] = Classify(r)
	}
	return vs
}

func node(spec ...[3]float64) []Reading { // util, power, procs
	rs := make([]Reading, len(spec))
	for i, s := range spec {
		rs[i] = Reading{GPU: i, Util: s[0], PowerW: s[1], PowerLimit: 400, Procs: int(s[2])}
	}
	return rs
}

func codes(fs []Finding) string {
	var c []string
	for _, f := range fs {
		c = append(c, f.Code)
	}
	return strings.Join(c, ",")
}

func TestPeers(t *testing.T) {
	train, spin, idle, free := [3]float64{100, 340, 1}, [3]float64{100, 89, 1}, [3]float64{0, 66, 1}, [3]float64{0, 60, 0}
	cases := []struct {
		name  string
		rs    []Reading
		codes string
		lvl   ui.Level
		gpus  string
	}{
		{"healthy", node(train, train, train, train), "all-compute", ui.Good, "0-3"},
		{"hang: one idle, others spin", node(spin, spin, spin, idle, spin, spin, spin, spin), "odd-one-out", ui.Bad, "3"},
		{"2 GPUs, one idle one spinning", node(idle, spin), "odd-one-out", ui.Bad, "0"},
		{"straggler data loader: idle while peers compute", node(train, train, idle, train), "odd-one-out", ui.Warn, "2"},
		{"hang on another node: all spin", node(spin, spin, spin, spin), "all-spin", ui.Warn, "0-3"},
		{"one still computing, rest wait", node(train, spin, spin, spin), "straggler", ui.Warn, "0"},
		{"one waiting, rest compute", node(train, train, spin, train), "spinning", ui.Warn, "2"},
		{"all idle, job holds GPUs", node(idle, idle), "all-idle-job", ui.Warn, "0-1"},
		{"nothing running", node(free, free, free), "all-idle", ui.Info, "-"},
		{"job on 2 of 4 GPUs", node(train, train, free, free), "mixed", ui.Info, "-"},
		{"power outlier", node(train, train, [3]float64{100, 150, 1}, train), "power-outlier", ui.Warn, "2"},
		{"idle GPU without visible process while peers spin (container)", node(spin, free, spin), "odd-one-out", ui.Bad, "1"},
	}
	for _, c := range cases {
		fs := Peers(c.rs, classifyAll(c.rs))
		if codes(fs) != c.codes || fs[0].Level != c.lvl || ui.Ranks(fs[0].GPUs) != c.gpus || fs[0].Title == "" {
			t.Errorf("%s: got %s level=%s gpus=%s %q", c.name, codes(fs), fs[0].Level, ui.Ranks(fs[0].GPUs), fs[0].Title)
		}
	}
	if fs := Peers(nil, nil); fs != nil {
		t.Errorf("empty: %v", fs)
	}
	if fs := Peers(node(idle, spin), classifyAll(node(idle, spin))); fs[0].Title != "GPU 0 idle while its peer spins at 100% util: likely culprit of a hang" {
		t.Errorf("2-GPU hang title %q", fs[0].Title)
	}
	fs := Peers(node(train, train), classifyAll(node(train, train)))
	if !strings.Contains(fs[0].Title, "both GPUs computing (100% util, 340 W of 400 W)") {
		t.Errorf("summary title %q", fs[0].Title)
	}
}

func snapshot(t *testing.T, dir string) (*smi.Node, []smi.NVLinkGPU) {
	t.Helper()
	t.Setenv("GPUDX_FIXTURES", "../../testdata/"+dir)
	n, err := smi.Snapshot(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	links, _ := smi.NVLinks(context.Background())
	return n, links
}

func TestNodeFindingsFixtures(t *testing.T) {
	cases := map[string]string{
		"vast-a100x2":                   "all-compute",
		"synthetic/dgx-a100x8-hang":     "odd-one-out",
		"synthetic/hgx-h100x8-degraded": "remap-pending,nvlink-down,nvlink-errors,all-compute",
		"synthetic/pcie-v100x4-old":     "ecc-uncorrectable,thermal,retire-pending,persistence-off,power-limit,pcie-width,hot-mem,all-compute",
	}
	for dir, want := range cases {
		n, links := snapshot(t, dir)
		fs := NodeFindings(n, links)
		if got := codes(fs); got != want {
			t.Errorf("%s:\n got %s\nwant %s", dir, got, want)
		}
		for i := 1; i < len(fs); i++ {
			if rank(fs[i].Level) > rank(fs[i-1].Level) {
				t.Errorf("%s: not sorted by severity", dir)
			}
		}
		if _, err := json.Marshal(fs); err != nil {
			t.Errorf("%s json: %v", dir, err)
		}
	}
	n, links := snapshot(t, "synthetic/pcie-v100x4-old")
	for _, f := range NodeFindings(n, links) {
		switch f.Code {
		case "persistence-off":
			if f.Title != "GPUs 0-3: persistence mode off" {
				t.Errorf("grouped title %q", f.Title)
			}
		case "power-limit":
			if !strings.Contains(f.Hint, "nvidia-smi -i 1 -pl 250") {
				t.Errorf("hint should name GPU 1: %q", f.Hint)
			}
		case "ecc-uncorrectable":
			if !strings.Contains(f.Hint, "-r -i 0") {
				t.Errorf("hint %q", f.Hint)
			}
		}
	}
	if NodeFindings(nil, nil) != nil || NodeFindings(&smi.Node{}, nil) != nil {
		t.Error("empty node should have no findings")
	}
}

func gpu(mod func(*smi.GPU)) smi.GPU {
	g := smi.GPU{
		Index: 0, Name: "NVIDIA A100-SXM4-80GB", Persistence: "Enabled",
		MIG: smi.Mode{Current: "Disabled", Pending: "Disabled"}, ECC: smi.Mode{Current: "Enabled", Pending: "Enabled"},
		Util:   smi.Util{GPU: 100, Memory: 10},
		Power:  smi.Power{Draw: 330, Limit: 400, DefaultLimit: 400, MaxLimit: 400},
		Clocks: smi.Clocks{SM: 1410, SMMax: 1410, Mem: 1593, MemMax: 1593},
		Temp:   smi.Temp{GPU: 60, Slowdown: 89, Shutdown: 92, Memory: 50, MemoryMax: 95},
		ECCErrors: smi.ECCErrors{Volatile: smi.ECCCounts{Correctable: 0, Uncorrectable: 0},
			Aggregate: smi.ECCCounts{Correctable: 0, Uncorrectable: 0}},
		RemappedRows: smi.Remap{Supported: true, Correctable: 0, Uncorrectable: 0},
		RetiredPages: smi.Retired{SingleBit: smi.NA, DoubleBit: smi.NA},
		PCIe:         smi.PCIe{Gen: 4, MaxGen: 4, Width: 16, MaxWidth: 16},
	}
	if mod != nil {
		mod(&g)
	}
	return g
}

func issueCodes(is []Issue) string {
	var c []string
	for _, i := range is {
		c = append(c, i.Code+"/"+i.Level.String())
	}
	return strings.Join(c, ",")
}

func TestIssues(t *testing.T) {
	cases := []struct {
		name string
		mod  func(*smi.GPU)
		want string
	}{
		{"healthy", nil, ""},
		{"PCIe gen low while idle is power saving", func(g *smi.GPU) { g.Util.GPU = 0; g.PCIe.Gen = 1 }, ""},
		{"PCIe gen low while busy", func(g *smi.GPU) { g.PCIe.Gen = 3 }, "pcie-gen/warn"},
		{"PCIe width", func(g *smi.GPU) { g.PCIe.Width = 8 }, "pcie-width/warn"},
		{"PCIe N/A", func(g *smi.GPU) { g.PCIe = smi.PCIe{Gen: smi.NA, MaxGen: smi.NA, Width: smi.NA, MaxWidth: smi.NA} }, ""},
		{"near slowdown", func(g *smi.GPU) { g.Temp.GPU = 86 }, "hot/warn"},
		{"above slowdown", func(g *smi.GPU) { g.Temp.GPU = 90 }, "hot/bad"},
		{"thermal reason replaces hot", func(g *smi.GPU) { g.Temp.GPU = 90; g.ClockEvents = []string{"hw_thermal_slowdown"} }, "thermal/bad"},
		{"sw thermal", func(g *smi.GPU) { g.ClockEvents = []string{"sw_thermal_slowdown"} }, "thermal/warn"},
		{"power brake", func(g *smi.GPU) { g.ClockEvents = []string{"hw_slowdown", "hw_power_brake_slowdown"} }, "power-brake/bad"},
		{"hw slowdown", func(g *smi.GPU) { g.ClockEvents = []string{"hw_slowdown"} }, "hw-slowdown/bad"},
		{"sw power cap is normal", func(g *smi.GPU) { g.ClockEvents = []string{"sw_power_cap"} }, "power-cap/info"},
		{"gpu idle reason ignored", func(g *smi.GPU) { g.ClockEvents = []string{"gpu_idle"} }, ""},
		{"lowered limit", func(g *smi.GPU) { g.Power.Limit = 250 }, "power-limit/warn"},
		{"volatile DBE", func(g *smi.GPU) { g.ECCErrors.Volatile.Uncorrectable = 1; g.ECCErrors.Aggregate.Uncorrectable = 3 }, "ecc-uncorrectable/bad"},
		{"lifetime DBE only", func(g *smi.GPU) { g.ECCErrors.Aggregate.Uncorrectable = 3 }, "ecc-history/warn"},
		{"ECC N/A (consumer GPU)", func(g *smi.GPU) {
			g.ECC = smi.Mode{}
			g.ECCErrors = smi.ECCErrors{Volatile: smi.ECCCounts{Correctable: smi.NA, Uncorrectable: smi.NA}, Aggregate: smi.ECCCounts{Correctable: smi.NA, Uncorrectable: smi.NA}}
		}, ""},
		{"ECC off", func(g *smi.GPU) { g.ECC = smi.Mode{Current: "Disabled", Pending: "Disabled"} }, "ecc-off/warn"},
		{"remap pending + failure", func(g *smi.GPU) { g.RemappedRows.Pending = true; g.RemappedRows.Failure = true }, "remap-failure/bad,remap-pending/warn"},
		{"retire pending", func(g *smi.GPU) { g.RetiredPages.Pending = true }, "retire-pending/warn"},
		{"recovery", func(g *smi.GPU) { g.RecoveryAction = "Reset" }, "recovery/bad"},
		{"fabric not ready", func(g *smi.GPU) { g.Fabric = smi.Fabric{State: "In Progress", Status: "N/A"} }, "fabric/bad"},
		{"fabric ok", func(g *smi.GPU) { g.Fabric = smi.Fabric{State: "Completed", Status: "Success"} }, ""},
		{"persistence off", func(g *smi.GPU) { g.Persistence = "Disabled" }, "persistence-off/warn"},
		{"persistence N/A", func(g *smi.GPU) { g.Persistence = "" }, ""},
		{"MIG on", func(g *smi.GPU) { g.MIG = smi.Mode{Current: "Enabled", Pending: "Enabled"}; g.Util.GPU = smi.NA }, "mig/info"},
		{"MIG pending", func(g *smi.GPU) { g.MIG.Pending = "Enabled" }, "mig-pending/warn"},
		{"everything N/A", func(g *smi.GPU) { *g = smi.GPU{Index: 3} }, ""},
	}
	for _, c := range cases {
		if got := issueCodes(Issues(gpu(c.mod))); got != c.want {
			t.Errorf("%s: got %q want %q", c.name, got, c.want)
		}
	}
	is := Issues(gpu(func(g *smi.GPU) { g.Index = 5; g.RemappedRows.Pending = true }))
	if !strings.Contains(is[0].Hint, "-r -i 5") {
		t.Errorf("hint should carry GPU index: %q", is[0].Hint)
	}
}

func TestLinkIssues(t *testing.T) {
	up := func(id int) smi.Link { return smi.Link{ID: id, State: "25 GB/s", Active: true, SpeedGBs: 25} }
	down := func(id int) smi.Link { return smi.Link{ID: id, State: "<inactive>"} }
	if is := LinkIssues(smi.NVLinkGPU{Links: []smi.Link{up(0), up(1)}}); len(is) != 0 {
		t.Errorf("healthy: %v", is)
	}
	if is := LinkIssues(smi.NVLinkGPU{}); len(is) != 0 {
		t.Errorf("no nvlink: %v", is)
	}
	is := LinkIssues(smi.NVLinkGPU{Index: 2, Links: []smi.Link{up(0), down(1), down(2), up(3)}})
	if issueCodes(is) != "nvlink-down/warn" || is[0].Flag != "NVL 2/4" || !strings.Contains(is[0].Detail, "link 1-2 down") {
		t.Errorf("partial down: %+v", is)
	}
	if is := LinkIssues(smi.NVLinkGPU{Links: []smi.Link{down(0), down(1)}}); issueCodes(is) != "nvlink-down/bad" {
		t.Errorf("all down: %v", issueCodes(is))
	}
	e := up(0)
	e.Errors = map[string]smi.Value{"CRC Errors": 10, "Replay Errors": 0, "Recovery Errors": 12}
	if is := LinkIssues(smi.NVLinkGPU{Links: []smi.Link{e}}); issueCodes(is) != "nvlink-errors/bad" || !strings.Contains(is[0].Detail, "10 CRC, 12 Recovery") {
		t.Errorf("errors: %+v", is)
	}
}

func TestGroupDetails(t *testing.T) {
	fs := Group([]Issue{
		{GPU: 1, Code: "hot", Level: ui.Warn, Title: "running hot", Detail: "86 C"},
		{GPU: 3, Code: "hot", Level: ui.Warn, Title: "running hot", Detail: "88 C"},
		{GPU: 4, Code: "persistence-off", Level: ui.Warn, Title: "persistence mode off", Hint: "x -i {gpu}"},
		{GPU: 5, Code: "persistence-off", Level: ui.Warn, Title: "persistence mode off", Hint: "x -i {gpu}"},
	})
	if len(fs) != 2 || fs[0].Title != "GPUs 1,3: running hot (GPU 1 86 C; GPU 3 88 C)" || fs[1].Hint != "x -i 4,5" {
		t.Errorf("group: %+v", fs)
	}
}
