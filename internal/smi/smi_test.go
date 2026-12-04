package smi

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/jadechip/gpudx/internal/runx"
)

const (
	vast   = "../../testdata/vast-a100x2"
	dgx    = "../../testdata/synthetic/dgx-a100x8-hang"
	hgx    = "../../testdata/synthetic/hgx-h100x8-degraded"
	v100   = "../../testdata/synthetic/pcie-v100x4-old"
	qfile  = "nvidia-smi__--query-gpu=index,uuid,utilization.gpu,power.draw,power.limit,clocks.sm,clocks.max.sm,temperature.gpu,memory.used,memory.total_--format=csv,noheader,nounits.txt"
	appsfx = "nvidia-smi__--query-compute-apps=pid,process_name,gpu_uuid,used_memory_--format=csv,noheader,nounits.txt"
)

func read(t *testing.T, dir, name string) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(dir, name))
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func parseXMLFile(t *testing.T, dir string) *Node {
	t.Helper()
	n, err := ParseXML([]byte(read(t, dir, "nvidia-smi__-q_-x.txt")))
	if err != nil {
		t.Fatal(err)
	}
	return n
}

func TestParseXMLRealA100(t *testing.T) {
	n := parseXMLFile(t, vast)
	if n.DriverVersion != "570.172.08" || n.CUDAVersion != "12.8" {
		t.Fatalf("versions: %+v", n)
	}
	if len(n.GPUs) != 2 {
		t.Fatalf("want 2 GPUs, got %d", len(n.GPUs))
	}
	g := n.GPUs[1]
	checks := []struct {
		name string
		got  any
		want any
	}{
		{"index", g.Index, 1},
		{"name", g.Name, "NVIDIA A100-SXM4-80GB"},
		{"short", g.ShortName(), "A100-SXM4-80GB"},
		{"uuid", g.UUID, "GPU-6161e0f3-67ae-555b-f069-dbe4b0f787e2"},
		{"bus", g.BusID, "00000000:57:00.0"},
		{"minor", g.Minor, 3},
		{"persistence", g.Persistence, "Enabled"},
		{"mig", g.MIG.On(), false},
		{"ecc", g.ECC.On(), true},
		{"util", g.Util.GPU, Value(100)},
		{"memutil", g.Util.Memory, Value(12)},
		{"power", g.Power.Draw, Value(388.64)},
		{"limit", g.Power.Limit, Value(400)},
		{"deflimit", g.Power.DefaultLimit, Value(400)},
		{"sm", g.Clocks.SM, Value(1410)},
		{"smmax", g.Clocks.SMMax, Value(1410)},
		{"mem clk", g.Clocks.Mem, Value(1593)},
		{"temp", g.Temp.GPU, Value(71)},
		{"slow", g.Temp.Slowdown, Value(89)},
		{"shutdown", g.Temp.Shutdown, Value(92)},
		{"memtemp", g.Temp.Memory, Value(55)},
		{"memused", g.Memory.Used, Value(4277)},
		{"memtotal", g.Memory.Total, Value(81920)},
		{"pcie gen", g.PCIe.Gen, Value(4)},
		{"pcie maxgen", g.PCIe.MaxGen, Value(4)},
		{"pcie width", g.PCIe.Width, Value(16)},
		{"pcie tx", g.PCIe.TxKBs, Value(2950)},
		{"ecc vol unc", g.ECCErrors.Volatile.Uncorrectable, Value(0)},
		{"ecc agg corr", g.ECCErrors.Aggregate.Correctable, Value(0)},
		{"remap supported", g.RemappedRows.Supported, true},
		{"remap pending", g.RemappedRows.Pending, false},
		{"retired NA", g.RetiredPages.DoubleBit.OK(), false},
		{"recovery", g.RecoveryAction, ""},
		{"fabric", g.Fabric.State, ""},
		{"events", len(g.ClockEvents), 0},
		{"procs", len(g.Processes), 1},
		{"pid", g.Processes[0].PID, 3340156},
		{"proc name (container: empty)", g.Processes[0].Name, ""},
		{"proc mem", g.Processes[0].UsedMiB, Value(4268)},
		{"proc gpu", g.Processes[0].GPU, 1},
	}
	for _, c := range checks {
		if c.got != c.want {
			t.Errorf("%s: got %v, want %v", c.name, c.got, c.want)
		}
	}
	if f := g.Power.Frac(); f < 0.97 || f > 0.98 {
		t.Errorf("power frac %v", f)
	}
}

func TestParseXMLSynthetic(t *testing.T) {
	d := parseXMLFile(t, dgx)
	if len(d.GPUs) != 8 {
		t.Fatalf("dgx: %d GPUs", len(d.GPUs))
	}
	if g := d.GPUs[5]; g.Util.GPU != 0 || g.Power.Draw != 67.3 || g.Processes[0].PID != 48216 {
		t.Errorf("dgx gpu5: %+v", g)
	}

	h := parseXMLFile(t, hgx)
	if g := h.GPUs[2]; !g.RemappedRows.Pending || g.RemappedRows.Correctable != 1 || g.ECCErrors.Aggregate.Correctable != 14 {
		t.Errorf("hgx gpu2 remap/ecc: %+v %+v", g.RemappedRows, g.ECCErrors)
	}
	if h.GPUs[0].Fabric.State != "Completed" || h.GPUs[0].Power.Limit != 700 || h.GPUs[0].Arch != "Hopper" {
		t.Errorf("hgx gpu0: %+v", h.GPUs[0])
	}

	// Old driver schema: clocks_throttle_reasons, power_readings, single/double bit ECC.
	o := parseXMLFile(t, v100)
	if o.DriverVersion != "470.256.02" || len(o.GPUs) != 4 {
		t.Fatalf("v100: %+v", o)
	}
	g0, g1, g2, g3 := o.GPUs[0], o.GPUs[1], o.GPUs[2], o.GPUs[3]
	if g0.ECCErrors.Volatile.Uncorrectable != 2 || g0.ECCErrors.Aggregate.Correctable != 37 || !g0.RetiredPages.Pending || g0.RetiredPages.DoubleBit != 1 {
		t.Errorf("v100 gpu0 ecc: %+v %+v", g0.ECCErrors, g0.RetiredPages)
	}
	if g0.RemappedRows.Supported {
		t.Errorf("v100 has no row remapping")
	}
	if g0.MIG.Current != "" || g0.MIG.On() {
		t.Errorf("v100 MIG should be N/A: %+v", g0.MIG)
	}
	if g0.Persistence != "Disabled" {
		t.Errorf("persistence %q", g0.Persistence)
	}
	if g1.Power.Limit != 150 || g1.Power.DefaultLimit != 250 || g1.Power.Draw != 148.9 {
		t.Errorf("v100 gpu1 power: %+v", g1.Power)
	}
	if strings.Join(g1.ClockEvents, ",") != "sw_power_cap" {
		t.Errorf("gpu1 events %v", g1.ClockEvents)
	}
	if g2.PCIe.Width != 8 || g2.PCIe.MaxWidth != 16 || g2.PCIe.MaxGen != 3 {
		t.Errorf("gpu2 pcie %+v", g2.PCIe)
	}
	if strings.Join(g3.ClockEvents, ",") != "hw_slowdown,hw_thermal_slowdown,sw_thermal_slowdown" {
		t.Errorf("gpu3 events %v", g3.ClockEvents)
	}
}

func TestParseXMLOddInputs(t *testing.T) {
	// MIG enabled, everything N/A, missing sections, garbage values: no panic, NA values.
	x := `<?xml version="1.0" ?>
<nvidia_smi_log>
	<driver_version>535.104.12</driver_version>
	<gpu id="00000000:19:00.0">
		<product_name>NVIDIA H100 80GB HBM3</product_name>
		<persistence_mode>Enabled</persistence_mode>
		<mig_mode><current_mig>Enabled</current_mig><pending_mig>Disabled</pending_mig></mig_mode>
		<mig_devices>
			<mig_device>
				<index>0</index>
				<gpu_instance_id>1</gpu_instance_id>
				<compute_instance_id>0</compute_instance_id>
				<device_attributes><shared><multiprocessor_count>66</multiprocessor_count></shared></device_attributes>
				<fb_memory_usage><total>40192 MiB</total><used>12 MiB</used></fb_memory_usage>
			</mig_device>
		</mig_devices>
		<uuid>GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee</uuid>
		<utilization><gpu_util>N/A</gpu_util><memory_util>[N/A]</memory_util></utilization>
		<gpu_power_readings><power_draw>[Not Supported]</power_draw><current_power_limit>700.00 W</current_power_limit></gpu_power_readings>
		<temperature><gpu_temp>weird</gpu_temp></temperature>
		<remapped_rows>N/A</remapped_rows>
		<gpu_reset_status><reset_required>Yes</reset_required></gpu_reset_status>
		<processes>
			<process_info><gpu_instance_id>1</gpu_instance_id><compute_instance_id>0</compute_instance_id><pid>4242</pid><type>C</type><process_name>python</process_name><used_memory>N/A</used_memory></process_info>
		</processes>
	</gpu>
</nvidia_smi_log>`
	n, err := ParseXML([]byte(x))
	if err != nil {
		t.Fatal(err)
	}
	g := n.GPUs[0]
	if !g.MIG.On() || !g.MIG.ChangePending() {
		t.Errorf("mig %+v", g.MIG)
	}
	if len(g.MIGDevices) != 1 || g.MIGDevices[0].SMs != 66 || g.MIGDevices[0].MemTotal != 40192 {
		t.Errorf("mig devices %+v", g.MIGDevices)
	}
	if g.Util.GPU.OK() || g.Util.Memory.OK() || g.Power.Draw.OK() || g.Temp.GPU.OK() || g.Clocks.SM.OK() {
		t.Errorf("expected NA values: %+v", g)
	}
	if g.Power.Limit != 700 {
		t.Errorf("limit %v", g.Power.Limit)
	}
	if g.BusID != "00000000:19:00.0" {
		t.Errorf("bus id from attribute: %q", g.BusID)
	}
	if g.RemappedRows.Supported {
		t.Errorf("remap N/A should be unsupported")
	}
	if g.RecoveryAction != "Reset" {
		t.Errorf("recovery %q", g.RecoveryAction)
	}
	if g.Minor != -1 {
		t.Errorf("minor %d", g.Minor)
	}
	if p := g.Processes[0]; p.Instance != "1/0" || p.UsedMiB.OK() {
		t.Errorf("proc %+v", p)
	}
	// JSON must not choke on NaN.
	if _, err := json.Marshal(n); err != nil {
		t.Fatalf("json: %v", err)
	}

	if _, err := ParseXML([]byte("<foo/>")); err == nil {
		t.Error("expected error for wrong root")
	}
	if _, err := ParseXML([]byte("Failed to initialize NVML: Driver/library version mismatch")); err == nil {
		t.Error("expected error for non-XML")
	}
	if n, err := ParseXML([]byte(`<nvidia_smi_log></nvidia_smi_log>`)); err != nil || len(n.GPUs) != 0 {
		t.Errorf("empty log: %v %v", n, err)
	}
}

func TestParseValue(t *testing.T) {
	for in, want := range map[string]float64{"58 C": 58, "332.58 W": 332.58, "16x": 16, "100 %": 100, " 4268 MiB ": 4268, "1.5e-15": 1.5e-15} {
		if got := ParseValue(in); got.F() != want {
			t.Errorf("%q: got %v want %v", in, got, want)
		}
	}
	for _, in := range []string{"N/A", "[Not Supported]", "", "Enabled", "[N/A]"} {
		if ParseValue(in).OK() {
			t.Errorf("%q should be NA", in)
		}
	}
}

func TestParseSamples(t *testing.T) {
	ss, err := ParseSamples(read(t, vast, qfile), time.Unix(0, 0))
	if err != nil {
		t.Fatal(err)
	}
	if len(ss) != 2 || ss[1].PowerW != 357.93 || ss[0].Util != 100 || ss[1].TempC != 71 || ss[0].MemTotalMiB != 81920 || ss[1].UUID != "GPU-6161e0f3-67ae-555b-f069-dbe4b0f787e2" {
		t.Errorf("samples %+v", ss)
	}
	ss, err = ParseSamples("0, GPU-x, [N/A], [N/A], 700.00, [N/A], 1980, 40, 10, 81559\n", time.Now())
	if err != nil || ss[0].Util.OK() || ss[0].PowerW.OK() || ss[0].PowerLimitW != 700 {
		t.Errorf("NA samples %+v %v", ss, err)
	}
	if _, err := ParseSamples("0, GPU-x\n", time.Now()); err == nil {
		t.Error("short row should error")
	}
	if ss, err := ParseSamples("", time.Now()); err != nil || len(ss) != 0 {
		t.Errorf("empty: %v %v", ss, err)
	}
}

func TestParseComputeApps(t *testing.T) {
	ps, err := ParseComputeApps(read(t, vast, appsfx))
	if err != nil {
		t.Fatal(err)
	}
	if len(ps) != 2 || ps[0].PID != 3340155 || ps[0].Name != "" || ps[1].UsedMiB != 4268 || ps[1].GPUUUID != "GPU-6161e0f3-67ae-555b-f069-dbe4b0f787e2" {
		t.Errorf("apps %+v", ps)
	}
	if ps, _ := ParseComputeApps("No running processes found\n"); len(ps) != 0 {
		t.Errorf("no procs: %+v", ps)
	}
}

func TestParseTopoReal(t *testing.T) {
	tp, err := ParseTopo(read(t, vast, "nvidia-smi__topo_-m.txt"))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Join(tp.Devices, ",") != "GPU0,GPU1" {
		t.Fatalf("devices %v", tp.Devices)
	}
	if c := tp.Conn("GPU0", "GPU1"); c != "NV12" {
		t.Errorf("conn %q", c)
	}
	if c := tp.Conn("GPU1", "GPU1"); c != "X" {
		t.Errorf("self %q", c)
	}
	if a := tp.Affinity["GPU1"]; a.CPUs != "0-37,76-113" || a.NUMA != "0" || a.GPUNUMA != "" {
		t.Errorf("affinity %+v", a)
	}
	if k, n := ConnKind(tp.Conn("GPU0", "GPU1")); k != "NV" || n != 12 {
		t.Errorf("kind %s %d", k, n)
	}
	if len(tp.Legend) < 7 || !strings.Contains(tp.Legend["PIX"], "single PCIe bridge") {
		t.Errorf("legend %v", tp.Legend)
	}
	if len(tp.NICs()) != 0 {
		t.Errorf("nics %v", tp.NICs())
	}
}

func TestParseTopoDGXWithNICs(t *testing.T) {
	tp, err := ParseTopo(read(t, dgx, "nvidia-smi__topo_-m.txt"))
	if err != nil {
		t.Fatal(err)
	}
	if len(tp.GPUs()) != 8 || strings.Join(tp.NICs(), ",") != "NIC0,NIC1,NIC2,NIC3" {
		t.Fatalf("devices %v", tp.Devices)
	}
	if tp.NICName("NIC2") != "mlx5_2" {
		t.Errorf("nic legend %v", tp.NICNames)
	}
	if c := tp.Conn("GPU5", "NIC2"); c != "PXB" {
		t.Errorf("GPU5-NIC2 %q", c)
	}
	if c := tp.Conn("NIC0", "GPU7"); c != "SYS" {
		t.Errorf("NIC0-GPU7 %q", c)
	}
	if a := tp.Affinity["GPU6"]; a.CPUs != "64-127,192-255" || a.NUMA != "1" {
		t.Errorf("gpu6 affinity %+v", a)
	}
	if _, ok := tp.Affinity["NIC0"]; ok {
		t.Errorf("NIC rows have no affinity")
	}
	g, c := tp.Closest("NIC1")
	if strings.Join(g, ",") != "GPU2,GPU3" || c != "PXB" {
		t.Errorf("closest to NIC1: %v %s", g, c)
	}
	if len(tp.GPUPairs()) != 28 {
		t.Errorf("pairs %d", len(tp.GPUPairs()))
	}
}

func TestParseTopoPCIeOldStyle(t *testing.T) {
	tp, err := ParseTopo(read(t, v100, "nvidia-smi__topo_-m.txt"))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Join(tp.NICs(), ",") != "mlx5_0" || tp.NICName("mlx5_0") != "mlx5_0" {
		t.Errorf("nics %v", tp.NICs())
	}
	if tp.Conn("GPU0", "GPU1") != "PIX" || tp.Conn("GPU1", "GPU2") != "SYS" {
		t.Errorf("matrix %v", tp.Matrix)
	}
	if a := tp.Affinity["GPU3"]; a.CPUs != "20-39,60-79" || a.NUMA != "1" {
		t.Errorf("affinity %+v", a)
	}
	if ConnScore("NV4") <= ConnScore("PIX") || ConnScore("PIX") <= ConnScore("PXB") || ConnScore("PHB") <= ConnScore("NODE") ||
		ConnScore("NODE") <= ConnScore("SYS") || ConnScore("SOC") != ConnScore("SYS") {
		t.Error("ConnScore ordering")
	}
	// Space-aligned output (no tabs) still parses.
	sp := "        GPU0    GPU1    CPU Affinity    NUMA Affinity\nGPU0     X      PHB     0-11    0\nGPU1    PHB      X      0-11    0\n"
	tp, err = ParseTopo(sp)
	if err != nil || tp.Conn("GPU0", "GPU1") != "PHB" || tp.Affinity["GPU1"].CPUs != "0-11" {
		t.Errorf("space-aligned: %+v %v", tp, err)
	}
	if _, err := ParseTopo("garbage"); err == nil {
		t.Error("expected error")
	}
}

func TestParseNVLinkReal(t *testing.T) {
	st := ParseNVLink(read(t, vast, "nvidia-smi__nvlink_-s.txt"))
	if len(st) != 2 || len(st[0].Links) != 12 {
		t.Fatalf("status %+v", st)
	}
	if a, tot := st[1].ActiveLinks(); a != 12 || tot != 12 {
		t.Errorf("active %d/%d", a, tot)
	}
	if bw := st[0].Bandwidth(); bw != 300 {
		t.Errorf("bw %v", bw)
	}
	gt := ParseNVLink(read(t, vast, "nvidia-smi__nvlink_-gt_d.txt"))
	if gt[0].Links[0].TxKiB != 36681557442 || gt[1].Links[11].RxKiB != 107701971351 {
		t.Errorf("counters %+v", gt[0].Links[0])
	}
	er := ParseNVLink(read(t, vast, "nvidia-smi__nvlink_-e.txt"))
	if len(er[0].Links) != 12 || er[0].Links[3].Error("CRC") != 0 || len(er[0].Links[3].Errors) != 3 {
		t.Errorf("errors %+v", er[0].Links[3])
	}
	m := MergeNVLink(MergeNVLink(st, gt), er)
	l := m[1].Links[5]
	if !l.Active || l.SpeedGBs != 25 || !l.TxKiB.OK() || l.Error("Replay") != 0 {
		t.Errorf("merged %+v", l)
	}
	if tx, rx, ok := m[0].Traffic(); !ok || tx <= 0 || rx <= 0 {
		t.Errorf("traffic %v %v", tx, rx)
	}
}

func TestParseNVLinkDegradedAndNone(t *testing.T) {
	st := ParseNVLink(read(t, hgx, "nvidia-smi__nvlink_-s.txt"))
	if a, tot := st[6].ActiveLinks(); a != 16 || tot != 18 {
		t.Errorf("gpu6 active %d/%d", a, tot)
	}
	if st[6].Links[4].Active || st[6].Links[4].State != "<inactive>" || st[0].Links[0].SpeedGBs != 26.562 {
		t.Errorf("links %+v %+v", st[6].Links[4], st[0].Links[0])
	}
	er := ParseNVLink(read(t, hgx, "nvidia-smi__nvlink_-e.txt"))
	if l := er[6].Links[3]; l.Error("CRC") != 1287 || l.Error("Replay") != 412 || l.ErrorTotal() != 1701 {
		t.Errorf("gpu6 link3 %+v", l)
	}
	none := ParseNVLink(read(t, v100, "nvidia-smi__nvlink_-s.txt"))
	if len(none) != 4 || len(none[0].Links) != 0 {
		t.Errorf("no-nvlink %+v", none)
	}
	if a, tot := none[0].ActiveLinks(); a != 0 || tot != 0 {
		t.Errorf("no links %d %d", a, tot)
	}
	// Legacy -g counters and odd error names.
	legacy := ParseNVLink("GPU 0: Tesla V100-SXM2-16GB (UUID: GPU-1)\n\t Link 0: Rx0: 1234 KBytes, Tx0: 5678 KBytes\n\t Link 1: Effective BER: 1.5e-15\n\t Link 1: Rx Errors: 3\n")
	if l := legacy[0].Links[0]; l.RxKiB != 1234 || l.TxKiB != 5678 {
		t.Errorf("legacy %+v", l)
	}
	if l := legacy[0].Links[1]; l.ErrorTotal() != 3 {
		t.Errorf("BER should not count as errors: %+v", l)
	}
}

func TestFixtureNamesFitRunx(t *testing.T) {
	// runx truncates fixture names at 180 chars; our queries must stay below that so
	// recordings replay.
	for _, args := range [][]string{
		{"--query-gpu=" + QueryFields, "--format=csv,noheader,nounits"},
		{"--query-compute-apps=" + AppsFields, "--format=csv,noheader,nounits"},
	} {
		if n := runx.FixtureName("nvidia-smi", args); len(n) >= 180 {
			t.Errorf("fixture name too long (%d): %s", len(n), n)
		}
	}
}

func TestReplaySnapshotAndExplain(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", vast)
	ctx := context.Background()
	n, err := Snapshot(ctx)
	if err != nil || len(n.GPUs) != 2 {
		t.Fatalf("snapshot %v %v", n, err)
	}
	if ss, err := Poll(ctx); err != nil || len(ss) != 2 {
		t.Fatalf("poll %v %v", ss, err)
	}
	if ps, err := ComputeApps(ctx); err != nil || len(ps) != 2 {
		t.Fatalf("apps %v %v", ps, err)
	}
	if tp, err := Topo(ctx); err != nil || len(tp.GPUs()) != 2 {
		t.Fatalf("topo %v %v", tp, err)
	}
	links, err := NVLinks(ctx)
	if err != nil || len(links) != 2 || !links[0].Links[0].TxKiB.OK() || links[0].Links[0].Error("CRC") != 0 {
		t.Fatalf("nvlinks %+v %v", links, err)
	}

	t.Setenv("GPUDX_FIXTURES", t.TempDir())
	_, err = Snapshot(ctx)
	var e *Error
	if err == nil || !asError(err, &e) || !strings.Contains(e.What, "fixture") {
		t.Fatalf("want explained missing-fixture error, got %v", err)
	}
}

func asError(err error, e **Error) bool {
	x, ok := err.(*Error)
	if ok {
		*e = x
	}
	return ok
}
