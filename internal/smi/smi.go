// Package smi is gpudx's nvidia-smi backend: it runs nvidia-smi through internal/runx
// (so it works live, recorded and replayed) and parses its output into typed structs.
//
//	node, err := smi.Snapshot(ctx)      // nvidia-smi -q -x: everything about every GPU
//	samples, err := smi.Poll(ctx)       // --query-gpu CSV: fast, for live views
//	topo, err := smi.Topo(ctx)          // nvidia-smi topo -m
//	links, err := smi.NVLinks(ctx)      // nvlink -s / -gt d / -e merged
//
// Parsers are tolerant: fields nvidia-smi reports as N/A, sections older drivers do not
// have, MIG and vGPU quirks all become "unknown" (NA, "" or nil), never a panic.
package smi

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/jadechip/gpudx/internal/runx"
)

// Node is one `nvidia-smi -q -x` snapshot of every GPU on this machine.
type Node struct {
	Timestamp     string `json:"timestamp,omitempty"`
	DriverVersion string `json:"driver_version"`
	CUDAVersion   string `json:"cuda_version"`
	GPUs          []GPU  `json:"gpus"`
}

// GPU is everything gpudx uses about one GPU. Numbers are Values (NA when not reported);
// strings are "" when nvidia-smi said N/A.
type GPU struct {
	Index          int         `json:"index"`
	Name           string      `json:"name"`
	UUID           string      `json:"uuid"`
	BusID          string      `json:"bus_id"`
	Serial         string      `json:"serial,omitempty"`
	Minor          int         `json:"minor"` // /dev/nvidia<minor>; -1 when unknown
	Arch           string      `json:"architecture,omitempty"`
	Persistence    string      `json:"persistence_mode"` // Enabled / Disabled / ""
	MIG            Mode        `json:"mig_mode"`
	ECC            Mode        `json:"ecc_mode"`
	ComputeMode    string      `json:"compute_mode,omitempty"`
	PState         string      `json:"pstate,omitempty"`
	Fan            Value       `json:"fan_pct"`
	Util           Util        `json:"utilization"`
	Power          Power       `json:"power"`
	Clocks         Clocks      `json:"clocks"`
	Temp           Temp        `json:"temperature"`
	Memory         Memory      `json:"memory"`
	ClockEvents    []string    `json:"clock_events"` // active clock event (throttle) reasons, e.g. "sw_power_cap"
	ECCErrors      ECCErrors   `json:"ecc_errors"`
	RemappedRows   Remap       `json:"remapped_rows"`
	RetiredPages   Retired     `json:"retired_pages"`
	PCIe           PCIe        `json:"pcie"`
	Fabric         Fabric      `json:"fabric"`
	RecoveryAction string      `json:"recovery_action,omitempty"` // "", "Reset", "Reboot", "Drain P2P", ...
	Processes      []Process   `json:"processes"`
	MIGDevices     []MIGDevice `json:"mig_devices,omitempty"`
}

// Mode is a current / pending setting pair (MIG mode, ECC mode).
type Mode struct {
	Current string `json:"current"`
	Pending string `json:"pending,omitempty"`
}

// On reports whether the current mode is enabled.
func (m Mode) On() bool { return ModeOn(m.Current) }

// ChangePending reports whether a different mode takes effect after a reset/reboot.
func (m Mode) ChangePending() bool {
	return m.Current != "" && m.Pending != "" && !strings.EqualFold(m.Current, m.Pending)
}

// Util is percent busy as nvidia-smi reports it: GPU = "a kernel was resident", not
// "the SMs were doing useful work" (see package insight).
type Util struct {
	GPU    Value `json:"gpu_pct"`
	Memory Value `json:"memory_pct"`
}

// Power in watts.
type Power struct {
	Draw         Value `json:"draw_w"`
	Limit        Value `json:"limit_w"`
	DefaultLimit Value `json:"default_limit_w"`
	MaxLimit     Value `json:"max_limit_w"`
}

// Frac is draw / limit (NaN when unknown).
func (p Power) Frac() float64 {
	if !p.Draw.OK() || !p.Limit.OK() || p.Limit <= 0 {
		return NA.F()
	}
	return p.Draw.F() / p.Limit.F()
}

// Clocks in MHz.
type Clocks struct {
	SM     Value `json:"sm_mhz"`
	SMMax  Value `json:"sm_max_mhz"`
	Mem    Value `json:"mem_mhz"`
	MemMax Value `json:"mem_max_mhz"`
}

// Temp in degrees C. Slowdown is where the GPU starts cutting clocks, Shutdown where it
// turns itself off, MaxOperating the recommended maximum (newer drivers).
type Temp struct {
	GPU          Value `json:"gpu_c"`
	Slowdown     Value `json:"slowdown_c"`
	Shutdown     Value `json:"shutdown_c"`
	MaxOperating Value `json:"max_operating_c"`
	Memory       Value `json:"memory_c"`
	MemoryMax    Value `json:"memory_max_c"`
}

// Memory (framebuffer) in MiB.
type Memory struct {
	Total    Value `json:"total_mib"`
	Used     Value `json:"used_mib"`
	Free     Value `json:"free_mib"`
	Reserved Value `json:"reserved_mib"`
}

// ECCErrors are ECC error counts since the driver loaded (Volatile) and over the
// GPU's lifetime (Aggregate).
type ECCErrors struct {
	Volatile          ECCCounts `json:"volatile"`
	Aggregate         ECCCounts `json:"aggregate"`
	ThresholdExceeded bool      `json:"sram_threshold_exceeded"`
}

// ECCCounts sums every correctable / uncorrectable counter nvidia-smi reports (SRAM,
// DRAM, or the older single_bit / double_bit totals).
type ECCCounts struct {
	Correctable   Value `json:"correctable"`
	Uncorrectable Value `json:"uncorrectable"`
}

// Remap is HBM row remapping (A100 and newer). Pending means a remap waits for a GPU
// reset; Failure means the GPU ran out of spare rows (RMA).
type Remap struct {
	Supported     bool  `json:"supported"`
	Correctable   Value `json:"correctable"`
	Uncorrectable Value `json:"uncorrectable"`
	Pending       bool  `json:"pending"`
	Failure       bool  `json:"failure"`
}

// Retired is page retirement (pre-A100 GPUs).
type Retired struct {
	SingleBit Value `json:"single_bit"`
	DoubleBit Value `json:"double_bit"`
	Pending   bool  `json:"pending"`
}

// PCIe link state. A link below its max generation or width is a classic cause of slow
// host<->device copies (bad riser, wrong slot, BIOS setting). GPUs also drop the
// generation while idle to save power, so judge Gen under load.
type PCIe struct {
	Gen      Value `json:"gen"`
	MaxGen   Value `json:"max_gen"`
	Width    Value `json:"width"`
	MaxWidth Value `json:"max_width"`
	TxKBs    Value `json:"tx_kbs"`
	RxKBs    Value `json:"rx_kbs"`
	Replays  Value `json:"replays"`
}

// Fabric is the NVSwitch fabric state (HGX H100/B200 with fabric manager); "" elsewhere.
type Fabric struct {
	State  string `json:"state,omitempty"`
	Status string `json:"status,omitempty"`
}

// Process is a process holding GPU memory. PID is as nvidia-smi sees it: inside a
// container that is the HOST pid, which does not exist in the container's /proc.
type Process struct {
	PID      int    `json:"pid"`
	Name     string `json:"name"`
	Type     string `json:"type,omitempty"` // C (compute), G (graphics), C+G
	UsedMiB  Value  `json:"used_mib"`
	GPU      int    `json:"gpu"`
	GPUUUID  string `json:"gpu_uuid"`
	Instance string `json:"mig_instance,omitempty"` // "GI/CI" for MIG
}

// MIGDevice is one MIG slice.
type MIGDevice struct {
	Index    int   `json:"index"`
	GI       int   `json:"gpu_instance_id"`
	CI       int   `json:"compute_instance_id"`
	SMs      Value `json:"sm_count"`
	MemTotal Value `json:"memory_total_mib"`
	MemUsed  Value `json:"memory_used_mib"`
}

// ShortName drops the "NVIDIA " prefix: "A100-SXM4-80GB".
func (g GPU) ShortName() string { return ShortName(g.Name) }

// ShortName drops the "NVIDIA " / "Tesla " prefix of a product name.
func ShortName(name string) string {
	for _, p := range []string{"NVIDIA ", "Tesla "} {
		name = strings.TrimPrefix(name, p)
	}
	return name
}

// HasProcesses reports whether any process holds this GPU.
func (g GPU) HasProcesses() bool { return len(g.Processes) > 0 }

// Snapshot runs `nvidia-smi -q -x` and parses it.
func Snapshot(ctx context.Context) (*Node, error) {
	res, err := runx.Run(ctx, "nvidia-smi", "-q", "-x")
	if err != nil && !strings.Contains(res.Stdout, "<nvidia_smi_log") {
		return nil, Explain(err, res)
	}
	n, perr := ParseXML([]byte(res.Stdout))
	if perr != nil {
		return nil, &Error{What: "could not parse `nvidia-smi -q -x`: " + perr.Error(),
			Hint: "run `nvidia-smi -q -x` yourself and open an issue with its output", Err: perr}
	}
	return n, nil
}

// ParseXML parses `nvidia-smi -q -x` output.
func ParseXML(b []byte) (*Node, error) {
	root, err := parseTree(b)
	if err != nil {
		return nil, err
	}
	if root.name() != "nvidia_smi_log" {
		return nil, fmt.Errorf("unexpected root element <%s>", root.name())
	}
	n := &Node{
		Timestamp:     root.str("timestamp"),
		DriverVersion: root.str("driver_version"),
		CUDAVersion:   root.str("cuda_version"),
	}
	for i, x := range root.all("gpu") {
		n.GPUs = append(n.GPUs, parseGPU(i, x))
	}
	return n, nil
}

func parseGPU(index int, x *xnode) GPU {
	g := GPU{
		Index:       index,
		Name:        x.str("product_name"),
		UUID:        x.str("uuid"),
		BusID:       x.str("pci/pci_bus_id"),
		Serial:      x.str("serial"),
		Minor:       int(x.num("minor_number").Or(-1)),
		Arch:        x.str("product_architecture"),
		Persistence: x.str("persistence_mode"),
		MIG:         Mode{x.str("mig_mode/current_mig"), x.str("mig_mode/pending_mig")},
		ECC:         Mode{x.str("ecc_mode/current_ecc"), x.str("ecc_mode/pending_ecc")},
		ComputeMode: x.str("compute_mode"),
		PState:      x.str("performance_state"),
		Fan:         x.num("fan_speed"),
		Util: Util{
			GPU:    x.num("utilization/gpu_util"),
			Memory: x.num("utilization/memory_util"),
		},
		Power: Power{
			Draw: x.num("gpu_power_readings/instant_power_draw", "gpu_power_readings/power_draw",
				"gpu_power_readings/average_power_draw", "power_readings/power_draw",
				"power_readings/instant_power_draw", "power_readings/average_power_draw"),
			Limit: x.num("gpu_power_readings/current_power_limit", "gpu_power_readings/enforced_power_limit",
				"gpu_power_readings/power_limit", "power_readings/current_power_limit",
				"power_readings/enforced_power_limit", "power_readings/power_limit"),
			DefaultLimit: x.num("gpu_power_readings/default_power_limit", "power_readings/default_power_limit"),
			MaxLimit:     x.num("gpu_power_readings/max_power_limit", "power_readings/max_power_limit"),
		},
		Clocks: Clocks{
			SM:     x.num("clocks/sm_clock", "clocks/graphics_clock"),
			SMMax:  x.num("max_clocks/sm_clock", "max_clocks/graphics_clock"),
			Mem:    x.num("clocks/mem_clock"),
			MemMax: x.num("max_clocks/mem_clock"),
		},
		Temp: Temp{
			GPU:          x.num("temperature/gpu_temp"),
			Slowdown:     x.num("temperature/gpu_temp_slow_threshold"),
			Shutdown:     x.num("temperature/gpu_temp_max_threshold"),
			MaxOperating: x.num("temperature/gpu_temp_max_gpu_threshold"),
			Memory:       x.num("temperature/memory_temp"),
			MemoryMax:    x.num("temperature/gpu_temp_max_mem_threshold"),
		},
		Memory: Memory{
			Total:    x.num("fb_memory_usage/total"),
			Used:     x.num("fb_memory_usage/used"),
			Free:     x.num("fb_memory_usage/free"),
			Reserved: x.num("fb_memory_usage/reserved"),
		},
		Fabric: Fabric{State: x.str("fabric/state"), Status: x.str("fabric/status")},
	}
	if g.UUID == "" {
		g.UUID = x.str("uuid")
	}
	if g.BusID == "" {
		g.BusID = clean(x.attr("id"))
	}

	// Clock event (throttle) reasons: clocks_event_reasons since R535, before that
	// clocks_throttle_reasons. Keep the active ones, normalised to e.g. "sw_power_cap".
	for _, sec := range []string{"clocks_event_reasons", "clocks_throttle_reasons"} {
		for _, k := range kids(x.child(sec)) {
			name := k.name()
			for _, p := range []string{"clocks_event_reason_", "clocks_throttle_reason_"} {
				name = strings.TrimPrefix(name, p)
			}
			if strings.EqualFold(k.text(), "Active") {
				g.ClockEvents = append(g.ClockEvents, name)
			}
		}
	}

	ecc := x.child("ecc_errors")
	g.ECCErrors = ECCErrors{
		Volatile:          parseECC(ecc.child("volatile")),
		Aggregate:         parseECC(ecc.child("aggregate")),
		ThresholdExceeded: yes(ecc.raw("aggregate/sram_threshold_exceeded")),
	}

	if rr := x.child("remapped_rows"); rr != nil && len(rr.Kids) > 0 {
		g.RemappedRows = Remap{
			Supported:     true,
			Correctable:   rr.num("remapped_row_corr"),
			Uncorrectable: rr.num("remapped_row_unc"),
			Pending:       yes(rr.raw("remapped_row_pending")),
			Failure:       yes(rr.raw("remapped_row_failure")),
		}
		if !g.RemappedRows.Correctable.OK() && !g.RemappedRows.Uncorrectable.OK() &&
			isNA(rr.raw("remapped_row_pending")) {
			g.RemappedRows.Supported = false
		}
	}
	g.RetiredPages = Retired{
		SingleBit: x.num("retired_pages/multiple_single_bit_retirement/retired_count"),
		DoubleBit: x.num("retired_pages/double_bit_retirement/retired_count"),
		Pending:   yes(x.raw("retired_pages/pending_retirement")) || yes(x.raw("retired_pages/pending_blacklist")),
	}

	link := x.at("pci/pci_gpu_link_info")
	g.PCIe = PCIe{
		Gen:      link.num("pcie_gen/current_link_gen", "pcie_gen/device_current_link_gen"),
		MaxGen:   link.num("pcie_gen/max_link_gen"),
		Width:    link.num("link_widths/current_link_width"),
		MaxWidth: link.num("link_widths/max_link_width"),
		TxKBs:    x.num("pci/tx_util"),
		RxKBs:    x.num("pci/rx_util"),
		Replays:  x.num("pci/replay_counter"),
	}
	if !g.PCIe.MaxGen.OK() {
		dev, host := link.num("pcie_gen/max_device_link_gen"), link.num("pcie_gen/max_host_link_gen")
		switch {
		case dev.OK() && host.OK():
			g.PCIe.MaxGen = Value(min(dev.F(), host.F()))
		case dev.OK():
			g.PCIe.MaxGen = dev
		}
	}

	switch ra := x.str("gpu_recovery_action"); {
	case ra != "":
		g.RecoveryAction = ra
	case yes(x.raw("gpu_reset_status/reset_required")):
		g.RecoveryAction = "Reset"
	}

	for _, p := range x.child("processes").all("process_info") {
		proc := Process{
			PID:     int(p.num("pid").Or(0)),
			Name:    p.str("process_name"),
			Type:    p.str("type"),
			UsedMiB: p.num("used_memory"),
			GPU:     g.Index,
			GPUUUID: g.UUID,
		}
		if gi, ci := p.str("gpu_instance_id"), p.str("compute_instance_id"); gi != "" {
			proc.Instance = gi + "/" + ci
		}
		g.Processes = append(g.Processes, proc)
	}

	for _, m := range x.child("mig_devices").all("mig_device") {
		g.MIGDevices = append(g.MIGDevices, MIGDevice{
			Index:    int(m.num("index").Or(-1)),
			GI:       int(m.num("gpu_instance_id").Or(-1)),
			CI:       int(m.num("compute_instance_id").Or(-1)),
			SMs:      m.num("device_attributes/shared/multiprocessor_count"),
			MemTotal: m.num("fb_memory_usage/total"),
			MemUsed:  m.num("fb_memory_usage/used"),
		})
	}
	return g
}

// parseECC sums the counters of an ecc_errors/volatile or /aggregate section across the
// schema generations (sram_*/dram_* since R525ish, single_bit/double_bit before).
func parseECC(n *xnode) ECCCounts {
	c := ECCCounts{Correctable: NA, Uncorrectable: NA}
	add := func(dst *Value, v Value) {
		if !v.OK() {
			return
		}
		if !dst.OK() {
			*dst = 0
		}
		*dst += v
	}
	for _, k := range kids(n) {
		name := k.name()
		switch {
		case name == "single_bit":
			add(&c.Correctable, k.num("total"))
		case name == "double_bit":
			add(&c.Uncorrectable, k.num("total"))
		case strings.Contains(name, "uncorrectable"):
			add(&c.Uncorrectable, ParseValue(k.text()))
		case strings.Contains(name, "correctable"):
			add(&c.Correctable, ParseValue(k.text()))
		}
	}
	return c
}

func kids(n *xnode) []*xnode {
	if n == nil {
		return nil
	}
	return n.Kids
}

// Error is an nvidia-smi failure explained in plain words, with a hint on what to do.
type Error struct {
	What string // one line: what went wrong
	Hint string // what to do about it ("" if nothing useful to say)
	Err  error
}

func (e *Error) Error() string { return e.What }
func (e *Error) Unwrap() error { return e.Err }

// Explain turns a failed runx call to nvidia-smi into an *Error with a useful hint.
func Explain(err error, res runx.Result) error {
	if err == nil {
		return nil
	}
	out := res.Stdout + "\n" + res.Stderr
	e := &Error{Err: err, What: err.Error()}
	switch {
	case isNotFound(err) && runx.Replaying():
		e.What = "no recorded fixture for this command: " + err.Error()
		e.Hint = "record one on a GPU node with GPUDX_RECORD=<dir>, or unset GPUDX_FIXTURES"
	case isNotFound(err):
		e.What = "nvidia-smi not found: the NVIDIA driver is not installed here (or not on PATH)"
		e.Hint = "on a machine without GPUs, replay recorded output: GPUDX_FIXTURES=testdata/vast-a100x2 gpudx status"
	case strings.Contains(out, "Driver/library version mismatch"):
		e.What = "NVML driver/library version mismatch: the driver was upgraded but the old kernel module is still loaded"
		e.Hint = "drain the node and reboot it (or reload the nvidia kernel modules)"
	case strings.Contains(out, "couldn't communicate with the NVIDIA driver"):
		e.What = "nvidia-smi cannot talk to the NVIDIA driver (kernel module not loaded?)"
		e.Hint = "check `lsmod | grep nvidia` and `dmesg | grep -i nvrm`, then run `gpudx doctor`"
	case strings.Contains(out, "No devices were found"):
		e.What = "nvidia-smi found no GPUs"
		e.Hint = "in a container, start it with GPUs (--gpus all / NVIDIA_VISIBLE_DEVICES); on a host, check `dmesg | grep -i nvrm` for Xid or fallen-off-the-bus errors"
	case strings.Contains(out, "Insufficient Permissions"):
		e.What = "nvidia-smi: insufficient permissions"
		e.Hint = "run as root or a user in the video group"
	case strings.Contains(err.Error(), "timed out"):
		e.What = err.Error() + ": a GPU may be hung or the driver busy"
		e.Hint = "check `dmesg | grep -i xid` (or `gpudx xid`), or raise --timeout"
	default:
		if first := firstLine(res.Stdout); first != "" {
			e.What += ": " + first
		}
	}
	return e
}

func isNotFound(err error) bool { return errors.Is(err, runx.ErrNotFound) }

func firstLine(s string) string {
	s = strings.TrimSpace(s)
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		s = s[:i]
	}
	return strings.TrimSpace(s)
}
