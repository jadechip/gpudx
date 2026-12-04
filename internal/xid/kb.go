// Package xid explains NVIDIA Xid errors (the driver's numbered error reports in the kernel
// log, "NVRM: Xid (PCI:0000:51:00): 79, ...") and scans logs for them.
//
// The knowledge base follows NVIDIA's Xid documentation
// (https://docs.nvidia.com/deploy/xid-errors/). Entries marked Uncertain are ones whose
// exact meaning or recommended action we could not confirm; treat them as a starting point
// and check the NVIDIA page for your driver branch.
package xid

import (
	"encoding/json"
	"sort"
	"strings"

	"github.com/jadechip/gpudx/internal/ui"
)

// Action is what to do about an Xid, from least to most disruptive.
type Action int

const (
	Ignore     Action = iota // nothing to do on its own; look at what came before it
	Monitor                  // keep an eye on it; act if it repeats or grows
	RestartJob               // the job (process) died or misbehaved; the GPU is fine
	ResetGPU                 // drain the GPU's work and reset it (nvidia-smi -r) before reuse
	DrainNode                // take the node out of service; reboot / inspect hardware
	RMA                      // the GPU likely needs replacing
)

func (a Action) String() string {
	switch a {
	case Ignore:
		return "ignore"
	case Monitor:
		return "monitor"
	case RestartJob:
		return "restart job"
	case ResetGPU:
		return "reset GPU"
	case DrainNode:
		return "drain node"
	case RMA:
		return "RMA"
	}
	return "unknown"
}

// MarshalJSON writes the action as its word.
func (a Action) MarshalJSON() ([]byte, error) { return json.Marshal(a.String()) }

// Level is the colour an action deserves.
func (a Action) Level() ui.Level {
	switch a {
	case Ignore:
		return ui.Info
	case Monitor, RestartJob:
		return ui.Warn
	}
	return ui.Bad
}

// Causes.
const (
	App      = "app"
	Driver   = "driver"
	Firmware = "firmware"
	Hardware = "hardware"
	Memory   = "memory"
	NVLink   = "nvlink"
	Bus      = "pcie/bus"
	Thermal  = "thermal/power"
)

// Entry is one Xid in the knowledge base.
type Entry struct {
	Code      int      `json:"code"`
	Name      string   `json:"name"`
	Meaning   string   `json:"meaning"`
	Causes    []string `json:"causes"`
	Severity  ui.Level `json:"-"`
	Action    Action   `json:"action"`
	Advice    string   `json:"advice"`
	Uncertain bool     `json:"uncertain,omitempty"`
}

// SeverityWord is the severity as a word for JSON and tables.
func (e Entry) SeverityWord() string {
	switch e.Severity {
	case ui.Bad:
		return "critical"
	case ui.Warn:
		return "warning"
	}
	return "info"
}

// MarshalJSON adds the severity word.
func (e Entry) MarshalJSON() ([]byte, error) {
	type plain Entry
	return json.Marshal(struct {
		plain
		Severity string `json:"severity"`
	}{plain(e), e.SeverityWord()})
}

var kb = []Entry{
	{Code: 13, Name: "Graphics Engine Exception",
		Meaning:  "A GPU engine raised an exception while running a kernel: most often an illegal or out-of-range memory access or an illegal instruction in user code.",
		Causes:   []string{App, Driver, Hardware},
		Severity: ui.Warn, Action: RestartJob,
		Advice: "Usually an application bug: rerun under compute-sanitizer. If different jobs hit it on the same GPU, run `gpudx health --diag 2` on that GPU."},
	{Code: 31, Name: "GPU memory page fault",
		Meaning:  "A kernel touched GPU memory that is not mapped (an MMU fault). The log line names the faulting process; it is usually a bad pointer or use-after-free in the application.",
		Causes:   []string{App, Driver},
		Severity: ui.Warn, Action: RestartJob,
		Advice: "Look at the job's own error (\"an illegal memory access was encountered\"). Only suspect the GPU if unrelated jobs fault on it repeatedly."},
	{Code: 32, Name: "Invalid or corrupted push buffer stream",
		Meaning:  "The command stream the driver sent to the GPU arrived corrupted. This points at the driver, system memory or the PCIe bus rather than the application.",
		Causes:   []string{Driver, Bus, Hardware},
		Severity: ui.Warn, Action: RestartJob,
		Advice: "Restart the job. If it repeats, check PCIe health (link width, replay counter) with `gpudx health` and drain the node."},
	{Code: 38, Name: "Driver firmware error",
		Meaning:  "The driver hit an error in the GPU's firmware.",
		Causes:   []string{Driver, Firmware},
		Severity: ui.Bad, Action: ResetGPU,
		Advice: "Reset the GPU. If it repeats, update the driver."},
	{Code: 43, Name: "GPU stopped processing",
		Meaning:  "The driver stopped a process's GPU channel after that process hit a GPU exception (often logged together with Xid 13 or 31). The GPU itself stays healthy.",
		Causes:   []string{App, Driver},
		Severity: ui.Info, Action: RestartJob,
		Advice: "Fix or restart the job that faulted; no GPU action is needed."},
	{Code: 45, Name: "Preemptive cleanup, due to previous errors",
		Meaning:  "The driver tore down a process's GPU work, because of an earlier error or because the process was killed (Ctrl-C, OOM kill, job timeout). It is a symptom, not a cause.",
		Causes:   []string{App},
		Severity: ui.Info, Action: Ignore,
		Advice: "Look at the Xid logged just before it. On its own it only means a process ended uncleanly."},
	{Code: 48, Name: "Double Bit ECC Error (DBE)",
		Meaning:  "An uncorrectable memory error: two bits flipped in one word of GPU memory, so the data was lost and the process using it is killed. On A100 and newer the bad row is remapped at the next GPU reset.",
		Causes:   []string{Hardware, Memory},
		Severity: ui.Bad, Action: ResetGPU,
		Advice: "Drain the GPU and reset it so the row remap takes effect, then check remapped rows with `gpudx health`. A remap failure or repeated DBEs mean RMA."},
	{Code: 61, Name: "Internal micro-controller breakpoint/warning",
		Meaning:  "An internal GPU micro-controller hit a breakpoint or raised a warning.",
		Causes:   []string{Driver, Firmware},
		Severity: ui.Warn, Action: ResetGPU,
		Advice: "Reset the GPU if work on it stalls. If it repeats, update the driver and report it to NVIDIA."},
	{Code: 62, Name: "Internal micro-controller halt",
		Meaning:  "An internal GPU micro-controller halted; the GPU usually stops making progress.",
		Causes:   []string{Driver, Firmware, Thermal, Hardware},
		Severity: ui.Bad, Action: ResetGPU,
		Advice: "Reset the GPU (reboot the node if the reset fails). Check temperatures; if it repeats, update the driver."},
	{Code: 63, Name: "ECC page retirement or row remapping recording event",
		Meaning:  "After ECC errors the driver recorded a page retirement (before A100) or a row remap (A100 and newer). The change takes effect at the next GPU reset.",
		Causes:   []string{Hardware, Memory},
		Severity: ui.Warn, Action: ResetGPU,
		Advice: "Not urgent: reset the GPU when it is idle so the remap is applied, and watch the remapped-row / retired-page counts in `gpudx health`."},
	{Code: 64, Name: "ECC page retirement or row remapper recording failure",
		Meaning:  "The driver tried to retire a page or remap a row after an ECC error but could not record it, for example because the memory bank has no spare rows left.",
		Causes:   []string{Hardware, Memory},
		Severity: ui.Bad, Action: RMA,
		Advice: "Drain the GPU and check remapped_rows.failure in `gpudx health`. This usually means the GPU must be replaced."},
	{Code: 68, Name: "NVDEC0 Exception",
		Meaning:  "The video decoder engine raised an exception. Rarely relevant for training jobs.",
		Causes:   []string{App, Driver, Hardware},
		Severity: ui.Warn, Action: RestartJob,
		Advice: "Restart the video-decoding job; if it repeats across jobs, update the driver."},
	{Code: 69, Name: "Graphics Engine class error",
		Meaning:  "The graphics/compute engine received an invalid command, usually a driver or application bug.",
		Causes:   []string{Driver, App},
		Severity: ui.Warn, Action: RestartJob,
		Advice: "Restart the job; if it repeats with different applications, update the driver."},
	{Code: 74, Name: "NVLink Error",
		Meaning:  "An NVLink between GPUs (or to an NVSwitch) reported a fatal error. The log line names the link and error bits. Collectives over that link fail or hang.",
		Causes:   []string{NVLink, Hardware},
		Severity: ui.Bad, Action: ResetGPU,
		Advice: "Check `nvidia-smi nvlink -s` / `-e` for links that are down or have rising CRC/replay counters. Reset the GPUs on that link; if it happens again, drain the node and have the board checked."},
	{Code: 79, Name: "GPU has fallen off the bus",
		Meaning:  "The GPU stopped answering on PCIe and the driver can no longer reach it. Every process using it dies and nvidia-smi reports errors for it.",
		Causes:   []string{Hardware, Bus, Thermal, Driver},
		Severity: ui.Bad, Action: DrainNode,
		Advice: "Drain the node and reboot it; a GPU reset usually cannot bring it back. Check power, cooling and PCIe seating. If it happens again, RMA."},
	{Code: 92, Name: "High single-bit ECC error rate",
		Meaning:  "Correctable (single-bit) ECC errors are happening often. Data is still correct, but this can come before uncorrectable errors.",
		Causes:   []string{Hardware, Memory},
		Severity: ui.Warn, Action: Monitor,
		Advice: "Watch the ECC and remapped-row counters in `gpudx health`. Plan a reset or RMA if they keep growing."},
	{Code: 94, Name: "Contained ECC error",
		Meaning:  "An uncorrectable memory error happened, but the GPU contained it: only the application that owned that memory was affected (A100 and newer).",
		Causes:   []string{Hardware, Memory},
		Severity: ui.Warn, Action: RestartJob,
		Advice: "Restart the affected job. Reset the GPU when convenient so the row remap is applied, and watch for repeats."},
	{Code: 95, Name: "Uncontained ECC error",
		Meaning:  "An uncorrectable memory error could not be contained, so every application on this GPU is affected.",
		Causes:   []string{Hardware, Memory},
		Severity: ui.Bad, Action: ResetGPU,
		Advice: "Drain the GPU and reset it before reuse. If it happens again, RMA."},
	{Code: 109, Name: "Context Switch Timeout Error",
		Meaning:  "The GPU failed to switch between contexts in time, for example because a kernel did not yield.",
		Causes:   []string{App, Driver, Hardware},
		Severity: ui.Warn, Action: RestartJob,
		Advice: "Restart the job. If different applications trigger it, reset the GPU and update the driver."},
	{Code: 119, Name: "GSP RPC Timeout",
		Meaning:  "The GPU System Processor (the on-GPU firmware that runs the GPU on recent drivers) did not answer the driver in time. The GPU often hangs.",
		Causes:   []string{Firmware, Driver, Hardware},
		Severity: ui.Bad, Action: ResetGPU,
		Advice: "Reset the GPU, or reboot the node if the reset fails. If it repeats, update the driver."},
	{Code: 120, Name: "GSP Error",
		Meaning:  "The GPU System Processor firmware reported an error.",
		Causes:   []string{Firmware, Driver, Hardware},
		Severity: ui.Bad, Action: ResetGPU,
		Advice: "Reset the GPU, or reboot the node if the reset fails. If it repeats, update the driver."},
	{Code: 121, Name: "C2C Link Error",
		Meaning:  "An error on the chip-to-chip (C2C) link between a Grace CPU and the GPU (Grace Hopper / Grace Blackwell systems).",
		Causes:   []string{Hardware},
		Severity: ui.Warn, Action: ResetGPU, Uncertain: true,
		Advice: "Check NVIDIA's Xid page for your driver branch; if it repeats, drain the node."},
	{Code: 122, Name: "SPI PMU RPC Read Failure",
		Meaning:  "The GPU's power-management unit failed to read the board's SPI flash (which holds the VBIOS and InfoROM).",
		Causes:   []string{Hardware, Firmware},
		Severity: ui.Warn, Action: ResetGPU, Uncertain: true,
		Advice: "Reset the GPU; if it repeats, the board may need service."},
	{Code: 123, Name: "SPI PMU RPC Write Failure",
		Meaning:  "The GPU's power-management unit failed to write the board's SPI flash (which holds the VBIOS and InfoROM).",
		Causes:   []string{Hardware, Firmware},
		Severity: ui.Warn, Action: ResetGPU, Uncertain: true,
		Advice: "Reset the GPU; if it repeats, the board may need service."},
	{Code: 140, Name: "Unrecovered ECC Error",
		Meaning:  "The GPU detected a memory ECC error it could not recover from.",
		Causes:   []string{Hardware, Memory},
		Severity: ui.Bad, Action: ResetGPU, Uncertain: true,
		Advice: "Drain and reset the GPU; check remapped rows. Repeats mean RMA."},
	{Code: 143, Name: "GPU Initialization Failure",
		Meaning:  "The driver failed to initialise the GPU.",
		Causes:   []string{Hardware, Driver, Firmware},
		Severity: ui.Bad, Action: DrainNode, Uncertain: true,
		Advice: "Drain the node and reboot. If the GPU still fails to come up, RMA."},
	{Code: 144, Name: "NVLink: SAW Error", Meaning: "An NVLink unit error (SAW block) on NVLink 5 systems (Blackwell).",
		Causes: []string{NVLink, Hardware}, Severity: ui.Bad, Action: ResetGPU, Uncertain: true,
		Advice: "Check NVLink state and counters, reset the GPU; if it repeats, drain the node."},
	{Code: 145, Name: "NVLink: RLW Error", Meaning: "An NVLink unit error (RLW block) on NVLink 5 systems (Blackwell).",
		Causes: []string{NVLink, Hardware}, Severity: ui.Bad, Action: ResetGPU, Uncertain: true,
		Advice: "Check NVLink state and counters, reset the GPU; if it repeats, drain the node."},
	{Code: 146, Name: "NVLink: TLW Error", Meaning: "An NVLink unit error (TLW block) on NVLink 5 systems (Blackwell).",
		Causes: []string{NVLink, Hardware}, Severity: ui.Bad, Action: ResetGPU, Uncertain: true,
		Advice: "Check NVLink state and counters, reset the GPU; if it repeats, drain the node."},
	{Code: 147, Name: "NVLink: TREX Error", Meaning: "An NVLink unit error (TREX block) on NVLink 5 systems (Blackwell).",
		Causes: []string{NVLink, Hardware}, Severity: ui.Bad, Action: ResetGPU, Uncertain: true,
		Advice: "Check NVLink state and counters, reset the GPU; if it repeats, drain the node."},
	{Code: 148, Name: "NVLink: NVLPW_CTRL Error", Meaning: "An NVLink unit error (NVLPW_CTRL block) on NVLink 5 systems (Blackwell).",
		Causes: []string{NVLink, Hardware}, Severity: ui.Bad, Action: ResetGPU, Uncertain: true,
		Advice: "Check NVLink state and counters, reset the GPU; if it repeats, drain the node."},
	{Code: 149, Name: "NVLink: NETIR Error", Meaning: "An NVLink unit error (NETIR block) on NVLink 5 systems (Blackwell).",
		Causes: []string{NVLink, Hardware}, Severity: ui.Bad, Action: ResetGPU, Uncertain: true,
		Advice: "Check NVLink state and counters, reset the GPU; if it repeats, drain the node."},
	{Code: 150, Name: "NVLink: MSE Error", Meaning: "An NVLink unit error (MSE block) on NVLink 5 systems (Blackwell).",
		Causes: []string{NVLink, Hardware}, Severity: ui.Bad, Action: ResetGPU, Uncertain: true,
		Advice: "Check NVLink state and counters, reset the GPU; if it repeats, drain the node."},
	{Code: 154, Name: "GPU Recovery Action Changed",
		Meaning:  "The driver changed the recovery action it recommends for this GPU (R570 and newer). The message says which: None, GPU Reset Required, Node Reboot Required, Drain P2P, or Drain and Reset. nvidia-smi -q shows the same value as \"GPU Recovery Action\".",
		Causes:   []string{Driver, Hardware},
		Severity: ui.Warn, Action: ResetGPU,
		Advice: "Do what the message says (the action gpudx reports is read from it). Look at the Xid logged just before it for the underlying fault."},
}

var byCode = func() map[int]Entry {
	m := make(map[int]Entry, len(kb))
	for _, e := range kb {
		m[e.Code] = e
	}
	return m
}()

// Lookup returns the knowledge-base entry for code.
func Lookup(code int) (Entry, bool) {
	e, ok := byCode[code]
	return e, ok
}

// All returns every entry, sorted by code.
func All() []Entry {
	out := append([]Entry(nil), kb...)
	sort.Slice(out, func(i, j int) bool { return out[i].Code < out[j].Code })
	return out
}

// Unknown builds a placeholder entry for a code we do not know.
func Unknown(code int) Entry {
	return Entry{Code: code, Name: "not in gpudx's knowledge base",
		Meaning:  "gpudx has no confident description of this Xid.",
		Severity: ui.Warn, Action: Monitor, Uncertain: true,
		Advice: "Look it up at https://docs.nvidia.com/deploy/xid-errors/ for your driver branch."}
}

// Get returns the entry for code, or an Unknown placeholder.
func Get(code int) Entry {
	if e, ok := Lookup(code); ok {
		return e
	}
	return Unknown(code)
}

// ActionFor refines an event's action using its message when the code's action depends on
// it (Xid 154 says the recovery action in words).
func ActionFor(code int, detail string) Action {
	e := Get(code)
	if code == 154 {
		d := strings.ToLower(detail)
		switch {
		case strings.Contains(d, "node reboot"):
			return DrainNode
		case strings.Contains(d, "drain and reset"), strings.Contains(d, "drain p2p"):
			return DrainNode
		case strings.Contains(d, "gpu reset"):
			return ResetGPU
		case strings.Contains(d, "none"):
			return Ignore
		}
	}
	return e.Action
}
