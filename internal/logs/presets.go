package logs

import (
	"fmt"
	"regexp"
	"sort"
	"strings"
)

// Preset is a named regular expression for a question engineers ask of job logs.
type Preset struct {
	Name    string `json:"name"`
	Regex   string `json:"regex"`
	Meaning string `json:"meaning"`
}

// Presets are the built-in patterns for `logs search -p NAME`.
var Presets = []Preset{
	{"timeout", `Watchdog caught collective operation timeout|ran for \d+ milliseconds before timing out|Timeout at collective|(?i:timed out)|TimeoutError|DistStoreError|Socket Timeout|RendezvousTimeoutError|\bwait timeout\b`,
		"collective and store timeouts: the NCCL watchdog firing, rendezvous/store timeouts"},
	{"culprit", `didn't join collective|joined but didn't finish|lagging/dead/mismatched ranks|Not all ranks joining collective|missing ranks|\bFAULT\b`,
		"desync-report lines naming the rank that never joined a collective (the culprit, usually quiet)"},
	{"restarts", `Worker group FAILED|will restart worker group|Restarting worker group|Rendezvous'ing worker group|Starting worker group|failed \(exitcode|closing signal|attempt=\d+|(?i:resum\w* from .*checkpoint)|Root Cause|\.py FAILED`,
		"torchrun lifecycle: worker failures, SIGTERMs to the rest of the gang, restarts, resumes, final verdict"},
	{"transport", ` via (?:P2P|SHM|NET|COLLNET|NVLS)|Using network|NET/IB|NET/Socket|GDRDMA|NCCL_(?:P2P|SHM|IB|NET|SOCKET)_\w+|Connected all (?:rings|trees)`,
		"how NCCL moves data: P2P (NVLink/PCIe), SHM (host memory), NET/Socket (TCP), NET/IB (RDMA)"},
	{"identity", `ncclCommInitRank\w*.*\brank \d+ nranks|\bnRanks \d+ nNodes|\bworld=\d+|LOCAL_RANK|CUDA_VISIBLE_DEVICES|\bbusId [0-9a-f]+`,
		"who runs where: rank, node, local rank, CUDA device and PCI bus id"},
	{"errors", `\b(?:Error|ERROR|Exception|Traceback|FAILED|Fatal|FATAL|Aborted|abort\(\))\b|\w(?:Error|Exception)\b|exiting with error|^\[?[EF]\d{4} |\]:\[[EF]\d{4} |^\[rank\d+\]:\[[EF]|NCCL WARN|exitcode: -?[1-9]`,
		"errors, exceptions, tracebacks, E/F-level glog lines and non-zero exits"},
	{"xid", `NVRM: Xid|\bXid\b`,
		"NVIDIA driver Xid events (GPU faults); look a code up with: gpudx xid CODE"},
	{"oom", `(?i:out of memory)|OutOfMemoryError|oom-kill|oom_kill|Killed process \d+|Cannot allocate memory`,
		"GPU and host out-of-memory: CUDA OOM, NCCL allocation failures, the kernel OOM killer"},
	{"nccl-warn", `NCCL WARN|nccl(?:RemoteError|SystemError|InternalError|UnhandledCudaError|InvalidUsage|InvalidArgument)|NCCL error`,
		"NCCL warnings and error codes (ncclRemoteError: a peer died or the network failed)"},
	{"stale-signal", `Observed flight recorder dump signal|Last enqueued NCCL work: -1|Terminating the process after attempting to dump debug info|Heartbeat monitor timed out|watchdog got stuck`,
		"a stale Flight Recorder dump signal after a restart, and the heartbeat-monitor kill it causes 480 s later"},
	{"stacks", `most recent call first|^Thread 0x|^Current thread 0x|^\s*File ".*", line \d+`,
		"Python stack dumps (faulthandler, tracebacks): where each process was"},
	{"progress", `(?i:\b(?:step|iter(?:ation)?)[ =:]*\d+\b.*\bloss\b)`,
		"training progress lines (step/iter N ... loss): find the last step before a hang"},
}

// PresetByName finds a preset.
func PresetByName(name string) (Preset, bool) {
	for _, p := range Presets {
		if p.Name == name {
			return p, true
		}
	}
	return Preset{}, false
}

// presetNames lists presets for error messages and help.
func presetNames() string {
	var n []string
	for _, p := range Presets {
		n = append(n, p.Name)
	}
	sort.Strings(n)
	return strings.Join(n, ", ")
}

// BuildPattern combines a user pattern and presets into one RE2 regexp.
func BuildPattern(pattern string, fixed, ignoreCase bool, presets []string) (*regexp.Regexp, error) {
	var parts []string
	if pattern != "" {
		p := pattern
		if fixed {
			p = regexp.QuoteMeta(p)
		}
		if ignoreCase {
			p = "(?i:" + p + ")"
		}
		if _, err := regexp.Compile(p); err != nil {
			return nil, fmt.Errorf("bad pattern %q: %v (use -F to search for it literally)", pattern, err)
		}
		parts = append(parts, "(?:"+p+")")
	}
	for _, name := range presets {
		for _, n := range strings.Split(name, ",") {
			n = strings.TrimSpace(n)
			if n == "" {
				continue
			}
			pr, ok := PresetByName(n)
			if !ok {
				return nil, fmt.Errorf("unknown preset %q (have: %s; see gpudx logs presets)", n, presetNames())
			}
			r := pr.Regex
			if ignoreCase {
				r = "(?i:" + r + ")"
			}
			parts = append(parts, "(?m:"+r+")")
		}
	}
	if len(parts) == 0 {
		return nil, fmt.Errorf("give a PATTERN or at least one -p PRESET (see gpudx logs presets)")
	}
	return regexp.Compile(strings.Join(parts, "|"))
}
