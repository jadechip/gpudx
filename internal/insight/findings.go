package insight

import (
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
)

// Finding is one conclusion about the node, ready to print as a ui.Finding headline
// with a one-line explanation and a next step.
type Finding struct {
	Level ui.Level `json:"-"`
	Code  string   `json:"code"` // stable identifier, e.g. "odd-one-out", "thermal"
	GPUs  []int    `json:"gpus,omitempty"`
	Title string   `json:"title"`
	Why   string   `json:"why,omitempty"`
	Hint  string   `json:"hint,omitempty"`
}

// MarshalJSON adds the level as a word.
func (f Finding) MarshalJSON() ([]byte, error) {
	type plain Finding
	return json.Marshal(struct {
		plain
		Level string `json:"level"`
	}{plain(f), f.Level.String()})
}

// Issue is one per-GPU condition worth flagging. Flag is the short tag for tables.
type Issue struct {
	GPU    int      `json:"gpu"`
	Code   string   `json:"code"`
	Level  ui.Level `json:"-"`
	Flag   string   `json:"flag"`
	Title  string   `json:"title"`
	Detail string   `json:"detail,omitempty"`
	Why    string   `json:"why,omitempty"`
	Hint   string   `json:"hint,omitempty"`
}

// MarshalJSON adds the level as a word.
func (i Issue) MarshalJSON() ([]byte, error) {
	type plain Issue
	return json.Marshal(struct {
		plain
		Level string `json:"level"`
	}{plain(i), i.Level.String()})
}

// NodeFindings looks at a whole node: activity across GPUs (odd one out, spinning),
// then hardware issues on each GPU grouped across GPUs, then NVLink issues (links may
// be nil). Sorted most severe first.
func NodeFindings(n *smi.Node, links []smi.NVLinkGPU) []Finding {
	if n == nil || len(n.GPUs) == 0 {
		return nil
	}
	rs := make([]Reading, len(n.GPUs))
	vs := make([]Verdict, len(n.GPUs))
	for i, g := range n.GPUs {
		rs[i] = ReadingOf(g)
		vs[i] = Classify(rs[i])
	}
	fs := Peers(rs, vs)
	var issues []Issue
	for _, g := range n.GPUs {
		issues = append(issues, Issues(g)...)
	}
	for _, l := range links {
		issues = append(issues, LinkIssues(l)...)
	}
	fs = append(fs, Group(issues)...)
	Sort(fs)
	return fs
}

// Sort orders findings for reading: problems first (Bad, Warn), then the main answer
// (Good), then context (Info). Stable within a level.
func Sort(fs []Finding) {
	sort.SliceStable(fs, func(i, j int) bool { return rank(fs[i].Level) > rank(fs[j].Level) })
}

func rank(l ui.Level) int {
	switch l {
	case ui.Bad:
		return 4
	case ui.Warn:
		return 3
	case ui.Good:
		return 2
	case ui.Info:
		return 1
	}
	return 0
}

// Group merges the same issue on several GPUs into one finding ("GPUs 0-3: persistence
// mode off") so an 8-GPU node does not print 8 identical lines.
func Group(issues []Issue) []Finding {
	type key struct {
		code string
		lvl  ui.Level
	}
	var order []key
	groups := map[key][]Issue{}
	for _, is := range issues {
		k := key{is.Code, is.Level}
		if _, ok := groups[k]; !ok {
			order = append(order, k)
		}
		groups[k] = append(groups[k], is)
	}
	var out []Finding
	for _, k := range order {
		g := groups[k]
		var gpus []int
		details := map[string]bool{}
		var parts []string
		for _, is := range g {
			gpus = append(gpus, is.GPU)
			if is.Detail != "" {
				details[is.Detail] = true
				parts = append(parts, fmt.Sprintf("GPU %d %s", is.GPU, is.Detail))
			}
		}
		ids := make([]string, len(gpus))
		for i, x := range gpus {
			ids[i] = strconv.Itoa(x)
		}
		f := Finding{Level: k.lvl, Code: k.code, GPUs: gpus, Why: g[0].Why,
			Hint: strings.ReplaceAll(g[0].Hint, "{gpu}", strings.Join(ids, ","))}
		f.Title = GPUList(gpus) + ": " + g[0].Title
		switch {
		case len(details) == 1 && g[0].Detail != "":
			f.Title += " (" + g[0].Detail + ")"
		case len(details) > 1:
			f.Title += " (" + strings.Join(parts, "; ") + ")"
		}
		out = append(out, f)
	}
	return out
}

// Issues checks one GPU for hardware and configuration problems.
func Issues(g smi.GPU) []Issue {
	var out []Issue
	add := func(code string, lvl ui.Level, flag, title, detail, why, hint string) {
		out = append(out, Issue{GPU: g.Index, Code: code, Level: lvl, Flag: flag, Title: title, Detail: detail, Why: why, Hint: hint})
	}
	defer func() {
		for i := range out {
			out[i].Hint = strings.ReplaceAll(out[i].Hint, "{gpu}", strconv.Itoa(g.Index))
		}
	}()
	drain := "drain the node, then reset the GPU (`sudo nvidia-smi -r -i {gpu}`) or reboot; `gpudx health` for the full verdict"

	if g.RecoveryAction != "" {
		add("recovery", ui.Bad, "RESET", "driver asks for recovery: "+g.RecoveryAction, "",
			"the GPU is in a state only a reset/reboot clears; jobs on it will fail or hang", drain)
	}
	if st := g.Fabric.State; st != "" && !strings.EqualFold(st, "Completed") {
		add("fabric", ui.Bad, "FABRIC", "NVSwitch fabric not ready", st+" / "+g.Fabric.Status,
			"until the fabric is up, NVLink P2P through NVSwitch is unavailable (NCCL falls back or fails)",
			"check nvidia-fabricmanager: `systemctl status nvidia-fabricmanager`")
	} else if s := g.Fabric.Status; st != "" && s != "" && !strings.EqualFold(s, "Success") {
		add("fabric", ui.Bad, "FABRIC", "NVSwitch fabric registration failed", s,
			"NVLink P2P through NVSwitch is unavailable", "check nvidia-fabricmanager logs")
	}

	vol, agg := g.ECCErrors.Volatile.Uncorrectable, g.ECCErrors.Aggregate.Uncorrectable
	switch {
	case vol > 0:
		add("ecc-uncorrectable", ui.Bad, "ECC", "uncorrectable ECC errors since the driver loaded",
			fmt.Sprintf("%.0f volatile, %s lifetime", vol.F(), num(agg)),
			"data on this GPU may be corrupt; CUDA contexts using it are killed (Xid 48/63/94/95)", drain)
	case agg > 0:
		add("ecc-history", ui.Warn, "ECC*", "uncorrectable ECC errors in the GPU's lifetime", fmt.Sprintf("%.0f", agg.F()),
			"none since the driver loaded, but this GPU has a history; watch it", "`gpudx health` and `gpudx xid` for recent errors")
	}
	if g.ECCErrors.ThresholdExceeded {
		add("ecc-threshold", ui.Bad, "ECC-RMA", "SRAM ECC error threshold exceeded", "",
			"NVIDIA's criterion for replacing the GPU", "open an RMA with the GPU serial "+g.Serial)
	}
	if g.ECC.Current != "" && smi.ModeOff(g.ECC.Current) {
		add("ecc-off", ui.Warn, "ECC-OFF", "ECC disabled", "", "memory errors go undetected and silently corrupt training",
			"`sudo nvidia-smi -e 1` then reboot")
	}
	if g.ECC.ChangePending() {
		add("ecc-pending", ui.Info, "ECC→", "ECC mode change pending", g.ECC.Current+" → "+g.ECC.Pending,
			"takes effect after a reboot", "")
	}
	rr := g.RemappedRows
	if rr.Failure {
		add("remap-failure", ui.Bad, "REMAP!", "HBM row remapping failed", "",
			"no spare rows left: the GPU will keep hitting memory errors (RMA)", "replace the GPU; serial "+g.Serial)
	}
	if rr.Pending {
		add("remap-pending", ui.Warn, "REMAP", "HBM row remap pending", fmt.Sprintf("%s correctable, %s uncorrectable remaps", num(rr.Correctable), num(rr.Uncorrectable)),
			"a faulty memory row is marked for replacement; it only takes effect after a GPU reset", drain)
	}
	if g.RetiredPages.Pending {
		add("retire-pending", ui.Warn, "RETIRE", "page retirement pending", "",
			"memory pages with errors are retired only after a GPU reset", drain)
	}

	ev := map[string]bool{}
	for _, e := range g.ClockEvents {
		ev[e] = true
	}
	cool := "check airflow, fans and inlet temperature; `nvidia-smi -q -d PERFORMANCE,TEMPERATURE`"
	if ev["hw_thermal_slowdown"] {
		add("thermal", ui.Bad, "THERMAL", "HW thermal slowdown: clocks cut because the GPU is too hot", clocks(g),
			"a throttled GPU slows every rank that waits for it in each collective", cool)
	} else if ev["sw_thermal_slowdown"] {
		add("thermal", ui.Warn, "THERMAL", "SW thermal slowdown: driver lowering clocks to cool down", clocks(g),
			"a throttled GPU slows every rank that waits for it", cool)
	}
	if ev["hw_power_brake_slowdown"] {
		add("power-brake", ui.Bad, "PWR-BRAKE", "HW power brake: an external signal (PSU / chassis) is cutting clocks", clocks(g),
			"usually a power supply or BMC problem; affects the whole node", "check PSUs and BMC/IPMI event logs")
	} else if ev["hw_slowdown"] && !ev["hw_thermal_slowdown"] {
		add("hw-slowdown", ui.Bad, "HW-SLOW", "HW slowdown: clocks cut by hardware", clocks(g),
			"caused by overheating or power-supply events", "check `nvidia-smi -q -d PERFORMANCE` and BMC logs")
	}
	lim, def := g.Power.Limit, g.Power.DefaultLimit
	switch {
	case lim > 0 && def > 0 && lim.F() < def.F()*0.97:
		d := fmt.Sprintf("%.0f W, default %.0f W", lim.F(), def.F())
		if ev["sw_power_cap"] {
			d += ", capping clocks now"
		}
		add("power-limit", ui.Warn, "PWR-LIM", "power limit lowered", d,
			"someone ran `nvidia-smi -pl`; this GPU will be slower than its peers",
			fmt.Sprintf("restore with `sudo nvidia-smi -i {gpu} -pl %.0f`", def.F()))
	case ev["sw_power_cap"]:
		add("power-cap", ui.Info, "PWR-CAP", "at its power limit (SW power cap)", clocks(g),
			"clocks reduced to stay within the limit; normal under heavy load", "")
	}

	t := g.Temp
	thermal := ev["hw_thermal_slowdown"] || ev["sw_thermal_slowdown"]
	switch {
	case thermal: // already reported, with the clocks it costs
	case t.GPU.OK() && t.Slowdown > 0 && t.GPU >= t.Slowdown:
		add("hot", ui.Bad, "HOT", "at or above its slowdown temperature", fmt.Sprintf("%.0f C, slowdown %.0f C", t.GPU.F(), t.Slowdown.F()),
			"the GPU is cutting clocks to protect itself", cool)
	case t.GPU.OK() && t.Slowdown > 0 && t.GPU >= t.Slowdown-5:
		add("hot", ui.Warn, "HOT", "running hot, close to its slowdown temperature", fmt.Sprintf("%.0f C, slowdown %.0f C", t.GPU.F(), t.Slowdown.F()),
			"a few more degrees and it will throttle", cool)
	case t.GPU.OK() && !(t.Slowdown > 0) && t.MaxOperating > 0 && t.GPU >= t.MaxOperating:
		add("hot", ui.Warn, "HOT", "above its recommended max operating temperature", fmt.Sprintf("%.0f C, max %.0f C", t.GPU.F(), t.MaxOperating.F()),
			"expect throttling", cool)
	}
	if t.Memory.OK() && t.MemoryMax > 0 && t.Memory >= t.MemoryMax-5 {
		add("hot-mem", ui.Warn, "HBM-HOT", "memory running hot", fmt.Sprintf("%.0f C, max %.0f C", t.Memory.F(), t.MemoryMax.F()),
			"HBM throttles before the GPU core does", cool)
	}

	p := g.PCIe
	reseat := "check the slot, riser and BIOS PCIe settings; compare with `sudo lspci -vv -s " + shortBus(g.BusID) + " | grep LnkSta`"
	if p.Width > 0 && p.MaxWidth > 0 && p.Width < p.MaxWidth {
		add("pcie-width", ui.Warn, fmt.Sprintf("PCIe x%.0f", p.Width.F()), "PCIe link narrower than supported", fmt.Sprintf("x%.0f of x%.0f", p.Width.F(), p.MaxWidth.F()),
			"host<->GPU copies (data loading, checkpoints, NCCL over PCIe) get a fraction of the bandwidth", reseat)
	}
	if busy := g.Util.GPU.OK() && g.Util.GPU >= Value(IdleUtilMax); busy && p.Gen > 0 && p.MaxGen > 0 && p.Gen < p.MaxGen {
		add("pcie-gen", ui.Warn, fmt.Sprintf("PCIe G%.0f", p.Gen.F()), "PCIe link below its max generation while busy", fmt.Sprintf("Gen%.0f of Gen%.0f", p.Gen.F(), p.MaxGen.F()),
			"each generation halves bandwidth (idle GPUs downshift on purpose, busy ones should not)", reseat)
	}

	if smi.ModeOff(g.Persistence) {
		add("persistence-off", ui.Warn, "PM-OFF", "persistence mode off", "",
			"the driver tears GPU state down whenever no process holds it: slow CUDA start-up, and clocks/limits can reset",
			"`sudo nvidia-smi -pm 1` or run nvidia-persistenced (`gpudx setup` can do it)")
	}
	if g.MIG.On() {
		add("mig", ui.Info, "MIG", "MIG enabled", plural(len(g.MIGDevices), "1 slice", "%d slices"),
			"processes see MIG slices: per-GPU utilization is not reported and slices cannot use NVLink P2P",
			"`nvidia-smi mig -lgi` lists the GPU instances")
	}
	if g.MIG.ChangePending() {
		add("mig-pending", ui.Warn, "MIG→", "MIG mode change pending", g.MIG.Current+" → "+g.MIG.Pending,
			"takes effect after a GPU reset", "drain, then `sudo nvidia-smi -r -i {gpu}`")
	}
	return out
}

// Value is re-exported for brevity in comparisons.
type Value = smi.Value

// LinkIssues checks one GPU's NVLinks: inactive links and error counters.
func LinkIssues(l smi.NVLinkGPU) []Issue {
	var out []Issue
	active, total := l.ActiveLinks()
	hint := "`gpudx nvlink` for per-link detail; reset the GPU, or reseat/replace it if links stay down"
	switch {
	case total > 0 && active == 0:
		out = append(out, Issue{GPU: l.Index, Code: "nvlink-down", Level: ui.Bad, Flag: "NVL-DOWN", Title: "all NVLinks down",
			Detail: fmt.Sprintf("0 of %d active", total), Why: "GPU<->GPU traffic falls back to PCIe or host memory: collectives get much slower", Hint: hint})
	case active < total:
		var down []int
		for _, k := range l.Links {
			if k.State != "" && !k.Active {
				down = append(down, k.ID)
			}
		}
		out = append(out, Issue{GPU: l.Index, Code: "nvlink-down", Level: ui.Warn, Flag: fmt.Sprintf("NVL %d/%d", active, total),
			Title: "NVLinks inactive", Detail: fmt.Sprintf("%d of %d active, link %s down", active, total, ui.Ranks(down)),
			Why: "less GPU<->GPU bandwidth; NCCL's ring/tree through this GPU becomes the bottleneck", Hint: hint})
	}
	var parts []string
	var bad []int
	sum := map[string]float64{}
	for _, k := range l.Links {
		if k.ErrorTotal() > 0 {
			bad = append(bad, k.ID)
			for name, v := range k.Errors {
				if v.OK() && v > 0 && strings.Contains(strings.ToLower(name), "error") {
					sum[strings.TrimSuffix(strings.TrimSuffix(name, " Errors"), " Error")] += v.F()
				}
			}
		}
	}
	if len(bad) > 0 {
		keys := make([]string, 0, len(sum))
		for k := range sum {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			parts = append(parts, fmt.Sprintf("%.0f %s", sum[k], k))
		}
		lvl := ui.Warn
		if sum["Recovery"] > 0 && sum["Recovery"] >= 10 {
			lvl = ui.Bad
		}
		out = append(out, Issue{GPU: l.Index, Code: "nvlink-errors", Level: lvl, Flag: "NVL-ERR", Title: "NVLink errors",
			Detail: strings.Join(parts, ", ") + " on link " + ui.Ranks(bad),
			Why:    "CRC/replay errors mean retransmissions (lost bandwidth); recovery errors mean the link went down and retrained",
			Hint:   "watch whether counters grow with `gpudx nvlink`; a link that keeps erroring needs a reseat or RMA"})
	}
	return out
}

func num(v smi.Value) string {
	if !v.OK() {
		return "?"
	}
	return fmt.Sprintf("%.0f", v.F())
}

func clocks(g smi.GPU) string {
	if g.Clocks.SM.OK() && g.Clocks.SMMax.OK() {
		return fmt.Sprintf("SM %.0f of %.0f MHz", g.Clocks.SM.F(), g.Clocks.SMMax.F())
	}
	return ""
}

// shortBus turns "00000000:51:00.0" into "51:00.0" (what lspci -s wants).
func shortBus(b string) string {
	if i := strings.Index(b, ":"); i >= 0 && strings.Count(b, ":") == 2 {
		return b[i+1:]
	}
	return b
}
