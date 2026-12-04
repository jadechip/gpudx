package comm

import (
	"fmt"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/nccltest"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/smi"
)

// Experiment reruns one message size with changed NCCL settings to test a hypothesis.
type Experiment struct {
	Name      string             `json:"name"` // "NCCL_P2P_LEVEL=SYS"
	Env       []string           `json:"env"`
	Why       string             `json:"why"`
	Size      int64              `json:"size_bytes"`
	Command   string             `json:"command"`
	Error     string             `json:"error,omitempty"`
	BaseBusBW float64            `json:"base_busbw_gbs"` // default run at the same size
	BaseVia   nccltest.Transport `json:"base_transport"`
	BusBW     float64            `json:"busbw_gbs"`
	Via       nccltest.Transport `json:"transport"`
	Wrong     int64              `json:"wrong"`
	Speedup   float64            `json:"speedup"`
	Result    *nccltest.Result   `json:"result,omitempty"`
}

// Diagnosis is what the experiments (or, without them, the static checks) conclude.
type Diagnosis struct {
	Off         bool             `json:"off"`           // the benchmark looked off
	Why         []string         `json:"why,omitempty"` // why it looked off
	Experiments []*Experiment    `json:"experiments,omitempty"`
	NotRun      string           `json:"not_run,omitempty"` // why no experiment ran
	Planned     []string         `json:"planned,omitempty"` // what would have run (--no-try)
	Cause       string           `json:"cause,omitempty"`   // short answer to "Bottleneck?"
	CauseSev    report.Severity  `json:"cause_severity,omitempty"`
	Fix         *report.Step     `json:"fix,omitempty"`
	FixGain     float64          `json:"fix_speedup,omitempty"`
	Findings    []report.Finding `json:"-"`
}

// situation is what the planner knows besides the benchmark.
type situation struct {
	n     int
	worst string // slowest GPU-pair path among the GPUs used: NV, PIX, PXB, PHB, NODE, SYS
	nvAll bool
	p2pOK *bool // CUDA P2P OK (read and write) between every pair used
	p2p   *P2PData
	cfg   NCCLConfig
	links *LinksData
}

var kindRank = map[string]int{"NV": 1, "PIX": 2, "PXB": 3, "PHB": 4, "NODE": 5, "SYS": 6}

func situationOf(f *facts, run *BenchRun, cfg NCCLConfig) situation {
	st := situation{n: run.Options.GPUs, cfg: cfg, nvAll: run.NVLinkAll}
	if t, err := f.topology(); err == nil {
		for _, p := range t.GPUPairs() {
			if smi.GPUIndex(p.A) >= st.n || smi.GPUIndex(p.B) >= st.n {
				continue
			}
			if k, _ := smi.ConnKind(p.Conn); kindRank[k] > kindRank[st.worst] {
				st.worst = k
			}
		}
	}
	if d, err := p2pData(f); err == nil {
		st.p2p = d
		ok := d.Read.AllOK(st.n) && (d.Write == nil || d.Write.AllOK(st.n))
		st.p2pOK = &ok
	}
	if ls := linksSection(f, run.Load); ls.Data != nil {
		st.links = ls.Data.(*LinksData) // with the issues the section found
	}
	return st
}

// envValue is a setting as NCCL saw it: its own log first, then this shell's settings.
func envValue(run *BenchRun, cfg NCCLConfig, key string) string {
	if run.Result != nil {
		if v := run.Result.Log.Env(key); v != "" {
			return v
		}
	}
	for _, e := range run.Options.Env {
		if k, v, ok := strings.Cut(e, "="); ok && k == key {
			return v
		}
	}
	return cfg.Get(key)
}

func isP2P(t nccltest.Transport) bool { return t.Class == "P2P" || t.Class == "NVLS" }

// expSize picks the experiment's message size: the largest benchmarked size up to 512 MiB.
func expSize(r *nccltest.Result) int64 {
	var best int64
	for _, row := range r.Rows {
		if row.Size <= 512<<20 && row.Size > best {
			best = row.Size
		}
	}
	if best == 0 && len(r.Rows) > 0 {
		best = r.Rows[0].Size
	}
	return best
}

func sizeArg(n int64) string {
	switch {
	case n >= 1<<30 && n%(1<<30) == 0:
		return fmt.Sprintf("%dG", n>>30)
	case n >= 1<<20 && n%(1<<20) == 0:
		return fmt.Sprintf("%dM", n>>20)
	case n >= 1<<10 && n%(1<<10) == 0:
		return fmt.Sprintf("%dK", n>>10)
	}
	return fmt.Sprint(n)
}

// diagnose decides whether the benchmark looks off and, when try is set, runs the
// experiments that tell the causes apart.
func diagnose(f *facts, run *BenchRun, cfg NCCLConfig, try bool, progress func(string)) *Diagnosis {
	d := &Diagnosis{}
	if !run.Ran() {
		d.NotRun = "no benchmark"
		return d
	}
	r := run.Result
	if r.Wrong > 0 {
		d.NotRun = "the benchmark returned wrong results"
		d.Cause, d.CauseSev = fmt.Sprintf("data corruption: %d wrong results", r.Wrong), report.Bad
		return d
	}
	st := situationOf(f, run, cfg)
	t := r.MainTransport()
	interp := nccltest.Interpret(r, run.Reference)
	single := r.SingleNode()
	// Unknown P2P support (old driver without topo -p2p) is worth a try: NCCL checks CUDA
	// P2P itself, and wrong results are caught.
	canP2P := st.nvAll || st.p2pOK == nil || *st.p2pOK
	if interp.Severity == report.Warn || interp.Severity == report.Info {
		d.Why = append(d.Why, fmt.Sprintf("busbw %s GB/s is %.0f%% of the reference", trimF(r.PeakBusBW), 100*r.PeakBusBW/max(run.Reference.LimitGB, 1e-9)))
	}
	if t.Name != "" && !isP2P(t) && canP2P {
		d.Why = append(d.Why, fmt.Sprintf("NCCL used %s although P2P is possible", t.Name))
	}
	if strings.HasPrefix(t.Class, "NET") && single {
		d.Why = append(d.Why, "NCCL used the network between GPUs of one node")
	}
	d.Off = len(d.Why) > 0
	if !d.Off {
		d.NotRun = "nothing looked off"
		d.Cause, d.CauseSev = fmt.Sprintf("none found: %s GB/s busbw via %s is %.0f%% of %s", trimF(r.PeakBusBW), orDash(t.Name), 100*r.PeakBusBW/max(run.Reference.LimitGB, 1e-9), run.Reference.Desc), report.OK
		if run.Reference.LimitGB <= 0 {
			d.Cause = fmt.Sprintf("none found: %s GB/s busbw via %s", trimF(r.PeakBusBW), orDash(t.Name))
		}
		return d
	}

	// Plan: first undo settings that switch transports off, then widen the P2P level.
	var first []string
	var firstWhy []string
	if !isP2P(t) {
		if envValue(run, cfg, "NCCL_P2P_DISABLE") == "1" {
			first = append(first, "NCCL_P2P_DISABLE=0")
			firstWhy = append(firstWhy, "NCCL_P2P_DISABLE=1 is set")
		}
		if lvl := envValue(run, cfg, "NCCL_P2P_LEVEL"); lvl != "" && !strings.EqualFold(lvl, "SYS") && canP2P {
			first = append(first, "NCCL_P2P_LEVEL=SYS")
			firstWhy = append(firstWhy, "NCCL_P2P_LEVEL="+lvl+" is set")
		}
		if strings.HasPrefix(t.Class, "NET") && single && envValue(run, cfg, "NCCL_SHM_DISABLE") == "1" {
			first = append(first, "NCCL_SHM_DISABLE=0")
			firstWhy = append(firstWhy, "NCCL_SHM_DISABLE=1 is set")
		}
	}
	type plan struct {
		env []string
		why string
	}
	var plans []plan
	switch {
	case len(first) > 0:
		plans = append(plans, plan{first, strings.Join(firstWhy, " and ") + ": does undoing it bring P2P back?"})
	case !isP2P(t) && canP2P:
		plans = append(plans, plan{[]string{"NCCL_P2P_LEVEL=SYS"}, fmt.Sprintf("CUDA allows P2P but NCCL used %s: is NCCL's default P2P level (the path type it accepts) the reason?", t.Name)})
	}
	if len(plans) == 0 {
		d.NotRun = "no NCCL setting to try"
		staticCause(d, run, st)
		return d
	}
	if !try {
		for _, p := range plans {
			d.Planned = append(d.Planned, strings.Join(p.env, " "))
		}
		d.NotRun = "--no-try"
		staticCause(d, run, st)
		return d
	}
	size := expSize(r)
	base := rowAt(r, size)
	for i := 0; i < len(plans) && i < 2; i++ {
		p := plans[i]
		e := runExperiment(f, run, p.env, p.why, size, base, progress)
		d.Experiments = append(d.Experiments, e)
		// Undoing a disable did not bring P2P back, CUDA allows it: widen the level too.
		if i == 0 && len(first) > 0 && e.Error == "" && !isP2P(e.Via) && canP2P && !contains(p.env, "NCCL_P2P_LEVEL=SYS") {
			plans = append(plans, plan{append(append([]string(nil), p.env...), "NCCL_P2P_LEVEL=SYS"), "P2P is still off: does NCCL also need a wider P2P level?"})
		}
	}
	conclude(d, run, st)
	return d
}

func contains(ss []string, s string) bool {
	for _, x := range ss {
		if x == s {
			return true
		}
	}
	return false
}

func runExperiment(f *facts, run *BenchRun, env []string, why string, size int64, base *nccltest.Row, progress func(string)) *Experiment {
	o := run.Options
	o.Min, o.Max = sizeArg(size), sizeArg(size)
	o.Env = append(append([]string(nil), o.Env...), env...)
	if o.Timeout <= 0 {
		o.Timeout = 5 * time.Minute
	}
	name, args := nccltest.Command(o)
	e := &Experiment{Name: strings.Join(env, " "), Env: env, Why: why, Size: size, Command: strings.Join(append([]string{name}, args...), " "),
		BaseVia: run.Result.MainTransport()}
	if base != nil {
		e.BaseBusBW = base.Best().BusBW
	}
	if progress != nil {
		progress("experiment: " + e.Command)
	}
	res, err := nccltest.Run(f.ctx, o)
	e.Result = res
	if err != nil {
		e.Error = err.Error()
	}
	if res != nil {
		e.Via, e.Wrong = res.MainTransport(), res.Wrong
		if row := rowAt(res, size); row != nil {
			e.BusBW = row.Best().BusBW
		} else {
			e.BusBW = res.PeakBusBW
		}
	}
	if e.BaseBusBW > 0 && e.BusBW > 0 {
		e.Speedup = e.BusBW / e.BaseBusBW
	}
	return e
}

// pathWords describes where the GPUs meet, for the conclusion.
func pathWords(kind string) string {
	switch kind {
	case "NODE":
		return "only meet at the CPU's PCIe host bridges (NODE)"
	case "PHB":
		return "meet at a CPU PCIe host bridge (PHB)"
	case "SYS":
		return "are on different CPU sockets (SYS)"
	case "PXB":
		return "connect through several PCIe switches (PXB)"
	case "PIX":
		return "share a PCIe switch (PIX)"
	case "NV":
		return "are joined by NVLink"
	}
	return "are connected the way they are"
}

// undone lists the settings an experiment reverted ("NCCL_P2P_DISABLE=1") and the
// variables to unset to make that permanent.
func undone(run *BenchRun, cfg NCCLConfig, env []string) (was, keys []string) {
	for _, kv := range env {
		k, v, _ := strings.Cut(kv, "=")
		orig := envValue(run, cfg, k)
		switch {
		case strings.HasSuffix(k, "_DISABLE") && v == "0" && orig == "1":
			was, keys = append(was, k+"=1"), append(keys, k)
		case k == "NCCL_P2P_LEVEL" && orig != "" && !strings.EqualFold(orig, v):
			was = append(was, k+"="+orig)
		}
	}
	return was, keys
}

func conclude(d *Diagnosis, run *BenchRun, st situation) {
	op := run.Options.Op
	for i, e := range d.Experiments {
		last := i == len(d.Experiments)-1
		ev := []report.Evidence{
			{Source: run.Command, Measured: fmt.Sprintf("default: %s GB/s busbw at %s via %s", trimF(e.BaseBusBW), nccltest.HumanSize(e.Size), orDash(e.BaseVia.Name))},
			{Source: e.Command, Measured: fmt.Sprintf("%s: %s GB/s busbw via %s, #wrong %d", e.Name, trimF(e.BusBW), orDash(e.Via.Name), e.Wrong)},
		}
		if e.Result != nil {
			for _, le := range nccltest.LogEvidence(e.Result) {
				if strings.Contains(le.Measured, "set by environment") || strings.HasPrefix(le.Measured, "Check P2P") {
					ev = append(ev, le)
				}
			}
		}
		was, keys := undone(run, st.cfg, e.Env)
		forced := "kept NCCL off P2P"
		if strings.HasPrefix(e.BaseVia.Class, "NET") {
			forced = "forced NCCL onto TCP sockets"
		}
		gain := fmt.Sprintf("%s made %s %s faster (%s→%s GB/s) with correct results", e.Name, op, fmtX(e.Speedup), trimF(e.BaseBusBW), trimF(e.BusBW))
		sev := report.Warn
		if e.Speedup >= 2 {
			sev = report.Bad
		}
		switch {
		case e.Error != "" && e.BusBW == 0:
			d.Findings = append(d.Findings, report.Finding{Severity: report.Info, Area: "nccl",
				Title: fmt.Sprintf("Experiment %s did not run: %s", e.Name, firstLine(e.Error)), Evidence: ev})

		case e.Wrong > 0:
			d.Findings = append(d.Findings, report.Finding{Severity: report.Bad, Area: "nccl",
				Title:  fmt.Sprintf("%s gave %d WRONG results: P2P on this path corrupts data, keep NCCL's default", e.Name, e.Wrong),
				Detail: "NCCL's default kept P2P off this path for a reason here; do not export this setting", Evidence: ev})
			if d.Cause == "" {
				d.Cause, d.CauseSev = "the PCIe path between the GPUs: P2P over it returns wrong data, so NCCL must stage through host memory", report.Bad
			}

		case isP2P(e.Via) && e.Speedup >= 1.2:
			var title string
			var prev *Experiment
			if i > 0 && !isP2P(d.Experiments[i-1].Via) && d.Experiments[i-1].BusBW > 0 {
				prev = d.Experiments[i-1]
			}
			level := fmt.Sprintf("NCCL's default P2P level also excludes the path between these GPUs (they %s)", pathWords(st.worst))
			switch {
			case len(was) > 0 && prev != nil && prev.Speedup >= 1.2:
				title = fmt.Sprintf("%s %s (undoing %s alone: %s, %s faster), and %s; %s", strings.Join(was, " and "), forced, itThem(was), orDash(prev.Via.Name), fmtX(prev.Speedup), level, gain)
			case len(was) > 0 && prev != nil:
				title = fmt.Sprintf("%s %s set, but undoing %s alone changes nothing: %s; %s", strings.Join(was, " and "), isAre(was), itThem(was), level, gain)
			case len(was) > 0:
				title = strings.Join(was, " and ") + " " + forced + "; " + gain
			case st.nvAll:
				title = "NVLink was not used: NCCL picked " + orDash(e.BaseVia.Name) + "; " + gain
			default:
				title = fmt.Sprintf("NCCL skipped P2P because the GPUs %s, above NCCL's default P2P level; CUDA says P2P works here; %s", pathWords(st.worst), gain)
			}
			fix := fixStep(e, keys, st)
			d.Findings = append(d.Findings, report.Finding{Severity: sev, Area: "nccl", Title: title,
				Detail:   "NCCL's default P2P level is conservative on paths through the CPU; this benchmark shows the platform handles P2P there correctly and faster. One benchmark is evidence, not proof: confirm with your job's step time.",
				Evidence: ev, Next: []report.Step{fix}})
			d.Fix, d.FixGain = &fix, e.Speedup
			d.CauseSev = sev
			switch {
			case len(was) > 0 && prev != nil:
				d.Cause = fmt.Sprintf("NCCL configuration: %s and NCCL's default P2P level (%s GB/s; %s GB/s with P2P)", strings.Join(was, ", "), trimF(e.BaseBusBW), trimF(e.BusBW))
			case len(was) > 0:
				d.Cause = fmt.Sprintf("NCCL configuration: %s (%s GB/s; %s GB/s with P2P)", strings.Join(was, ", "), trimF(e.BaseBusBW), trimF(e.BusBW))
			default:
				d.Cause = fmt.Sprintf("NCCL configuration, not hardware: P2P skipped, data staged through host memory (%s GB/s; %s GB/s with P2P)", trimF(e.BaseBusBW), trimF(e.BusBW))
			}

		case isP2P(e.Via):
			d.Findings = append(d.Findings, report.Finding{Severity: report.Info, Area: "nccl",
				Title:    fmt.Sprintf("With %s NCCL used %s but was no faster (%s vs %s GB/s): P2P on this path doesn't help, NCCL's default is right", e.Name, e.Via.Name, trimF(e.BusBW), trimF(e.BaseBusBW)),
				Detail:   "the limit is the path itself: the GPUs " + pathWords(st.worst),
				Evidence: ev})
			if d.Cause == "" {
				d.Cause, d.CauseSev = fmt.Sprintf("the PCIe path through the CPU (GPUs %s): P2P is no faster than host memory here", pathWords(st.worst)), report.Info
			}

		case !last: // a stepping stone: the next experiment widens it
			title := fmt.Sprintf("With %s alone NCCL still used %s (%s GB/s)", e.Name, orDash(e.Via.Name), trimF(e.BusBW))
			if e.Speedup >= 1.2 {
				title += fmt.Sprintf(", %s faster than %s", fmtX(e.Speedup), orDash(e.BaseVia.Name))
			}
			detail := "NCCL's default P2P level excludes the path between these GPUs"
			if k := st.worst; k != "" {
				detail += " (they " + pathWords(k) + ")"
			}
			d.Findings = append(d.Findings, report.Finding{Severity: report.Info, Area: "nccl", Title: title, Detail: detail, Evidence: ev})

		case e.Speedup >= 1.2: // faster without P2P, e.g. shared memory back instead of sockets
			title := fmt.Sprintf("%s made %s %s faster via %s (%s→%s GB/s) with correct results", e.Name, op, fmtX(e.Speedup), orDash(e.Via.Name), trimF(e.BaseBusBW), trimF(e.BusBW))
			if len(was) > 0 {
				title = strings.Join(was, " and ") + " " + forced + "; " + title
			}
			fix := fixStep(e, keys, st)
			d.Findings = append(d.Findings, report.Finding{Severity: sev, Area: "nccl", Title: title, Evidence: ev, Next: []report.Step{fix}})
			d.Fix, d.FixGain = &fix, e.Speedup
			d.Cause, d.CauseSev = fmt.Sprintf("NCCL configuration: %s (%s GB/s; %s GB/s without)", strings.Join(was, ", "), trimF(e.BaseBusBW), trimF(e.BusBW)), sev

		default:
			d.Findings = append(d.Findings, report.Finding{Severity: report.Info, Area: "nccl",
				Title:    fmt.Sprintf("Even with %s NCCL used %s: something else keeps P2P off", e.Name, orDash(e.Via.Name)),
				Detail:   otherBlock(st),
				Evidence: ev})
		}
	}
	if d.Cause == "" {
		staticCause(d, run, st)
	}
}

func itThem(xs []string) string {
	if len(xs) > 1 {
		return "them"
	}
	return "it"
}

func isAre(xs []string) string {
	if len(xs) > 1 {
		return "are"
	}
	return "is"
}

func otherBlock(st situation) string {
	d := "look for NCCL_P2P_* settings in nccl.conf, container limits on CUDA IPC, or GPUs in different containers"
	if st.p2pOK == nil {
		d += "; or CUDA does not allow P2P between these GPUs (nvidia-smi topo -p2p r was not available to check)"
	}
	return d
}

// fixStep turns a successful experiment into the next step that makes it permanent.
func fixStep(e *Experiment, unset []string, st situation) report.Step {
	var cmds []string
	if len(unset) > 0 {
		cmds = append(cmds, "unset "+strings.Join(unset, " "))
	}
	if contains(e.Env, "NCCL_P2P_LEVEL=SYS") {
		cmds = append(cmds, "export NCCL_P2P_LEVEL=SYS")
	}
	text := "make it the job's setting (launcher env, pod spec or nccl.conf)"
	switch {
	case contains(e.Env, "NCCL_P2P_LEVEL=SYS") && !st.nvAll:
		text = "let NCCL use P2P across the CPU's host bridges for jobs on this node (validate on your platform first: P2P through some root complexes is slow or unreliable; rerun gpudx comm after changing it)"
		if len(unset) > 0 {
			text = "remove " + strings.Join(unset, ", ") + " from the job's environment and nccl.conf, and " + text
		}
	case len(unset) > 0:
		text = "remove " + strings.Join(unset, ", ") + " from the job's environment and nccl.conf"
	}
	return report.Step{Text: text, Cmd: strings.Join(cmds, "; "), Changes: true}
}

// staticCause answers "Bottleneck?" from the static checks when no experiment decided it.
func staticCause(d *Diagnosis, run *BenchRun, st situation) {
	if d.Cause != "" {
		return
	}
	r := run.Result
	t := r.MainTransport()
	if st.links != nil {
		for _, is := range st.links.Issues {
			switch is.Kind {
			case "pcie-width", "pcie-gen-load", "nvlink-down":
				d.Cause, d.CauseSev = "the links: "+is.Text, report.Warn
				return
			}
		}
	}
	switch {
	case st.nvAll && !isP2P(t):
		d.Cause, d.CauseSev = "NVLink is not used: NCCL went through "+orDash(t.Name), report.Bad
	case !isP2P(t) && st.p2pOK != nil && !*st.p2pOK:
		d.Cause, d.CauseSev = fmt.Sprintf("the platform: CUDA allows no P2P between these GPUs, so NCCL stages through host memory (%s)", orDash(t.Name)), report.Info
	case len(d.Planned) > 0:
		d.Cause, d.CauseSev = fmt.Sprintf("likely NCCL configuration: %s although P2P is possible (experiments skipped: --no-try)", orDash(t.Name)), report.Warn
	case strings.HasPrefix(t.Class, "NET") && r.Log.Nodes <= 1:
		d.Cause, d.CauseSev = "NCCL fell back to the network on one node (shared memory and P2P both off?)", report.Warn
	default:
		d.Cause, d.CauseSev = fmt.Sprintf("unexplained: %s GB/s via %s; links look healthy (other jobs on the GPUs? clocks?)", trimF(r.PeakBusBW), orDash(t.Name)), report.Warn
	}
}

func fmtX(x float64) string {
	if x < 10 {
		return fmt.Sprintf("%.1f×", x)
	}
	return fmt.Sprintf("%.0f×", x)
}

func experimentsSection(d *Diagnosis, run *BenchRun) *report.Section {
	if d == nil || !d.Off {
		return nil
	}
	s := &report.Section{ID: "experiments", Title: "Experiments"}
	s.Data = d
	if len(d.Experiments) == 0 {
		why := d.NotRun
		if len(d.Planned) > 0 {
			why += "; would have rerun one size with " + strings.Join(d.Planned, ", then ")
		}
		s.Skipped = why
		return s
	}
	s.Summary = "one size rerun with changed NCCL settings"
	for _, e := range d.Experiments {
		s.Source(e.Command)
	}
	s.Add(d.Findings...)
	t := report.NewTable("RUN", "TRANSPORT", "BUSBW", "VS DEFAULT", "WRONG")
	t.AlignRight = []int{2, 3, 4}
	first := d.Experiments[0]
	t.RowCells(report.Cell{Text: "default"}, report.Cell{Text: orDash(first.BaseVia.Name)}, report.Cell{Text: trimF(first.BaseBusBW) + " GB/s"}, report.Cell{Text: "1×"}, report.Cell{Text: "0"})
	for _, e := range d.Experiments {
		vs := report.Cell{Text: "-"}
		switch {
		case e.Speedup >= 1.2:
			vs = report.C(report.OK, fmtX(e.Speedup)+" faster")
		case e.Speedup > 0 && e.Speedup <= 0.83:
			vs = report.C(report.Warn, fmtX(1/e.Speedup)+" slower")
		case e.Speedup > 0:
			vs = report.Cell{Text: "≈ same"}
		}
		w := report.C(report.OK, "0")
		if e.Wrong > 0 {
			w = report.C(report.Bad, fmt.Sprint(e.Wrong))
		}
		bw := report.Cell{Text: trimF(e.BusBW) + " GB/s"}
		if e.Error != "" && e.BusBW == 0 {
			bw = report.C(report.Bad, "failed")
		}
		t.RowCells(report.Cell{Text: e.Name}, report.Cell{Text: orDash(e.Via.Name)}, bw, vs, w)
	}
	t.Caption = fmt.Sprintf("%s at %s on %d GPUs, best of out-of-place and in-place", run.Options.Op, nccltest.HumanSize(first.Size), run.Options.GPUs)
	s.AddTable(t)
	for _, e := range d.Experiments {
		s.Notes = append(s.Notes, "why "+e.Name+": "+e.Why)
	}
	return s
}
