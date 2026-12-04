package gpucmd

import (
	"context"
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/spf13/cobra"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/insight"
	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
)

// NewStatusCommand builds `gpudx status`.
func NewStatusCommand() *cobra.Command {
	var wide bool
	cmd := &cobra.Command{
		Use:   "status",
		Short: "Every GPU at a glance: what it is doing and what looks wrong",
		Long: `Show every GPU on this node: utilization, power, clocks, temperature, memory, what the
GPU is actually doing, and flags for anything that deserves a look.

ACTIVITY is gpudx's reading of utilization together with power:
  compute  kernels running and drawing real power
  spin?    100% "utilization" at low power: kernels resident but not computing,
           typically a rank waiting inside an NCCL collective
  idle     no kernels (a warning when a process still holds the GPU)

Findings at the top compare GPUs with each other (the odd one out in a hang, a
straggler, a power outlier) and check hardware state: throttling, temperature, ECC
and row remapping, PCIe link width/generation, NVLink, persistence mode, MIG.`,
		Example: `  gpudx status
  gpudx status --wide       # add PCIe, ECC, remapping, persistence and clock reasons
  gpudx status --json | jq '.gpus[] | {index, activity: .activity.activity}'
  GPUDX_FIXTURES=testdata/vast-a100x2 gpudx status   # replay a recording, no GPU needed`,
		GroupID: app.GroupGPU,
		Args:    cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			return runStatus(cmd.Context(), wide)
		},
	}
	cmd.Flags().BoolVarP(&wide, "wide", "w", false, "also show PCIe, ECC, row remapping, persistence and clock event reasons")
	return cmd
}

// GPUStatus is one GPU in `status --json`: the raw snapshot plus gpudx's reading of it.
type GPUStatus struct {
	smi.GPU
	Activity insight.Verdict `json:"activity"`
	Issues   []insight.Issue `json:"issues"`
	NVLinks  *linkSummary    `json:"nvlinks,omitempty"`
}

type linkSummary struct {
	Active int `json:"active"`
	Total  int `json:"total"`
}

// ProcRow is one GPU process in `status --json`.
type ProcRow struct {
	PID     int     `json:"pid"`
	Name    string  `json:"name"`
	GPU     int     `json:"gpu"`
	UUID    string  `json:"gpu_uuid"`
	UsedMiB float64 `json:"used_mib"`
	Visible bool    `json:"visible_locally"`
}

// StatusReport is `gpudx status --json`.
type StatusReport struct {
	DriverVersion string            `json:"driver_version"`
	CUDAVersion   string            `json:"cuda_version"`
	Container     containerInfo     `json:"container"`
	Findings      []insight.Finding `json:"findings"`
	GPUs          []GPUStatus       `json:"gpus"`
	Processes     []ProcRow         `json:"processes"`
}

// buildStatus gathers a snapshot (plus NVLink state when available) and analyses it.
func buildStatus(ctx context.Context) (*StatusReport, *smi.Node, error) {
	type nv struct {
		g   []smi.NVLinkGPU
		err error
	}
	st, er := make(chan nv, 1), make(chan nv, 1)
	go func() { g, err := smi.NVLinkStatus(ctx); st <- nv{g, err} }()
	go func() { g, err := smi.NVLinkErrors(ctx); er <- nv{g, err} }()
	n, err := smi.Snapshot(ctx)
	links, errs := <-st, <-er
	if err != nil {
		return nil, nil, err
	}
	var nvl []smi.NVLinkGPU
	if links.err == nil {
		nvl = links.g
		if errs.err == nil {
			nvl = smi.MergeNVLink(nvl, errs.g)
		}
	}
	rep := &StatusReport{
		DriverVersion: n.DriverVersion, CUDAVersion: n.CUDAVersion,
		Container: detectContainer(),
		Findings:  insight.NodeFindings(n, nvl),
	}
	for _, g := range n.GPUs {
		st := GPUStatus{GPU: g, Activity: insight.Classify(insight.ReadingOf(g)), Issues: insight.Issues(g)}
		for _, l := range nvl {
			if l.Index == g.Index {
				st.Issues = append(st.Issues, insight.LinkIssues(l)...)
				if a, t := l.ActiveLinks(); t > 0 {
					st.NVLinks = &linkSummary{a, t}
				}
			}
		}
		if st.Issues == nil {
			st.Issues = []insight.Issue{}
		}
		rep.GPUs = append(rep.GPUs, st)
		for _, p := range g.Processes {
			row := ProcRow{PID: p.PID, Name: p.Name, GPU: g.Index, UUID: g.UUID, UsedMiB: p.UsedMiB.Or(0), Visible: pidVisible(p.PID)}
			if row.Visible { // the full command line says more than nvidia-smi's "python"
				if pi, err := readProcInfo(p.PID); err == nil && len(pi.Cmdline) > 0 {
					row.Name = shortCommand(pi.Cmdline)
				}
			}
			rep.Processes = append(rep.Processes, row)
		}
	}
	// Point the culprit/straggler hint at the actual process.
	for i, f := range rep.Findings {
		if f.Code != "odd-one-out" && f.Code != "straggler" {
			continue
		}
		var pids []string
		hidden := false
		for _, p := range rep.Processes {
			for _, g := range f.GPUs {
				if p.GPU == g {
					if p.Visible {
						pids = append(pids, strconv.Itoa(p.PID))
					} else {
						hidden = true
					}
				}
			}
		}
		switch {
		case len(pids) > 0 && len(pids) <= 2:
			rep.Findings[i].Hint = fmt.Sprintf("`py-spy dump --pid %s` shows where %s's process is stuck; `gpudx procs` maps it to its rank",
				strings.Join(pids, "` / `py-spy dump --pid "), insight.GPUList(f.GPUs))
		case hidden:
			rep.Findings[i].Hint = fmt.Sprintf("`gpudx procs` finds the local PID of %s's rank (nvidia-smi shows host PIDs here), then `py-spy dump --pid <pid>`",
				insight.GPUList(f.GPUs))
		}
	}
	if rep.Processes == nil {
		rep.Processes = []ProcRow{}
	}
	return rep, n, nil
}

func runStatus(ctx context.Context, wide bool) error {
	rep, n, err := buildStatus(ctx)
	if err != nil {
		return fail(err)
	}
	if app.Opts.JSON {
		return ui.JSON(rep)
	}
	if len(n.GPUs) == 0 {
		ui.Finding(ui.Warn, "nvidia-smi answered but lists no GPUs")
		ui.Hint("check `nvidia-smi -L` and `dmesg | grep -i nvrm`")
		return nil
	}

	// Header: what this node is.
	var names []string
	for _, g := range n.GPUs {
		names = append(names, g.Name)
	}
	head := ui.Bold(modelSummary(names))
	if n.DriverVersion != "" {
		head += dot() + ui.Dim("driver ") + n.DriverVersion
	}
	if n.CUDAVersion != "" {
		head += dot() + ui.Dim("CUDA ") + n.CUDAVersion
	}
	if rep.Container.InContainer {
		head += dot() + ui.Dim("in a container")
	}
	if h, err := os.Hostname(); err == nil && !runx.Replaying() {
		head = ui.Accent(h) + dot() + head
	}
	ui.Println(head + replayNote())
	ui.Println()

	hints := printFindings(rep.Findings, 0)

	// Per-GPU table.
	odd := map[int]bool{}
	for _, f := range rep.Findings {
		if f.Code == "odd-one-out" || f.Code == "straggler" {
			for _, g := range f.GPUs {
				odd[g] = true
			}
		}
	}
	mixed := len(strings.Split(modelSummary(names), " + ")) > 1
	barW := 8
	if ui.Width() < 120 {
		barW = 5
	}
	hdr := []string{"GPU"}
	if mixed {
		hdr = append(hdr, "NAME")
	}
	hdr = append(hdr, "UUID", "UTIL", "POWER", "SM MHz", "TEMP", "MEM", "ACTIVITY", "FLAGS")
	t := ui.NewTable(hdr...)
	for _, st := range rep.GPUs {
		g := st.GPU
		row := []string{strconv.Itoa(g.Index)}
		if mixed {
			row = append(row, g.ShortName())
		}
		var extra []string
		if odd[g.Index] {
			extra = append(extra, ui.C(ui.Bad, "ODD"))
		}
		row = append(row,
			ui.Dim(ui.Short(g.UUID)),
			utilCell(g.Util.GPU, st.Activity.Level, barW),
			powerCell(g.Power.Draw, g.Power.Limit, st.Activity.Level, barW),
			clockCell(g.Clocks.SM, g.Clocks.SMMax, g.Util.GPU),
			tempCell(g.Temp.GPU, g.Temp.Slowdown),
			memCell(g.Memory.Used, g.Memory.Total),
			activityCell(st.Activity),
			flagsCell(st.Issues, extra...),
		)
		t.Row(row...)
	}
	t.AlignRight(0)
	ui.Println()
	t.Caption("util = a kernel was resident, not work done · spin? = high util at low power: waiting, not computing")
	t.Print()

	if wide {
		ui.Println()
		printWide(rep)
	}

	// Processes.
	if len(rep.Processes) > 0 {
		ui.Println()
		invisible := 0
		for _, p := range rep.Processes {
			if !p.Visible {
				invisible++
			}
		}
		pidHdr := "PID"
		if invisible > 0 && rep.Container.InContainer {
			pidHdr = "HOST PID"
		}
		pt := ui.NewTable(pidHdr, "PROCESS", "GPU", "MEMORY").AlignRight(0, 2, 3).Title("Processes").Compact()
		const maxRows = 24
		for i, p := range rep.Processes {
			if i == maxRows {
				pt.Row(ui.Dim("…"), ui.Dim(fmt.Sprintf("%d more (gpudx procs)", len(rep.Processes)-maxRows)), "", "")
				break
			}
			name := p.Name
			if name == "" {
				name = ui.Dim("(not visible here)")
			}
			pt.Row(strconv.Itoa(p.PID), truncate(name, 48), strconv.Itoa(p.GPU), ui.Bytes(p.UsedMiB*1024*1024))
		}
		if invisible > 0 {
			if rep.Container.InContainer {
				pt.Caption("inside a container nvidia-smi reports host PIDs, which do not exist here: `gpudx procs` maps them to local ranks")
			} else {
				pt.Caption("some PIDs are not visible in this PID namespace (another container?): `gpudx procs` explains")
			}
		}
		pt.Print()
		hints = append(hints, "`gpudx procs` maps these processes to ranks and local PIDs")
	} else {
		ui.Println()
		ui.Println(ui.Dim("No GPU processes.")) // styled separately: lipgloss pads every line of a multi-line string
	}
	hints = append(hints, "`gpudx top` to watch utilization, power and activity live")
	printHints(hints, 4)
	return nil
}

func printWide(rep *StatusReport) {
	t := ui.NewTable("GPU", "BUS ID", "PCIe", "PSTATE", "PERSIST", "ECC", "ECC ERRORS", "REMAP / RETIRED", "NVLINK", "CLOCK REASONS").AlignRight(0)
	t.Title("Details")
	for _, st := range rep.GPUs {
		g := st.GPU
		t.Row(
			strconv.Itoa(g.Index),
			ui.Dim(strings.TrimPrefix(g.BusID, "00000000:")),
			pcieCell(g),
			orNA(g.PState),
			modeCell(g.Persistence, ui.Warn),
			modeCell(g.ECC.Current, ui.Warn),
			eccCell(g),
			remapCell(g),
			nvlinkCell(st.NVLinks),
			reasonsCell(g.ClockEvents),
		)
	}
	t.Caption("ECC ERRORS = uncorrectable / correctable since driver load (lifetime in brackets)")
	t.Print()
}

func orNA(s string) string {
	if s == "" {
		return ui.Dim("n/a")
	}
	return s
}

func modeCell(s string, offLevel ui.Level) string {
	switch {
	case s == "":
		return ui.Dim("n/a")
	case smi.ModeOn(s):
		return ui.C(ui.Good, "on")
	case smi.ModeOff(s):
		return ui.C(offLevel, "off")
	}
	return s
}

func pcieCell(g smi.GPU) string {
	p := g.PCIe
	if !p.Gen.OK() && !p.Width.OK() {
		return ui.Dim("n/a")
	}
	cur := fmt.Sprintf("Gen%s x%s", num0(p.Gen), num0(p.Width))
	var max []string
	if p.MaxGen > 0 && p.Gen < p.MaxGen {
		max = append(max, "Gen"+num0(p.MaxGen))
	}
	if p.MaxWidth > 0 && p.Width < p.MaxWidth {
		max = append(max, "x"+num0(p.MaxWidth))
	}
	if len(max) == 0 {
		return cur
	}
	busy := g.Util.GPU >= smi.Value(insight.IdleUtilMax)
	note := " (max " + strings.Join(max, " ") + ")"
	if p.Width < p.MaxWidth || busy {
		return ui.C(ui.Warn, cur) + ui.Dim(note)
	}
	return cur + ui.Dim(note+" idle")
}

func num0(v smi.Value) string {
	if !v.OK() {
		return "?"
	}
	return fmt.Sprintf("%.0f", v.F())
}

func eccCell(g smi.GPU) string {
	v, a := g.ECCErrors.Volatile, g.ECCErrors.Aggregate
	if !v.Uncorrectable.OK() && !v.Correctable.OK() {
		return ui.Dim("n/a")
	}
	s := fmt.Sprintf("%s / %s", num0(v.Uncorrectable), num0(v.Correctable))
	if v.Uncorrectable > 0 {
		s = ui.C(ui.Bad, s)
	}
	life := fmt.Sprintf(" (%s / %s)", num0(a.Uncorrectable), num0(a.Correctable))
	if a.Uncorrectable > 0 {
		return s + ui.C(ui.Warn, life)
	}
	return s + ui.Dim(life)
}

func remapCell(g smi.GPU) string {
	r := g.RemappedRows
	if r.Supported {
		s := fmt.Sprintf("%s corr, %s unc", num0(r.Correctable), num0(r.Uncorrectable))
		switch {
		case r.Failure:
			return ui.C(ui.Bad, s+" FAILED")
		case r.Pending:
			return ui.C(ui.Warn, s+" pending")
		}
		return s
	}
	rp := g.RetiredPages
	if rp.SingleBit.OK() || rp.DoubleBit.OK() {
		s := fmt.Sprintf("retired %s+%s", num0(rp.SingleBit), num0(rp.DoubleBit))
		if rp.Pending {
			return ui.C(ui.Warn, s+" pending")
		}
		return s
	}
	return ui.Dim("n/a")
}

func nvlinkCell(l *linkSummary) string {
	if l == nil {
		return ui.Dim("-")
	}
	s := fmt.Sprintf("%d/%d up", l.Active, l.Total)
	if l.Active < l.Total {
		return ui.C(ui.Warn, s)
	}
	return s
}

var reasonWords = map[string]string{
	"gpu_idle":                    "idle",
	"applications_clocks_setting": "app clocks",
	"sw_power_cap":                "SW power cap",
	"hw_slowdown":                 "HW slowdown",
	"hw_thermal_slowdown":         "HW thermal",
	"hw_power_brake_slowdown":     "HW power brake",
	"sync_boost":                  "sync boost",
	"sw_thermal_slowdown":         "SW thermal",
	"display_clocks_setting":      "display clocks",
}

func reasonsCell(reasons []string) string {
	if len(reasons) == 0 {
		return ui.Dim("-")
	}
	var parts []string
	for _, r := range reasons {
		w := reasonWords[r]
		if w == "" {
			w = strings.ReplaceAll(r, "_", " ")
		}
		lvl := ui.Info
		switch r {
		case "hw_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown":
			lvl = ui.Bad
		case "sw_thermal_slowdown":
			lvl = ui.Warn
		case "gpu_idle":
			lvl = ui.Unknown
		}
		parts = append(parts, ui.C(lvl, w))
	}
	return strings.Join(parts, ", ")
}
