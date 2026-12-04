package reportcmd

import (
	"context"
	"fmt"
	"os"
	"regexp"
	"sort"
	"strings"

	"github.com/jadechip/gpudx/internal/doctor"
	"github.com/jadechip/gpudx/internal/health"
	"github.com/jadechip/gpudx/internal/insight"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
)

// ProbeGPUs is the inventory and telemetry probe: what GPUs this node has and what each
// one is doing right now, with the node-level findings (odd one out, spinning, thermal…).
func ProbeGPUs(ctx context.Context) (*report.Section, *smi.Node) {
	s := &report.Section{ID: "gpus", Title: "GPUs"}
	s.Source("nvidia-smi -q -x")
	n, err := smi.Snapshot(ctx)
	if err != nil {
		s.Skipped = "nvidia-smi: " + firstLine(err.Error())
		return s, nil
	}
	links, _ := smi.NVLinkStatus(ctx)
	s.Summary = fmt.Sprintf("%d× %s · driver %s · CUDA %s", len(n.GPUs), modelOf(n), n.DriverVersion, n.CUDAVersion)
	t := report.NewTable("GPU", "UUID", "BUS", "UTIL", "POWER", "MEM", "TEMP", "PCIe", "ACTIVITY")
	t.AlignRight = []int{0, 3, 4, 6}
	procs := 0
	for _, g := range n.GPUs {
		v := insight.Classify(insight.ReadingOf(g))
		procs += len(g.Processes)
		t.RowCells(
			report.Cell{Text: fmt.Sprint(g.Index)},
			report.Cell{Text: ui.Short(g.UUID)},
			report.Cell{Text: shortBus(g.BusID)},
			report.Cell{Text: fmtVal(g.Util.GPU, "%.0f%%")},
			report.Cell{Text: fmtVal(g.Power.Draw, "%.0f") + "/" + fmtVal(g.Power.Limit, "%.0f W")},
			report.Cell{Text: fmtMem(g.Memory.Used, g.Memory.Total)},
			report.Cell{Text: fmtVal(g.Temp.GPU, "%.0f°C")},
			report.Cell{Text: pcieCell(g.PCIe)},
			report.C(report.FromLevel(v.Level), string(v.Activity)),
		)
	}
	t.Caption = "activity: idle · compute · spin? (high utilisation at low power: waiting, e.g. in a collective; not working)"
	s.AddTable(t)
	for _, f := range insight.NodeFindings(n, links) {
		rf := report.Finding{Severity: report.FromLevel(f.Level), Area: "gpu", Title: f.Title, Detail: f.Why}
		if len(f.GPUs) > 0 && len(f.GPUs) < len(n.GPUs) {
			rf.Evidence = []report.Evidence{{Source: "nvidia-smi -q -x", Measured: gpuList(f.GPUs)}}
		}
		if f.Hint != "" {
			rf.Next = []report.Step{{Text: strings.Trim(f.Hint, "`")}}
		}
		s.Add(rf)
	}
	if procs == 0 {
		s.Notes = append(s.Notes, "no GPU processes")
	}
	s.Data = n
	return s, n
}

// ProbeHealth is the per-GPU health verdict (DCGM health, ECC, row remapping, Xid,
// throttling, NVLink, PCIe) from the health package.
func ProbeHealth(ctx context.Context) (*report.Section, *health.Report) {
	s := &report.Section{ID: "health", Title: "Health"}
	in, err := health.Collect(ctx)
	if err != nil {
		s.Skipped = firstLine(err.Error())
		return s, nil
	}
	r := health.Evaluate(in)
	s.Source("dcgmi health -c", "nvidia-smi --query-gpu", "kernel log (Xid)")
	t := report.NewTable("GPU", "DCGM", "ECC", "ROW REMAP", "XID", "THROTTLE", "NVLINK", "PCIe", "VERDICT")
	bad := 0
	type group struct {
		gpus []int
		g    health.GPU
	}
	var groups []*group
	byKey := map[string]*group{}
	for _, g := range r.GPUs {
		row := []report.Cell{{Text: fmt.Sprint(g.Index)}}
		for _, c := range g.Cells() {
			row = append(row, report.C(report.FromLevel(c.Level), clip(c.Text, 40)))
		}
		row = append(row, report.C(report.FromLevel(g.Verdict.Level()), g.Verdict.String()))
		t.RowCells(row...)
		if g.Verdict == health.OK {
			continue
		}
		bad++
		// GPUs with the same verdict for the same reason share one finding (scale: 8 or
		// 2,000 GPUs failing the same way is one line, not 2,000).
		key := g.Verdict.String() + "|" + gpuNum.ReplaceAllString(first(g.Reasons), "GPU N")
		if gr, ok := byKey[key]; ok {
			gr.gpus = append(gr.gpus, g.Index)
			continue
		}
		gr := &group{gpus: []int{g.Index}, g: g}
		byKey[key] = gr
		groups = append(groups, gr)
	}
	for _, gr := range groups {
		g := gr.g
		f := report.Finding{
			Severity: report.FromLevel(g.Verdict.Level()), Area: "health",
			Title: fmt.Sprintf("GPU %s → %s", ui.Ranks(gr.gpus), g.Verdict),
		}
		if len(g.Reasons) > 0 {
			f.Title += ": " + clip(g.Reasons[0], 160)
			if len(g.Reasons) > 1 {
				f.Detail = clip("also: "+strings.Join(g.Reasons[1:], "; "), 300)
			}
		}
		for _, c := range g.Cells() {
			if c.Verdict > health.OK && c.Reason != "" && !strings.Contains(first(g.Reasons), c.Reason) {
				f.Evidence = append(f.Evidence, report.Evidence{Source: "gpudx health", Measured: c.Text, Note: clip(c.Reason, 160)})
			}
		}
		f.Next = healthSteps(g.Verdict, gr.gpus)
		s.Add(f)
	}
	if bad == 0 && len(r.GPUs) > 0 {
		s.Add(report.Finding{Severity: report.OK, Area: "health", Title: fmt.Sprintf("All %d GPUs healthy", len(r.GPUs))})
	}
	s.Notes = append(s.Notes, r.Notes...)
	for _, src := range r.Sources {
		if !src.OK {
			s.Notes = append(s.Notes, fmt.Sprintf("not checked: %s (%s)", src.Name, src.Detail))
		}
	}
	s.AddTable(t)
	s.Data = r
	return s, r
}

func healthSteps(v health.Verdict, gpus []int) []report.Step {
	ids := make([]string, len(gpus))
	for i, g := range gpus {
		ids[i] = fmt.Sprint(g)
	}
	list := strings.Join(ids, ",")
	switch v {
	case health.RMA:
		return []report.Step{{Text: fmt.Sprintf("drain the node and open an RMA case for GPU %s with its serial", ui.Ranks(gpus)), Cmd: "nvidia-smi -q -i " + list + " | grep -i serial"}}
	case health.DrainNode:
		return []report.Step{{Text: "drain the node, power-cycle it, then re-check with gpudx health", Changes: true}}
	case health.ResetGPU:
		return []report.Step{{Text: fmt.Sprintf("reset GPU %s once nothing runs on it (on the host, as root)", ui.Ranks(gpus)), Cmd: "nvidia-smi -r -i " + list, Changes: true}}
	case health.Monitor:
		return []report.Step{{Text: "keep watching; an active test adds detail once the GPUs are idle", Cmd: "gpudx health --diag 1"}}
	}
	return nil
}

// ProbeSetup is the readiness probe: what `gpudx doctor` would warn about. OK checks are
// summarised; warnings and problems become findings with their fixes.
func ProbeSetup(ctx context.Context) (*report.Section, []doctor.Check) {
	s := &report.Section{ID: "setup", Title: "Node readiness"}
	cs := doctor.Run(ctx)
	sum := doctor.Summarize(cs)
	s.Summary = fmt.Sprintf("%d ok · %d warnings · %d problems", sum.OK, sum.Warnings, sum.Problems)
	for _, c := range cs {
		if c.Level != ui.Warn && c.Level != ui.Bad {
			continue
		}
		f := report.Finding{Severity: report.FromLevel(c.Level), Area: "setup", Title: c.Name + ": " + c.Detail, Detail: c.Explain}
		if fix := firstLine(c.Fix); fix != "" {
			st := report.Step{Text: c.Name + ": " + fix, Changes: true}
			if strings.HasPrefix(fix, "gpudx ") { // a command we can show as one
				cmd, _, _ := strings.Cut(fix, "  ")
				st = report.Step{Text: "fix " + strings.ToLower(c.Name), Cmd: strings.TrimSpace(cmd), Changes: true}
			}
			f.Next = []report.Step{st}
		}
		s.Add(f)
	}
	s.Source("gpudx doctor")
	s.Data = cs
	return s, cs
}

func modelOf(n *smi.Node) string {
	seen := map[string]int{}
	var names []string
	for _, g := range n.GPUs {
		nm := smi.ShortName(g.Name)
		if seen[nm] == 0 {
			names = append(names, nm)
		}
		seen[nm]++
	}
	sort.Strings(names)
	return strings.Join(names, " + ")
}

func shortBus(b string) string {
	b = strings.ToLower(b)
	if i := strings.Index(b, ":"); i >= 0 && strings.Count(b, ":") == 2 {
		return b[i+1:]
	}
	return b
}

func fmtVal(v smi.Value, f string) string {
	if !v.OK() {
		return "n/a"
	}
	return fmt.Sprintf(f, v.F())
}

func fmtMem(used, total smi.Value) string {
	if !used.OK() || !total.OK() {
		return "n/a"
	}
	return fmt.Sprintf("%.1f/%.0f GiB", used.F()/1024, total.F()/1024)
}

func pcieCell(p smi.PCIe) string {
	if !p.Gen.OK() || !p.Width.OK() {
		return "n/a"
	}
	s := fmt.Sprintf("Gen%.0f x%.0f", p.Gen.F(), p.Width.F())
	if (p.MaxGen.OK() && p.MaxGen != p.Gen) || (p.MaxWidth.OK() && p.MaxWidth != p.Width) {
		s += fmt.Sprintf(" (max Gen%.0f x%.0f)", p.MaxGen.Or(0), p.MaxWidth.Or(0))
	}
	return s
}

func gpuList(gs []int) string {
	if len(gs) == 0 {
		return ""
	}
	return "GPU " + ui.Ranks(gs)
}

var gpuNum = regexp.MustCompile(`GPU \d+`)

func first(ss []string) string {
	if len(ss) == 0 {
		return ""
	}
	return ss[0]
}

// clip shortens s to n runes with an ellipsis (a guard against tools that print walls of text).
func clip(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n-1]) + "…"
}

func firstLine(s string) string {
	s = strings.TrimSpace(s)
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		return s[:i]
	}
	return s
}

func hostname() string {
	if runx.Replaying() {
		if b, err := runx.ReadFile("/etc/hostname"); err == nil && len(strings.TrimSpace(string(b))) > 0 {
			return strings.TrimSpace(string(b))
		}
		return "replay"
	}
	h, _ := os.Hostname()
	return h
}
