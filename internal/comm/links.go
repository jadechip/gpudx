package comm

import (
	"context"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/jadechip/gpudx/internal/nccltest"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
)

// ProbeLinks checks every GPU's PCIe link (generation and width now vs max, replay
// counter) and, where NVLink exists, link state and error counters.
func ProbeLinks(ctx context.Context) *report.Section { return linksSection(newFacts(ctx), nil) }

// GPULink is one GPU's links.
type GPULink struct {
	GPU         int                `json:"gpu"`
	Name        string             `json:"name"`
	Gen         smi.Value          `json:"pcie_gen"`
	MaxGen      smi.Value          `json:"pcie_max_gen"`
	Width       smi.Value          `json:"pcie_width"`
	MaxWidth    smi.Value          `json:"pcie_max_width"`
	Replays     smi.Value          `json:"pcie_replays"`
	Util        smi.Value          `json:"util_pct"`
	Busy        bool               `json:"busy"`
	NVActive    int                `json:"nvlink_active"`
	NVTotal     int                `json:"nvlink_total"`
	NVSpeedGBs  float64            `json:"nvlink_speed_gbs,omitempty"` // per link, per direction
	NVErrors    map[string]float64 `json:"nvlink_errors,omitempty"`
	NVErrLinks  []int              `json:"nvlink_error_links,omitempty"`
	NVDownLinks []int              `json:"nvlink_down_links,omitempty"`
}

// LinksData is the links probe's structured result.
type LinksData struct {
	GPUs   []GPULink   `json:"gpus"`
	NVLink bool        `json:"nvlink"` // any GPU lists NVLinks
	Load   []PCIeLoad  `json:"under_load,omitempty"`
	Issues []LinkIssue `json:"issues,omitempty"`
}

// PCIeLoad is a PCIe reading taken while the benchmark loaded the GPUs.
type PCIeLoad struct {
	GPU   int   `json:"gpu"`
	Gen   int64 `json:"gen"`
	Width int64 `json:"width"`
	Util  int64 `json:"util_pct"`
}

// LinkIssue is a machine-readable link problem (for the QA and the experiments).
type LinkIssue struct {
	Kind string `json:"kind"` // pcie-width, pcie-gen-load, nvlink-down, nvlink-errors, pcie-replays
	GPUs []int  `json:"gpus"`
	Text string `json:"text"`
}

func collectLinks(f *facts) (*LinksData, error) {
	node, err := f.snapshot()
	if err != nil {
		return nil, err
	}
	nv, _ := f.nvlinks()
	nvBy := map[int]smi.NVLinkGPU{}
	for _, g := range nv {
		nvBy[g.Index] = g
	}
	d := &LinksData{}
	for _, g := range node.GPUs {
		l := GPULink{GPU: g.Index, Name: g.ShortName(), Gen: g.PCIe.Gen, MaxGen: g.PCIe.MaxGen, Width: g.PCIe.Width,
			MaxWidth: g.PCIe.MaxWidth, Replays: g.PCIe.Replays, Util: g.Util.GPU}
		l.Busy = g.Util.GPU.Or(0) >= 10 || len(g.Processes) > 0
		if n, ok := nvBy[g.Index]; ok {
			l.NVActive, l.NVTotal = n.ActiveLinks()
			for _, x := range n.Links {
				if x.State == "" {
					continue
				}
				if x.Active && x.SpeedGBs.OK() && (l.NVSpeedGBs == 0 || x.SpeedGBs.F() < l.NVSpeedGBs) {
					l.NVSpeedGBs = x.SpeedGBs.F()
				}
				if !x.Active {
					l.NVDownLinks = append(l.NVDownLinks, x.ID)
				}
				if e := x.ErrorTotal(); e > 0 {
					l.NVErrLinks = append(l.NVErrLinks, x.ID)
					for k, v := range x.Errors {
						if v.OK() && v.F() > 0 && strings.Contains(strings.ToLower(k), "error") {
							if l.NVErrors == nil {
								l.NVErrors = map[string]float64{}
							}
							l.NVErrors[strings.TrimSuffix(strings.TrimSuffix(k, " Errors"), " Error")] += v.F()
						}
					}
				}
			}
			if l.NVTotal > 0 {
				d.NVLink = true
			}
		}
		d.GPUs = append(d.GPUs, l)
	}
	return d, nil
}

func pcieText(gen, width smi.Value) string {
	if !gen.OK() && !width.OK() {
		return "?"
	}
	return fmt.Sprintf("Gen%s x%s", vint(gen), vint(width))
}

func vint(v smi.Value) string {
	if !v.OK() {
		return "?"
	}
	return strconv.FormatInt(int64(v.F()), 10)
}

func linksSection(f *facts, load []PCIeLoad) *report.Section {
	s := &report.Section{ID: "links", Title: "Links"}
	s.Source("nvidia-smi -q -x", "nvidia-smi nvlink -s / -e")
	d, err := collectLinks(f)
	if err != nil {
		s.Skipped = "nvidia-smi -q -x: " + firstLine(err.Error())
		return s
	}
	d.Load = load
	s.Data = d
	loadBy := map[int]PCIeLoad{}
	for _, l := range load {
		loadBy[l.GPU] = l
	}

	var narrow, genIdle, genBusy, genLoad, replays, nvDown, nvErr []int
	var replayMax float64
	for _, g := range d.GPUs {
		if g.Width.OK() && g.MaxWidth.OK() && g.Width < g.MaxWidth {
			narrow = append(narrow, g.GPU)
		}
		if g.Gen.OK() && g.MaxGen.OK() && g.Gen < g.MaxGen {
			if ld, ok := loadBy[g.GPU]; ok {
				if float64(ld.Gen) < g.MaxGen.F() {
					genLoad = append(genLoad, g.GPU)
				}
			} else if g.Busy {
				genBusy = append(genBusy, g.GPU)
			} else {
				genIdle = append(genIdle, g.GPU)
			}
		}
		if g.Replays.OK() && g.Replays > 0 {
			replays = append(replays, g.GPU)
			if g.Replays.F() > replayMax {
				replayMax = g.Replays.F()
			}
		}
		if g.NVTotal > 0 && len(g.NVDownLinks) > 0 {
			nvDown = append(nvDown, g.GPU)
		}
		if len(g.NVErrLinks) > 0 {
			nvErr = append(nvErr, g.GPU)
		}
	}
	byGPU := map[int]GPULink{}
	for _, g := range d.GPUs {
		byGPU[g.GPU] = g
	}
	issue := func(kind string, gpus []int, text string) {
		d.Issues = append(d.Issues, LinkIssue{Kind: kind, GPUs: gpus, Text: text})
	}

	// PCIe
	if len(narrow) > 0 {
		g := byGPU[narrow[0]]
		title := fmt.Sprintf("GPU %s: PCIe link trained at x%s of x%s — fewer lanes, proportionally less bandwidth", ui.Ranks(narrow), vint(g.Width), vint(g.MaxWidth))
		issue("pcie-width", narrow, fmt.Sprintf("GPU %s PCIe x%s of x%s", ui.Ranks(narrow), vint(g.Width), vint(g.MaxWidth)))
		s.Add(report.Finding{Severity: report.Warn, Area: "link", Title: title,
			Detail:   "A narrow link stays narrow under load: reseat the GPU, check the riser/slot and BIOS lane settings",
			Evidence: []report.Evidence{{Source: "nvidia-smi -q -x (pci_gpu_link_info)", Measured: "width " + vint(g.Width) + "x", Expected: vint(g.MaxWidth) + "x"}},
			Next:     []report.Step{{Text: "after maintenance, confirm the width", Cmd: "nvidia-smi --query-gpu=index,pcie.link.width.current,pcie.link.width.max --format=csv"}}})
	}
	if len(genIdle) > 0 {
		g := byGPU[genIdle[0]]
		s.Add(report.Finding{Severity: report.Info, Area: "link",
			Title:    fmt.Sprintf("GPU %s at PCIe Gen%s of Gen%s while idle: normal power saving, re-check under load", ui.Ranks(genIdle), vint(g.Gen), vint(g.MaxGen)),
			Detail:   "GPUs drop the link speed when idle; it should return to the max generation as soon as they work (the benchmark re-checks it)",
			Evidence: []report.Evidence{{Source: "nvidia-smi -q -x", Measured: pcieText(g.Gen, g.Width) + ", util " + vint(g.Util) + "%", Expected: "Gen" + vint(g.MaxGen) + " under load"}}})
	}
	if len(genBusy) > 0 {
		g := byGPU[genBusy[0]]
		issue("pcie-gen-load", genBusy, fmt.Sprintf("GPU %s PCIe Gen%s of Gen%s while busy", ui.Ranks(genBusy), vint(g.Gen), vint(g.MaxGen)))
		s.Add(report.Finding{Severity: report.Warn, Area: "link",
			Title:    fmt.Sprintf("GPU %s at PCIe Gen%s of Gen%s while busy: the link is not running at full speed", ui.Ranks(genBusy), vint(g.Gen), vint(g.MaxGen)),
			Detail:   "check the slot, riser and BIOS PCIe generation setting",
			Evidence: []report.Evidence{{Source: "nvidia-smi -q -x", Measured: pcieText(g.Gen, g.Width) + ", util " + vint(g.Util) + "%", Expected: "Gen" + vint(g.MaxGen)}}})
	}
	if len(genLoad) > 0 {
		ld := loadBy[genLoad[0]]
		g := byGPU[genLoad[0]]
		issue("pcie-gen-load", genLoad, fmt.Sprintf("GPU %s PCIe Gen%d of Gen%s under load", ui.Ranks(genLoad), ld.Gen, vint(g.MaxGen)))
		s.Add(report.Finding{Severity: report.Warn, Area: "link",
			Title:    fmt.Sprintf("GPU %s stays at PCIe Gen%d of Gen%s under load: the slot, riser or BIOS limits the link", ui.Ranks(genLoad), ld.Gen, vint(g.MaxGen)),
			Evidence: []report.Evidence{{Source: "nvidia-smi --query-gpu during the benchmark", Measured: fmt.Sprintf("Gen%d x%d at %d%% util", ld.Gen, ld.Width, ld.Util), Expected: "Gen" + vint(g.MaxGen)}}})
	} else if len(load) > 0 && len(genIdle) == 0 {
		// re-checked under load and fine: say so (resolves an idle downshift)
		var all []int
		for _, l := range load {
			all = append(all, l.GPU)
		}
		s.Add(report.Finding{Severity: report.OK, Area: "link",
			Title:    fmt.Sprintf("Under load GPU %s run at PCIe Gen%d x%d: the idle downshift was only power saving", ui.Ranks(all), load[0].Gen, load[0].Width),
			Evidence: []report.Evidence{{Source: "nvidia-smi --query-gpu during the benchmark", Measured: fmt.Sprintf("Gen%d x%d at %d%% util", load[0].Gen, load[0].Width, load[0].Util)}}})
	}
	if len(replays) > 0 {
		sev := report.Info
		if replayMax >= 100 {
			sev = report.Warn
			issue("pcie-replays", replays, fmt.Sprintf("GPU %s up to %.0f PCIe replays", ui.Ranks(replays), replayMax))
		}
		s.Add(report.Finding{Severity: sev, Area: "link",
			Title:    fmt.Sprintf("GPU %s: PCIe replays (link-level retransmissions), up to %.0f since the last reset", ui.Ranks(replays), replayMax),
			Detail:   "a few are harmless; a count that keeps growing means a signal-integrity problem (riser, slot, cable) that costs bandwidth",
			Evidence: []report.Evidence{{Source: "nvidia-smi -q -x (replay_counter)", Measured: fmt.Sprintf("max %.0f", replayMax)}}})
	}
	if len(narrow)+len(genBusy)+len(genLoad) == 0 && len(d.GPUs) > 0 {
		if same, txt := uniformPCIe(d.GPUs); same {
			ref := nccltest.PCIeLaneGBs[int64(d.GPUs[0].MaxGen.Or(0))] * d.GPUs[0].MaxWidth.Or(0)
			title := fmt.Sprintf("PCIe %s on %s", txt, allGPUs(len(d.GPUs)))
			if ref > 0 {
				title += fmt.Sprintf(" (≈%.1f GB/s per direction each)", ref)
			}
			if len(replays) == 0 {
				title += ", 0 replays"
			}
			s.Add(report.Finding{Severity: report.OK, Area: "link", Title: title,
				Evidence: []report.Evidence{{Source: "nvidia-smi -q -x (pci_gpu_link_info)", Measured: txt, Expected: pcieText(d.GPUs[0].MaxGen, d.GPUs[0].MaxWidth)}}})
		}
	}

	// NVLink
	switch {
	case !d.NVLink:
		s.Add(report.Finding{Severity: report.Info, Area: "link", Title: "No active NVLink: GPU-to-GPU traffic goes over PCIe",
			Detail:   "nvidia-smi lists no active NVLink on any GPU (a PCIe card without an NVLink bridge, or links that are off)",
			Evidence: []report.Evidence{{Source: "nvidia-smi nvlink -s", Measured: "no active links"}}})
	case len(nvDown) > 0:
		g := byGPU[nvDown[0]]
		allDown := true
		for _, x := range d.GPUs {
			if x.NVActive > 0 {
				allDown = false
			}
		}
		title := fmt.Sprintf("GPU %s: NVLink %s down (%d/%d up)", ui.Ranks(nvDown), ui.Ranks(g.NVDownLinks), g.NVActive, g.NVTotal)
		detail := "fewer links, less GPU-to-GPU bandwidth; reset the GPU to retrain the links, drain the node if they stay down"
		if allDown {
			title = "Every NVLink on every GPU is down: NVLink is not being used"
			detail = "on NVSwitch systems this usually means the fabric manager is not running; on bridged PCIe cards, a missing or loose bridge"
		}
		issue("nvlink-down", nvDown, title)
		s.Add(report.Finding{Severity: report.Bad, Area: "link", Title: title, Detail: detail,
			Evidence: []report.Evidence{{Source: "nvidia-smi nvlink -s", Measured: fmt.Sprintf("%d/%d links up", g.NVActive, g.NVTotal)}},
			Next:     []report.Step{{Text: "per-GPU health verdict", Cmd: "gpudx health"}}})
	default:
		g := d.GPUs[0]
		s.Add(report.Finding{Severity: report.OK, Area: "link",
			Title:    fmt.Sprintf("NVLink up on every GPU: %d links × %s GB/s = %s GB/s per direction per GPU", g.NVActive, trimF(g.NVSpeedGBs), trimF(float64(g.NVActive)*g.NVSpeedGBs)),
			Evidence: []report.Evidence{{Source: "nvidia-smi nvlink -s", Measured: fmt.Sprintf("%d/%d links up at %s GB/s", g.NVActive, g.NVTotal, trimF(g.NVSpeedGBs))}}})
	}
	if len(nvErr) > 0 {
		g := byGPU[nvErr[0]]
		var parts []string
		keys := make([]string, 0, len(g.NVErrors))
		for k := range g.NVErrors {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			parts = append(parts, fmt.Sprintf("%s %.0f", k, g.NVErrors[k]))
		}
		issue("nvlink-errors", nvErr, fmt.Sprintf("GPU %s NVLink errors (%s)", ui.Ranks(nvErr), strings.Join(parts, ", ")))
		s.Add(report.Finding{Severity: report.Warn, Area: "link",
			Title:    fmt.Sprintf("GPU %s: NVLink error counters on link %s (%s)", ui.Ranks(nvErr), ui.Ranks(g.NVErrLinks), strings.Join(parts, ", ")),
			Detail:   "replays and CRC errors mean retransmissions; recovery errors mean the link went down and retrained. Fine if they stay flat, a failing link if they keep growing",
			Evidence: []report.Evidence{{Source: "nvidia-smi nvlink -e", Measured: strings.Join(parts, ", ")}},
			Next:     []report.Step{{Text: "watch whether they grow", Cmd: "gpudx nvlink"}}})
	}

	// Table
	hdr := []string{"GPU", "PCIe NOW", "PCIe MAX", "REPLAYS", "UTIL"}
	if d.NVLink {
		hdr = append(hdr, "NVLINK", "NVLINK ERRORS")
	}
	t := report.NewTable(hdr...)
	t.AlignRight = []int{0, 3, 4}
	for _, g := range d.GPUs {
		now := report.Cell{Text: pcieText(g.Gen, g.Width)}
		switch {
		case g.Width.OK() && g.MaxWidth.OK() && g.Width < g.MaxWidth:
			now.Severity = report.Warn
		case g.Gen.OK() && g.MaxGen.OK() && g.Gen < g.MaxGen:
			now.Severity = report.Info
			now.Text += " (idle)"
			if g.Busy {
				now.Severity, now.Text = report.Warn, pcieText(g.Gen, g.Width)
			}
		default:
			now.Severity = report.OK
		}
		if ld, ok := loadBy[g.GPU]; ok {
			now.Text += fmt.Sprintf(" → Gen%d x%d loaded", ld.Gen, ld.Width)
		}
		rep := report.Cell{Text: vint(g.Replays)}
		if g.Replays.OK() && g.Replays >= 100 {
			rep.Severity = report.Warn
		}
		row := []report.Cell{{Text: strconv.Itoa(g.GPU)}, now, {Text: pcieText(g.MaxGen, g.MaxWidth)}, rep, {Text: vint(g.Util) + "%"}}
		if d.NVLink {
			nvc := report.Cell{Text: fmt.Sprintf("%d/%d up × %s GB/s", g.NVActive, g.NVTotal, trimF(g.NVSpeedGBs))}
			switch {
			case g.NVTotal == 0:
				nvc = report.Cell{Text: "none"}
			case g.NVActive < g.NVTotal:
				nvc.Severity = report.Bad
			default:
				nvc.Severity = report.OK
			}
			errc := report.C(report.OK, "0")
			if len(g.NVErrors) > 0 {
				var parts []string
				for k, v := range g.NVErrors {
					parts = append(parts, fmt.Sprintf("%s %.0f", k, v))
				}
				sort.Strings(parts)
				errc = report.C(report.Warn, strings.Join(parts, ", "))
			}
			row = append(row, nvc, errc)
		}
		t.RowCells(row...)
	}
	s.AddTable(t)
	if len(d.GPUs) > 0 {
		s.Summary = d.GPUs[0].Name
		if same, txt := uniformPCIe(d.GPUs); same {
			s.Summary += " · PCIe " + txt
		}
		if d.NVLink {
			s.Summary += " · NVLink"
		} else {
			s.Summary += " · no NVLink"
		}
	}
	return s
}

// uniformPCIe reports whether every GPU has the same current PCIe link, and that link.
func uniformPCIe(gs []GPULink) (bool, string) {
	if len(gs) == 0 {
		return false, ""
	}
	first := pcieText(gs[0].Gen, gs[0].Width)
	for _, g := range gs[1:] {
		if pcieText(g.Gen, g.Width) != first {
			return false, ""
		}
	}
	return true, first
}

func trimF(f float64) string {
	s := strconv.FormatFloat(f, 'f', 1, 64)
	return strings.TrimSuffix(s, ".0")
}
