package gpucmd

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"time"

	"github.com/spf13/cobra"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/insight"
	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
)

// NewNVLinkCommand builds `gpudx nvlink`.
func NewNVLinkCommand() *cobra.Command {
	var watch, all bool
	var interval time.Duration
	var count int
	cmd := &cobra.Command{
		Use:   "nvlink",
		Short: "NVLink state and error counters per GPU, or live throughput with --watch",
		Long: `Check every GPU's NVLinks: how many are up, their speed, and the replay / recovery /
CRC error counters (non-zero means retransmissions or links that went down and
retrained). Only links that need attention are listed individually; --all lists every
link.

--watch samples the link data counters ('nvidia-smi nvlink -gt d') and shows live
GB/s per GPU. If GPUs are busy but NVLink carries ~nothing, NCCL is probably not using
P2P (fallback to shared memory or sockets): a classic "100% util but slow" cause.`,
		Example: `  gpudx nvlink
  gpudx nvlink --all                 # every link of every GPU
  gpudx nvlink --watch               # live GB/s per GPU, Ctrl-C to quit
  gpudx nvlink --watch --interval 2s --count 5`,
		GroupID: app.GroupGPU,
		Args:    cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			if watch {
				return runNVLinkWatch(cmd.Context(), interval, count)
			}
			return runNVLink(cmd.Context(), all)
		},
	}
	f := cmd.Flags()
	f.BoolVarP(&all, "all", "a", false, "list every link, not only the ones that need attention")
	f.BoolVarP(&watch, "watch", "w", false, "show live NVLink throughput per GPU")
	f.DurationVarP(&interval, "interval", "i", time.Second, "sampling interval for --watch")
	f.IntVarP(&count, "count", "n", 0, "with --watch: exit after this many frames (0 = until Ctrl-C)")
	return cmd
}

// NVLinkReport is `gpudx nvlink --json`.
type NVLinkReport struct {
	GPUs     []smi.NVLinkGPU   `json:"gpus"`
	Findings []insight.Finding `json:"findings"`
}

func hasNVLink(links []smi.NVLinkGPU) bool {
	for _, g := range links {
		if _, t := g.ActiveLinks(); t > 0 {
			return true
		}
	}
	return false
}

func nvlinkFindings(links []smi.NVLinkGPU) []insight.Finding {
	if !hasNVLink(links) {
		return []insight.Finding{{Level: ui.Info, Code: "no-nvlink",
			Title: "no NVLink on these GPUs: GPU-to-GPU traffic goes over PCIe",
			Hint:  "`gpudx topo` shows the PCIe paths between GPUs"}}
	}
	var issues []insight.Issue
	for _, g := range links {
		issues = append(issues, insight.LinkIssues(g)...)
	}
	fs := insight.Group(issues)
	if len(fs) == 0 {
		active, gpus, bw := 0, 0, map[float64]bool{}
		perGPU := map[int]bool{}
		speeds := map[float64]bool{}
		for _, g := range links {
			a, t := g.ActiveLinks()
			if t == 0 {
				continue
			}
			gpus++
			active += a
			perGPU[a] = true
			bw[g.Bandwidth()] = true
			for _, l := range g.Links {
				if l.Active {
					speeds[l.SpeedGBs.F()] = true
				}
			}
		}
		title := fmt.Sprintf("all %d NVLinks up on %d GPUs, no errors", active, gpus)
		if len(perGPU) == 1 && len(speeds) == 1 && len(bw) == 1 {
			for a := range perGPU {
				for s := range speeds {
					title = fmt.Sprintf("all %d NVLinks up on %d GPUs (%d × %s = %s each way per GPU), no errors",
						active, gpus, a, gbs(s), gbs(float64(a)*s))
				}
			}
		}
		fs = append(fs, insight.Finding{Level: ui.Good, Code: "nvlink-ok", Title: title,
			Hint: "`gpudx nvlink --watch` shows whether the links actually carry traffic"})
	}
	insight.Sort(fs)
	return fs
}

func trimFloat(f float64) string {
	s := strconv.FormatFloat(f, 'f', 3, 64)
	for len(s) > 0 && s[len(s)-1] == '0' {
		s = s[:len(s)-1]
	}
	if len(s) > 0 && s[len(s)-1] == '.' {
		s = s[:len(s)-1]
	}
	return s
}

func runNVLink(ctx context.Context, all bool) error {
	links, err := smi.NVLinks(ctx)
	if err != nil {
		return fail(err)
	}
	rep := NVLinkReport{GPUs: links, Findings: nvlinkFindings(links)}
	if app.Opts.JSON {
		return ui.JSON(rep)
	}
	hints := printFindings(rep.Findings, 0)
	if !hasNVLink(links) {
		printHints(hints, 2)
		return nil
	}
	ui.Println()

	countersKnown := false
	t := ui.NewTable("GPU", "LINKS", "SPEED", "BANDWIDTH", "REPLAY", "RECOVERY", "CRC", "TX TOTAL", "RX TOTAL").AlignRight(0, 3, 4, 5, 6, 7, 8)
	for _, g := range links {
		a, n := g.ActiveLinks()
		if n == 0 {
			t.Row(strconv.Itoa(g.Index), ui.Dim("none"), "", "", "", "", "", "", "")
			continue
		}
		up := fmt.Sprintf("%d/%d up", a, n)
		switch {
		case a == 0:
			up = ui.C(ui.Bad, up)
		case a < n:
			up = ui.C(ui.Warn, up)
		default:
			up = ui.C(ui.Good, up)
		}
		tx, rx, ok := g.Traffic()
		txs, rxs := ui.Dim("n/a"), ui.Dim("n/a")
		if ok {
			txs, rxs = ui.Bytes(tx*1024), ui.Bytes(rx*1024)
			countersKnown = true
		}
		t.Row(strconv.Itoa(g.Index), up, speedCell(g), gbs(g.Bandwidth()),
			errSum(g, "Replay", ui.Warn), errSum(g, "Recovery", ui.Bad), errSum(g, "CRC", ui.Warn), txs, rxs)
	}
	cap := "BANDWIDTH = sum of active link speeds, each direction · errors summed over links"
	if countersKnown {
		cap += " · TX/RX = data moved since the counters were last reset"
	}
	t.Caption(cap)
	t.Print()

	// Individual links: the ones that need attention, or all of them with --all.
	lt := ui.NewTable("GPU", "LINK", "STATE", "SPEED", "TX", "RX", "REPLAY", "RECOVERY", "CRC").AlignRight(0, 1, 4, 5, 6, 7, 8)
	for _, g := range links {
		for _, l := range g.Links {
			if l.State == "" && !all {
				continue
			}
			if !all && l.Active && l.ErrorTotal() == 0 {
				continue
			}
			state := ui.C(ui.Good, "up")
			if !l.Active {
				state = ui.C(ui.Warn, "inactive")
			}
			speed := ui.Dim("-")
			if l.SpeedGBs.OK() {
				speed = trimFloat(l.SpeedGBs.F()) + " GB/s"
			}
			lt.Row(strconv.Itoa(g.Index), strconv.Itoa(l.ID), state, speed, kib(l.TxKiB), kib(l.RxKiB),
				errCell(l.Error("Replay"), ui.Warn), errCell(l.Error("Recovery"), ui.Bad), errCell(l.Error("CRC"), ui.Warn))
		}
	}
	if lt.Len() > 0 {
		ui.Println()
		if all {
			lt.Title("Links")
		} else {
			lt.Title("Links needing attention")
		}
		lt.Print()
	}
	printHints(hints, 3)
	return nil
}

// gbs formats a bandwidth: "300 GB/s", "478 GB/s", "26.6 GB/s".
func gbs(v float64) string {
	if v >= 100 {
		return fmt.Sprintf("%.0f GB/s", v)
	}
	return trimFloat(math.Round(v*10)/10) + " GB/s"
}

func speedCell(g smi.NVLinkGPU) string {
	speeds := map[string]bool{}
	for _, l := range g.Links {
		if l.Active && l.SpeedGBs.OK() {
			speeds[trimFloat(l.SpeedGBs.F())] = true
		}
	}
	if len(speeds) == 1 {
		for s := range speeds {
			return s + " GB/s"
		}
	}
	if len(speeds) == 0 {
		return ui.Dim("-")
	}
	return ui.C(ui.Warn, "mixed")
}

func kib(v smi.Value) string {
	if !v.OK() {
		return ui.Dim("-")
	}
	return ui.Bytes(v.F() * 1024)
}

func errSum(g smi.NVLinkGPU, name string, lvl ui.Level) string {
	total, known := 0.0, false
	for _, l := range g.Links {
		if v := l.Error(name); v.OK() {
			total += v.F()
			known = true
		}
	}
	if !known {
		return ui.Dim("n/a")
	}
	return errCell(smi.Value(total), lvl)
}

func errCell(v smi.Value, lvl ui.Level) string {
	switch {
	case !v.OK():
		return ui.Dim("-")
	case v > 0:
		return ui.C(lvl, fmt.Sprintf("%.0f", v.F()))
	}
	return ui.Dim("0")
}

// ---- --watch ----------------------------------------------------------------------

// NVLinkRate is one GPU in a `nvlink --watch --json` frame.
type NVLinkRate struct {
	Index     int     `json:"index"`
	UtilPct   float64 `json:"util_pct"`
	TxGBs     float64 `json:"tx_gbs"`
	RxGBs     float64 `json:"rx_gbs"`
	MaxGBs    float64 `json:"bandwidth_gbs"` // per direction
	TxTotalGB float64 `json:"tx_since_start_gb"`
	RxTotalGB float64 `json:"rx_since_start_gb"`
}

// NVLinkFrame is one `nvlink --watch --json` line.
type NVLinkFrame struct {
	Time     time.Time         `json:"time"`
	Seconds  float64           `json:"seconds"`
	GPUs     []NVLinkRate      `json:"gpus"`
	Findings []insight.Finding `json:"findings"`
}

type counterSnap struct {
	at     time.Time
	tx, rx map[int]float64 // KiB per GPU
}

func readCounters(ctx context.Context) (counterSnap, error) {
	cs, err := smi.NVLinkCounters(ctx)
	if err != nil {
		return counterSnap{}, err
	}
	s := counterSnap{at: time.Now(), tx: map[int]float64{}, rx: map[int]float64{}}
	any := false
	for _, g := range cs {
		tx, rx, ok := g.Traffic()
		if ok {
			s.tx[g.Index], s.rx[g.Index] = tx, rx
			any = true
		}
	}
	if !any && hasLinks(cs) {
		return s, fmt.Errorf("nvidia-smi nvlink -gt d printed no data counters")
	}
	return s, nil
}

func hasLinks(gs []smi.NVLinkGPU) bool {
	for _, g := range gs {
		if len(g.Links) > 0 {
			return true
		}
	}
	return false
}

func runNVLinkWatch(ctx context.Context, interval time.Duration, count int) error {
	status, err := smi.NVLinkStatus(ctx)
	if err != nil {
		return fail(err)
	}
	if !hasNVLink(status) {
		if app.Opts.JSON {
			return ui.JSON(NVLinkReport{GPUs: status, Findings: nvlinkFindings(status)})
		}
		printHints(printFindings(nvlinkFindings(status), 0), 2)
		return nil
	}
	bw := map[int]float64{}
	for _, g := range status {
		bw[g.Index] = g.Bandwidth()
	}
	first, err := readCounters(ctx)
	if err != nil {
		return fail(&smi.Error{What: "NVLink data counters are not available: " + err.Error(),
			Hint: "drivers before R5xx use `nvidia-smi nvlink -g 0`; `gpudx nvlink` still shows link state and errors", Err: err})
	}
	prev := first
	return runLive(ctx, interval, count, func(ctx context.Context, frame int) (string, error) {
		select {
		case <-ctx.Done():
			return "", ctx.Err()
		case <-time.After(interval):
		}
		cur, err := readCounters(ctx)
		if err != nil {
			return "", err
		}
		util := map[int]float64{}
		if ss, err := smi.Poll(ctx); err == nil {
			for _, s := range ss {
				util[s.Index] = s.Util.F()
			}
		}
		dt := cur.at.Sub(prev.at).Seconds()
		total := cur.at.Sub(first.at).Seconds()
		fr := NVLinkFrame{Time: cur.at, Seconds: dt}
		for _, g := range status {
			if bw[g.Index] == 0 {
				continue
			}
			u, ok := util[g.Index]
			if !ok {
				u = math.NaN()
			}
			fr.GPUs = append(fr.GPUs, NVLinkRate{
				Index: g.Index, UtilPct: u, MaxGBs: bw[g.Index],
				TxGBs:     rate(cur.tx[g.Index]-prev.tx[g.Index], dt),
				RxGBs:     rate(cur.rx[g.Index]-prev.rx[g.Index], dt),
				TxTotalGB: (cur.tx[g.Index] - first.tx[g.Index]) * 1024 / 1e9,
				RxTotalGB: (cur.rx[g.Index] - first.rx[g.Index]) * 1024 / 1e9,
			})
		}
		prev = cur
		fr.Findings = watchFindings(fr.GPUs, total)
		if app.Opts.JSON {
			for i := range fr.GPUs {
				if math.IsNaN(fr.GPUs[i].UtilPct) {
					fr.GPUs[i].UtilPct = -1
				}
			}
			b, err := json.Marshal(fr)
			return string(b) + "\n", err
		}
		return capture(func() { renderNVLinkWatch(fr, interval, frame, count) }), nil
	})
}

// rate converts a KiB delta over dt seconds into GB/s (counter resets read as 0).
func rate(dKiB, dt float64) float64 {
	if dt <= 0 || dKiB <= 0 {
		return 0
	}
	return dKiB * 1024 / dt / 1e9
}

// quietGBs: below this per-GPU average, NVLink counts as idle.
const quietGBs = 0.05

func watchFindings(gs []NVLinkRate, seconds float64) []insight.Finding {
	if runx.Replaying() {
		return []insight.Finding{{Level: ui.Info, Code: "replay",
			Title: "replaying fixtures: recorded counters never change, so rates read 0 (run on a GPU node for live numbers)"}}
	}
	var busy, busyQuiet, moving []int
	var sum float64
	for _, g := range gs {
		avg := (g.TxTotalGB + g.RxTotalGB) / math.Max(seconds, 1e-9)
		if avg > quietGBs {
			moving = append(moving, g.Index)
		}
		sum += g.TxGBs + g.RxGBs
		if g.UtilPct >= 50 {
			busy = append(busy, g.Index)
			if avg <= quietGBs {
				busyQuiet = append(busyQuiet, g.Index)
			}
		}
	}
	switch {
	case len(busy) >= 2 && len(busyQuiet) == len(busy):
		return []insight.Finding{{Level: ui.Warn, Code: "nvlink-quiet", GPUs: busyQuiet,
			Title: fmt.Sprintf("%s busy but NVLink carries ~0 GB/s", insight.GPUList(busyQuiet)),
			Why: "a multi-GPU job that communicates should move data over NVLink every step; " +
				"either the ranks do not talk to each other, or NCCL fell back to SHM/sockets",
			Hint: "check NCCL's transport with `gpudx logs transport <log>` (look for P2P vs SHM/NET/Socket)"}}
	case len(moving) > 0:
		return []insight.Finding{{Level: ui.Good, Code: "nvlink-traffic", GPUs: moving,
			Title: fmt.Sprintf("NVLink carrying %.1f GB/s across %s", sum, insight.GPUList(moving))}}
	case len(busy) == 1:
		return []insight.Finding{{Level: ui.Info, Code: "nvlink-quiet",
			Title: fmt.Sprintf("only %s is busy and NVLink is quiet: a single-GPU job?", insight.GPUList(busy))}}
	}
	return []insight.Finding{{Level: ui.Info, Code: "nvlink-idle", Title: "no NVLink traffic and no busy GPUs"}}
}

func renderNVLinkWatch(fr NVLinkFrame, interval time.Duration, frame, count int) {
	head := ui.Accent("gpudx nvlink --watch") + dot() + "every " + interval.String() + dot() + fr.Time.Format("15:04:05")
	if ui.IsTTY() {
		head += dot() + ui.Dim("Ctrl-C to quit")
	} else if count > 0 {
		head += dot() + ui.Dim(fmt.Sprintf("frame %d/%d", frame, count))
	}
	ui.Println(head + replayNote())
	t := ui.NewTable("GPU", "UTIL", "TX", "RX", "MOVED").AlignRight(0, 4).Compact()
	for _, g := range fr.GPUs {
		lvl := ui.Info
		t.Row(strconv.Itoa(g.Index),
			utilCell(smi.Value(g.UtilPct), ui.Unknown, 6),
			gbsCell(g.TxGBs, g.MaxGBs, lvl),
			gbsCell(g.RxGBs, g.MaxGBs, lvl),
			fmt.Sprintf("%.1f GB", g.TxTotalGB+g.RxTotalGB))
	}
	t.Caption(fmt.Sprintf("bars scaled to the GPU's NVLink bandwidth per direction (%s) · MOVED = Tx+Rx since start",
		gbs(maxBW(fr.GPUs))))
	t.Print()
	printFindings(fr.Findings, 2)
}

func gbsCell(v, maxV float64, lvl ui.Level) string {
	return ui.Bar(v, maxV, 12, lvl) + fmt.Sprintf(" %6.1f GB/s", v)
}

func maxBW(gs []NVLinkRate) float64 {
	m := 0.0
	for _, g := range gs {
		m = math.Max(m, g.MaxGBs)
	}
	return m
}
