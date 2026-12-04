package viz

import (
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/charmbracelet/lipgloss"

	"github.com/jadechip/gpudx/internal/ui"
)

// A heatmap (without colour; with colour every cell is a block on a dark→bright scale):
//
//	GPU 0  r0 ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░
//	GPU 1  r1 ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓            ← went dark: the culprit
//	          -1m                       now
//	          0 W ░▒▓█ 400 W   · no sample
//
// Rows are right-aligned on "now": the newest sample is always the last column, and
// columns left of a row's first sample stay blank.
// heatLayout is the label width and the number of sample columns of a heatmap.
func heatLayout(rows []HeatRow, w int) (lw, plotW int) {
	for _, r := range rows {
		lw = max(lw, width(r.Label))
	}
	lw = min(lw, max(4, w/4), 24)
	plotW = w - lw - 1
	if plotW < 1 {
		lw, plotW = max(0, w-2), min(w, 1)
	}
	return lw, plotW
}

func heatmap(rows []HeatRow, w int, step time.Duration, now time.Time) []string {
	if w <= 0 {
		return nil
	}
	if len(rows) == 0 {
		return []string{fit(ui.Dim("no samples yet"), w)}
	}
	lw, plotW := heatLayout(rows, w)

	// The scale: each row's Max; rows without one share the largest value seen.
	shared := 0.0
	for _, r := range rows {
		for _, v := range r.Values {
			if finite(v) && v > shared {
				shared = v
			}
		}
	}
	scaleOf := func(r HeatRow) float64 {
		if finite(r.Max) && r.Max > 0 {
			return r.Max
		}
		if shared > 0 {
			return shared
		}
		return 1
	}

	rich, on := richColor(), colorOn()
	out := make([]string, 0, len(rows)+2)
	for _, r := range rows {
		var ln run
		if lw > 0 {
			ln.add(ownerKey(r.Owner), OwnerStyle(r.Owner), fit(r.Label, lw))
			ln.plain(" ")
		}
		if r.States != nil {
			sts := r.States
			if len(sts) > plotW {
				sts = sts[len(sts)-plotW:]
			}
			ln.plain(strings.Repeat(" ", plotW-len(sts)))
			for _, s := range sts {
				ln.add(stateKey(s), StateStyle(s), stateCell(s, rich))
			}
			out = append(out, fit(ln.String(), w))
			continue
		}
		vals := r.Values
		if len(vals) > plotW {
			vals = vals[len(vals)-plotW:]
		}
		ln.plain(strings.Repeat(" ", plotW-len(vals)))
		mx := scaleOf(r)
		for _, v := range vals {
			key, st, ch := heatCell(v, mx, rich, on)
			ln.add(key, st, ch)
		}
		out = append(out, fit(ln.String(), w))
	}

	indent := strings.Repeat(" ", w-plotW)
	out = append(out, fit(indent+ui.Dim(timeAxis(plotW, step, now)), w))
	var legend []string
	byState, byValue := false, false
	for _, r := range rows {
		byState = byState || r.States != nil
		byValue = byValue || r.States == nil
	}
	if byState {
		legend = append(legend, stateLegend(rows, plotW, rich)...)
	}
	if byValue {
		legend = append(legend, heatLegend(rows, shared, rich, on)...)
	}
	for _, l := range flow(legend, "   ", plotW) {
		out = append(out, fit(indent+l, w))
	}
	return out
}

// stateCell is one classified sample. The shape alone tells the states apart, so it
// reads without colour; with 256+ colours compute is ▇, keeping neighbouring rows apart
// as in the value mode.
func stateCell(s State, rich bool) string {
	switch s {
	case StateCompute:
		if rich {
			return "▇"
		}
		return "█"
	case StateSpin:
		return "▒"
	case StateIdle:
		return "░"
	case StateStopped:
		return "■"
	case StateExited:
		return "×"
	case StateFree:
		return " "
	}
	return "·"
}

// stateLegend: "█ compute", "▒ spin", "░ idle", "■ stopped", then exited / free /
// unknown when they are in the last plotW samples (items, to flow).
func stateLegend(rows []HeatRow, plotW int, rich bool) []string {
	seen := map[State]bool{}
	for _, r := range rows {
		for _, s := range r.States[max(0, len(r.States)-plotW):] {
			seen[s] = true
		}
	}
	item := func(s State, word string) string {
		return StateStyle(s).Render(stateCell(s, rich)) + " " + word
	}
	items := []string{
		item(StateCompute, "compute"), item(StateSpin, "spin"),
		item(StateIdle, "idle"), item(StateStopped, "stopped"),
	}
	if seen[StateExited] {
		items = append(items, item(StateExited, "exited"))
	}
	if seen[StateFree] {
		items = append(items, ui.Dim("blank")+" free")
	}
	for s := range seen {
		if s == StateUnknown || s < 0 || s > StateFree {
			items = append(items, item(StateUnknown, "unknown"))
			break
		}
	}
	return items
}

// heatCell is one sample: a coloured block, or a shade character without colour.
func heatCell(v, mx float64, rich, on bool) (key string, st lipgloss.Style, ch string) {
	if math.IsNaN(v) {
		return "dim", ui.DimS, "·"
	}
	f := clamp01(v, mx)
	i := 1 + int(math.Round(f*float64(len(shades)-2))) // a sample is at least ░: blank is no data
	if rich {                                          // the shade carries the value, the colour helps: readable without telling colours apart
		j := int(math.Round(f * float64(len(heatRamp)-1)))
		return fmt.Sprintf("heat%d|%d", j, i), lipgloss.NewStyle().Foreground(heatRamp[j]), shades[i]
	}
	if on { // 16 colours: shades, tinted
		j := int(math.Round(f * float64(len(heatRamp)-1)))
		return fmt.Sprintf("heat%d", j), lipgloss.NewStyle().Foreground(heatRamp[j]), shades[i]
	}
	return "", lipgloss.Style{}, shades[i]
}

// heatLegend: "0 W ░▒▓█ 400 W", "· no sample".
func heatLegend(rows []HeatRow, shared float64, rich, on bool) []string {
	unit := ""
	for _, r := range rows {
		if r.Unit != "" {
			unit = r.Unit
			break
		}
	}
	lo, hi := 1e300, 0.0
	for _, r := range rows {
		m := r.Max
		if !(finite(m) && m > 0) {
			m = shared
		}
		if m > 0 {
			lo, hi = math.Min(lo, m), math.Max(hi, m)
		}
	}
	top := withUnit(fmtNum(hi), unit)
	switch {
	case hi <= 0:
		top = "max"
	case lo < hi:
		top = "row max " + ui.Dim("("+withUnit(fmtNum(lo)+"–"+fmtNum(hi), unit)+")")
	}

	var ramp run
	switch {
	case rich, on:
		for i, s := range shades[1:] {
			j := (i + 1) * (len(heatRamp) - 1) / (len(shades) - 1)
			ramp.add(fmt.Sprintf("heat%d", j), lipgloss.NewStyle().Foreground(heatRamp[j]), s)
		}
	default:
		ramp.plain(strings.Join(shades[1:], ""))
	}
	scale := withUnit("0", unit) + " " + ramp.String() + " " + top
	return []string{scale, ui.Dim("· no sample")}
}

// timeAxis is plotW cells of labels under a heatmap whose last column is now and whose
// columns are step apart: "-10m        -5m         now 07:26:05".
func timeAxis(plotW int, step time.Duration, now time.Time) string {
	if plotW <= 0 {
		return ""
	}
	buf := []rune(strings.Repeat(" ", plotW))
	used := make([]bool, plotW)
	put := func(start int, s string) bool {
		r := []rune(s)
		if start < 0 || start+len(r) > plotW {
			return false
		}
		for i := max(0, start-1); i < min(plotW, start+len(r)+1); i++ {
			if used[i] {
				return false
			}
		}
		for i, c := range r {
			buf[start+i] = c
			used[start+i] = true
		}
		return true
	}
	nowLbl := "now"
	if !now.IsZero() && plotW >= 40 {
		nowLbl = "now " + now.Format("15:04:05")
	}
	if !put(plotW-len([]rune(nowLbl)), nowLbl) {
		put(plotW-3, "now")
	}
	if step > 0 {
		const minGap = 10 // columns between ticks
		iv := time.Duration(0)
		for _, c := range []time.Duration{
			time.Second, 2 * time.Second, 5 * time.Second, 10 * time.Second, 15 * time.Second,
			30 * time.Second, time.Minute, 2 * time.Minute, 5 * time.Minute, 10 * time.Minute,
			15 * time.Minute, 30 * time.Minute, time.Hour, 2 * time.Hour, 3 * time.Hour,
			6 * time.Hour, 12 * time.Hour, 24 * time.Hour,
		} {
			if c >= step*minGap {
				iv = c
				break
			}
		}
		if iv == 0 {
			iv = step * minGap
		}
		for k := 1; ; k++ {
			off := float64(time.Duration(k)*iv) / float64(step)
			if off > float64(plotW) {
				break
			}
			col := plotW - 1 - int(math.Round(off))
			if col < 0 {
				break
			}
			lbl := "-" + agoText(time.Duration(k)*iv)
			put(col-len(lbl)/2, lbl)
		}
	}
	return string(buf)
}

// agoText formats a duration for the time axis: 30s, 5m, 1h30m, 2d.
func agoText(d time.Duration) string {
	switch {
	case d < time.Minute:
		return fmt.Sprintf("%ds", int(d.Seconds()))
	case d < time.Hour:
		if s := int(d.Seconds()) % 60; s != 0 {
			return fmt.Sprintf("%dm%02ds", int(d.Minutes()), s)
		}
		return fmt.Sprintf("%dm", int(d.Minutes()))
	case d < 48*time.Hour:
		if m := int(d.Minutes()) % 60; m != 0 {
			return fmt.Sprintf("%dh%02dm", int(d.Hours()), m)
		}
		return fmt.Sprintf("%dh", int(d.Hours()))
	}
	return fmt.Sprintf("%dd", int(d.Hours()/24))
}
