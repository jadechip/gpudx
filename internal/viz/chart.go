package viz

import (
	"math"
	"strings"
	"time"

	"github.com/charmbracelet/lipgloss"

	"github.com/jadechip/gpudx/internal/ui"
)

// A line chart in braille (each cell is 2 dots wide and 4 tall):
//
//	400 W┤⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠒⠒⠢⠤⠤⠤⠤⠤⠤⠤
//	     │
//	  200┤
//	     │
//	    0┤                     ⣀⣀⣀
//	━━ GPU 0 89 W   ━━ GPU 1 66 W
//
// Every series is right-aligned on the last column (newest sample), one dot column per
// sample, so series of different lengths still line up in time.

// braille dot bits, [dx][dy] within a cell.
var brailleBit = [2][4]uint8{{0x01, 0x02, 0x04, 0x40}, {0x08, 0x10, 0x20, 0x80}}

func lineChart(series []Series, w, h int, ymax float64, unit string) []string {
	lines, _ := chartPlot(series, w, h, ymax, unit)
	return lines
}

// timeChart is a line chart with a time axis between the plot and the legend.
func timeChart(series []Series, w, h int, ymax float64, unit string, step time.Duration, now time.Time) []string {
	if h < 4 || w <= 0 {
		return lineChart(series, w, h, ymax, unit)
	}
	// One sample per cell (each drawn twice: a braille cell is two dots wide), so the
	// axis reads like a heatmap's above it: the same time per column.
	wide := make([]Series, len(series))
	for i, sr := range series {
		wide[i] = sr
		wide[i].Values = make([]float64, 0, 2*len(sr.Values))
		for _, v := range sr.Values {
			wide[i].Values = append(wide[i].Values, v, v)
		}
	}
	lines, plotW := chartPlot(wide, w, h-1, ymax, unit)
	axis := fit(strings.Repeat(" ", max(0, w-plotW))+ui.Dim(timeAxis(plotW, step, now)), w)
	return append(append(lines[:len(lines)-1:len(lines)-1], axis), lines[len(lines)-1])
}

// chartPlot draws the chart and says how many columns the plot (not the labels) has.
func chartPlot(series []Series, w, h int, ymax float64, unit string) ([]string, int) {
	if h <= 0 {
		return nil, 0
	}
	if w <= 0 {
		return make([]string, h), 0
	}
	plotH, legend := h, h >= 2
	if legend {
		plotH--
	}

	if !(finite(ymax) && ymax > 0) {
		dataMax := 0.0
		for _, s := range series {
			for _, v := range s.Values {
				if finite(v) && v > dataMax {
					dataMax = v
				}
			}
		}
		ymax = niceCeil(dataMax)
	}

	// y axis: max at the top, half way in the middle, 0 at the bottom
	labels := make([]string, plotH)
	labels[0] = withUnit(fmtNum(ymax), unit)
	if plotH > 1 {
		labels[plotH-1] = "0"
	}
	if mid := (plotH*4 - 1) / 2 / 4; plotH >= 3 && mid > 0 && mid < plotH-1 {
		labels[mid] = fmtNum(ymax / 2)
	}
	lw := 0
	for _, l := range labels {
		lw = max(lw, width(l))
	}
	plotW := w - lw - 1
	if plotW < 2 { // too narrow for labels: plot only
		lw, plotW = 0, w
	}

	Wd, Hd := plotW*2, plotH*4
	bits := make([][]uint8, plotH)
	owner := make([][]int, plotH) // the last series drawn in the cell, -2 = none
	for r := range bits {
		bits[r] = make([]uint8, plotW)
		owner[r] = make([]int, plotW)
		for c := range owner[r] {
			owner[r][c] = -2
		}
	}
	set := func(x, y, si int) {
		if x < 0 || x >= Wd || y < 0 || y >= Hd {
			return
		}
		bits[y/4][x/2] |= brailleBit[x%2][y%4]
		owner[y/4][x/2] = si
	}
	vline := func(x, y0, y1, si int) {
		if y0 > y1 {
			y0, y1 = y1, y0
		}
		for y := y0; y <= y1; y++ {
			set(x, y, si)
		}
	}
	ydot := func(v float64) int {
		return int(math.Round((1 - clamp01(v, ymax)) * float64(Hd-1)))
	}
	for si, s := range series {
		vals := s.Values
		if len(vals) > Wd {
			vals = vals[len(vals)-Wd:]
		}
		off := Wd - len(vals)
		prev, have := 0, false
		for i, v := range vals {
			if math.IsNaN(v) {
				have = false
				continue
			}
			x, y := off+i, ydot(v)
			if have {
				m := (prev + y) / 2
				vline(x-1, prev, m, si)
				vline(x, m, y, si)
			} else {
				set(x, y, si)
			}
			prev, have = y, true
		}
	}

	out := make([]string, 0, h)
	for r := 0; r < plotH; r++ {
		var ln run
		if lw > 0 {
			axis := "│"
			if labels[r] != "" {
				axis = "┤"
			}
			ln.add("dim", ui.DimS, padLeft(labels[r], lw)+axis)
		}
		for c := 0; c < plotW; c++ {
			if bits[r][c] == 0 {
				ln.plain(" ")
				continue
			}
			key, st := seriesStyle(series[owner[r][c]])
			ln.add(key, st, string(rune(0x2800+int(bits[r][c]))))
		}
		out = append(out, fit(ln.String(), w))
	}
	if legend {
		out = append(out, chartLegend(series, unit, w))
	}
	return out, plotW
}

func seriesStyle(s Series) (string, lipgloss.Style) {
	if s.Owner < 0 {
		return "", lipgloss.Style{}
	}
	return ownerKey(s.Owner), OwnerStyle(s.Owner)
}

// chartLegend is one line: "━━ GPU 0 212 W   ━━ GPU 1 89 W" (name and newest value, so
// it reads without colour too).
func chartLegend(series []Series, unit string, w int) string {
	if len(series) == 0 {
		return fit(ui.Dim("no data"), w)
	}
	var parts []string
	for _, s := range series {
		key, st := seriesStyle(s)
		mark := "━━"
		if key != "" {
			mark = st.Render(mark)
		}
		last := "?"
		for i := len(s.Values) - 1; i >= 0; i-- {
			if finite(s.Values[i]) {
				last = withUnit(fmtNum(s.Values[i]), unit)
				break
			}
		}
		item := mark
		if s.Name != "" {
			item += " " + s.Name
		}
		parts = append(parts, item+" "+last)
	}
	return fit(strings.Join(parts, "   "), w)
}
