package logs

import (
	"strconv"
	"strings"
	"time"

	"github.com/charmbracelet/lipgloss"

	"github.com/jadechip/gpudx/internal/ui"
)

// rankPalette gives every rank a stable colour so interleaved lines are easy to follow.
var rankPalette = []lipgloss.AdaptiveColor{
	{Light: "#0550ae", Dark: "#79c0ff"}, // blue
	{Light: "#8250df", Dark: "#d2a8ff"}, // purple
	{Light: "#116329", Dark: "#56d364"}, // green
	{Light: "#953800", Dark: "#ffa657"}, // orange
	{Light: "#bf3989", Dark: "#ff7b72"}, // pink
	{Light: "#1b7c83", Dark: "#39c5cf"}, // teal
	{Light: "#7d4e00", Dark: "#e3b341"}, // gold
	{Light: "#6639ba", Dark: "#a5d6ff"}, // light blue
}

func rankStyle(r int) lipgloss.Style {
	if r < 0 {
		return ui.DimS
	}
	return lipgloss.NewStyle().Foreground(rankPalette[r%len(rankPalette)]).Bold(true)
}

// rankBadge is "r12" in the rank's colour, padded to width.
func rankBadge(r int, width int) string {
	s := ""
	switch {
	case r >= 0:
		s = "r" + strconv.Itoa(r)
	}
	pad := ""
	if n := width - len(s); n > 0 {
		pad = strings.Repeat(" ", n)
	}
	if s == "" {
		return pad
	}
	return rankStyle(r).Render(s) + pad
}

var matchS = ui.WarnS.Bold(true)

// highlight renders s with the spans matched by locs emphasised.
func highlight(s string, locs [][]int) string {
	if len(locs) == 0 {
		return s
	}
	var b strings.Builder
	last := 0
	for _, l := range locs {
		if l[0] < last || l[1] <= l[0] {
			continue
		}
		b.WriteString(s[last:l[0]])
		b.WriteString(matchS.Render(s[l[0]:l[1]]))
		last = l[1]
	}
	b.WriteString(s[last:])
	return b.String()
}

// clockText formats a log time for tables: "03:52:30.916" (exact) or "03:52:30" when the
// line only had second precision.
func clockText(t time.Time) string {
	if t.IsZero() {
		return ""
	}
	if t.Nanosecond() == 0 {
		return t.Format("15:04:05")
	}
	return t.Format("15:04:05.000")
}
