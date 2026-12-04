package viz

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/muesli/termenv"

	"github.com/jadechip/gpudx/internal/ui"
)

// Colour handling. Every colour goes through lipgloss, so ui.Init's choice (NO_COLOR, a
// pipe → termenv.Ascii) switches it off. Pictures that need colour to carry a value
// (the heatmap, rank states) check colorOn and fall back to characters.

// colorOn reports whether styles will print colour at all.
func colorOn() bool { return lipgloss.ColorProfile() != termenv.Ascii }

// richColor reports 256 colours or more: enough for a smooth sequential scale.
func richColor() bool {
	p := lipgloss.ColorProfile()
	return p == termenv.TrueColor || p == termenv.ANSI256
}

// ownerColors tell jobs apart. They avoid green, yellow and red, which mean Good, Warn
// and Bad everywhere in gpudx.
var ownerColors = []lipgloss.AdaptiveColor{
	{Light: "#0550ae", Dark: "#6cb6ff"}, // blue
	{Light: "#bf3989", Dark: "#f778ba"}, // magenta
	{Light: "#1b7c83", Dark: "#56d4dd"}, // cyan
	{Light: "#6639ba", Dark: "#b392f0"}, // purple
	{Light: "#953800", Dark: "#ffa657"}, // orange (well away from warn's mustard)
	{Light: "#3e4cc9", Dark: "#a5b4fc"}, // periwinkle
}

// OwnerStyle is the style for owner (a job's position in the job list, as in
// GPUCard.OwnerColor): the colour on its cards' borders, heatmap labels and chart
// lines. OwnerNone is dim. Use it to colour a job's name elsewhere so it matches.
func OwnerStyle(owner int) lipgloss.Style {
	if owner < 0 {
		return ui.DimS
	}
	return lipgloss.NewStyle().Foreground(ownerColors[owner%len(ownerColors)])
}

// ownerKey names an owner's style for run merging.
func ownerKey(owner int) string {
	if owner < 0 {
		return "dim"
	}
	return "own" + strconv.Itoa(owner%len(ownerColors))
}

// StateLevel is the meaning of a state: compute is Good, spin is Warn, stopped and
// exited are Bad, the rest is Unknown (dim).
func StateLevel(s State) ui.Level {
	switch s {
	case StateCompute:
		return ui.Good
	case StateSpin:
		return ui.Warn
	case StateStopped, StateExited:
		return ui.Bad
	}
	return ui.Unknown
}

// StateStyle colours a state's word or cell: compute green, spin yellow, stopped and
// exited red, idle / free / unknown dim.
func StateStyle(s State) lipgloss.Style { return ui.Style(StateLevel(s)) }

func stateKey(s State) string { return "lvl" + strconv.Itoa(int(StateLevel(s))) }

// glyph is a state's cell in the world map. With colour every known state is a square
// in the state's colour; without colour the shape itself tells them apart.
func (s State) glyph() string {
	if colorOn() {
		if s == StateUnknown {
			return "?"
		}
		return "■"
	}
	switch s {
	case StateCompute:
		return "■"
	case StateSpin:
		return "▒"
	case StateIdle, StateFree:
		return "□"
	case StateStopped:
		return "║" // a pause sign (‖ is missing from common fonts)
	case StateExited:
		return "×"
	}
	return "?"
}

// heatRamp is the sequential scale for the heatmap: dark (nothing happening) to bright
// (flat out). Blue to ice-white, so it never reads as good/warn/bad. On a light
// terminal it runs pale to navy instead.
var heatRamp = []lipgloss.AdaptiveColor{
	{Light: "#eef4fa", Dark: "#232a35"},
	{Light: "#dbe9f6", Dark: "#1c3550"},
	{Light: "#c6dbef", Dark: "#1d4a70"},
	{Light: "#9ecae1", Dark: "#1f6090"},
	{Light: "#6baed6", Dark: "#2878ad"},
	{Light: "#4292c6", Dark: "#3a93c8"},
	{Light: "#2171b5", Dark: "#5cb0de"},
	{Light: "#08519c", Dark: "#8ccdee"},
	{Light: "#08306b", Dark: "#d2f0fc"},
}

// shades are the heat scale without colour: blank (0) to full block (max).
var shades = []string{" ", "░", "▒", "▓", "█"}

// run builds one line out of styled pieces, merging neighbours with the same style so
// a row of 200 cells costs a handful of escape codes (it matters on a lossy SSH link).
type run struct {
	out strings.Builder
	buf strings.Builder
	key string
	st  lipgloss.Style
}

// add appends s in style st; key identifies the style ("" = plain).
func (r *run) add(key string, st lipgloss.Style, s string) {
	if key != r.key {
		r.flush()
		r.key, r.st = key, st
	}
	r.buf.WriteString(s)
}

// plain appends unstyled text.
func (r *run) plain(s string) { r.add("", lipgloss.Style{}, s) }

func (r *run) flush() {
	if r.buf.Len() == 0 {
		return
	}
	if r.key == "" {
		r.out.WriteString(r.buf.String())
	} else {
		r.out.WriteString(r.st.Render(r.buf.String()))
	}
	r.buf.Reset()
}

func (r *run) String() string {
	r.flush()
	return r.out.String()
}

// width is the display width of styled text.
func width(s string) int { return ansi.StringWidth(s) }

// padLeft right-aligns styled s in exactly w cells.
func padLeft(s string, w int) string {
	if w <= 0 {
		return ""
	}
	if sw := width(s); sw < w {
		return strings.Repeat(" ", w-sw) + s
	}
	return fit(s, w)
}

// center centres plain or styled s in exactly w cells (extra space on the right).
func center(s string, w int) string {
	if w <= 0 {
		return ""
	}
	sw := width(s)
	if sw >= w {
		return fit(s, w)
	}
	l := (w - sw) / 2
	return strings.Repeat(" ", l) + s + strings.Repeat(" ", w-sw-l)
}

// spread puts left at the start and right at the end of exactly w cells; when both do
// not fit, left wins and right is dropped.
func spread(left, right string, w int) string {
	lw, rw := width(left), width(right)
	if lw+1+rw > w {
		return fit(left, w)
	}
	return left + strings.Repeat(" ", w-lw-rw) + right
}

// flow packs items (styled) into lines of at most w cells, separated by sep, and pads
// every line to exactly w. An item wider than w gets a line of its own, cut.
func flow(items []string, sep string, w int) []string {
	var out []string
	var cur string
	cw, sw := 0, width(sep)
	for _, it := range items {
		iw := width(it)
		switch {
		case cw == 0:
			cur, cw = it, iw
		case cw+sw+iw <= w:
			cur += sep + it
			cw += sw + iw
		default:
			out = append(out, fit(cur, w))
			cur, cw = it, iw
		}
	}
	if cw > 0 {
		out = append(out, fit(cur, w))
	}
	return out
}

// wrapWords word-wraps plain text to lines of exactly w cells, each rendered in st.
func wrapWords(text string, st lipgloss.Style, w int) []string {
	words := strings.Fields(text)
	if len(words) == 0 || w <= 0 {
		return nil
	}
	var lines []string
	cur := ""
	for _, wd := range words {
		switch {
		case cur == "":
			cur = wd
		case width(cur)+1+width(wd) <= w:
			cur += " " + wd
		default:
			lines = append(lines, cur)
			cur = wd
		}
	}
	lines = append(lines, cur)
	for i, l := range lines {
		lines[i] = fit(st.Render(l), w)
	}
	return lines
}

// blankLines returns n lines of w spaces.
func blankLines(n, w int) []string {
	out := make([]string, n)
	for i := range out {
		out[i] = strings.Repeat(" ", max(0, w))
	}
	return out
}

// finite reports a usable number (not NaN, not ±Inf).
func finite(f float64) bool { return !math.IsNaN(f) && !math.IsInf(f, 0) }

// clamp01 maps v/maxV into [0,1]; +Inf counts as max, -Inf and negatives as 0.
func clamp01(v, maxV float64) float64 {
	if maxV <= 0 || math.IsNaN(v) {
		return 0
	}
	f := v / maxV
	if math.IsNaN(f) {
		return 0
	}
	return math.Max(0, math.Min(1, f))
}

// fmtNum formats a value compactly for axes and legends: 0.5, 12, 250, 1.2k, 18k.
func fmtNum(v float64) string {
	if !finite(v) {
		return "?"
	}
	a := math.Abs(v)
	switch {
	case a >= 1e6:
		return trimZero(fmt.Sprintf("%.1f", v/1e6)) + "M"
	case a >= 1e4:
		return fmt.Sprintf("%.0fk", v/1e3)
	case a >= 1e3:
		return trimZero(fmt.Sprintf("%.1f", v/1e3)) + "k"
	case a >= 100 || a == math.Trunc(a):
		return fmt.Sprintf("%.0f", v)
	case a >= 10:
		return trimZero(fmt.Sprintf("%.1f", v))
	}
	return trimZero(fmt.Sprintf("%.2f", v))
}

func trimZero(s string) string {
	if strings.Contains(s, ".") {
		s = strings.TrimRight(strings.TrimRight(s, "0"), ".")
	}
	return s
}

// withUnit appends a unit: "250 W", "80%".
func withUnit(num, unit string) string {
	switch {
	case unit == "":
		return num
	case unit == "%" || strings.HasPrefix(unit, "°"):
		return num + unit
	}
	return num + " " + unit
}

// niceCeil rounds up to 1, 2, 2.5 or 5 × 10^k (an axis maximum that reads well).
func niceCeil(v float64) float64 {
	if !(v > 0) || math.IsInf(v, 0) {
		return 1
	}
	p := math.Pow(10, math.Floor(math.Log10(v)))
	for _, m := range []float64{1, 2, 2.5, 5, 10} {
		if m*p >= v*(1-1e-9) {
			return m * p
		}
	}
	return 10 * p
}

// commas formats 16384 as "16,384".
func commas(n int) string {
	s := strconv.Itoa(n)
	if n < 0 {
		return "-" + commas(-n)
	}
	for i := len(s) - 3; i > 0; i -= 3 {
		s = s[:i] + "," + s[i:]
	}
	return s
}

// plural returns "1 rank" / "3 ranks".
func plural(n int, word string) string {
	if n == 1 {
		return "1 " + word
	}
	return commas(n) + " " + word + "s"
}
