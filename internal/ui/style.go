// Package ui renders everything gpudx prints: colours, status badges, tables, bars and
// sparklines. Every command uses it so the output looks like one tool.
//
// Rules for command authors:
//   - Never print raw ANSI codes; use the styles here (they turn off for pipes / NO_COLOR).
//   - Colour carries meaning: Good = healthy, Warn = look at this, Bad = act now,
//     Info = neutral highlight, Dim = context you can skip.
//   - Support --json (app.Opts.JSON) by building a struct first, then either ui.JSON(v)
//     or render it as tables.
package ui

import (
	"os"

	"github.com/charmbracelet/lipgloss"
	"github.com/muesli/termenv"
	"golang.org/x/term"
)

// Level is the meaning of a value: it decides the colour and the badge.
type Level int

const (
	Unknown Level = iota
	Good
	Info
	Warn
	Bad
)

func (l Level) String() string {
	switch l {
	case Good:
		return "ok"
	case Info:
		return "info"
	case Warn:
		return "warn"
	case Bad:
		return "bad"
	}
	return "unknown"
}

// Worst returns the most severe level (Bad > Warn > Info > Good > Unknown).
func Worst(levels ...Level) Level {
	w := Unknown
	for _, l := range levels {
		if l > w {
			w = l
		}
	}
	return w
}

var (
	colorGood = lipgloss.AdaptiveColor{Light: "#1a7f37", Dark: "#3fb950"}
	colorInfo = lipgloss.AdaptiveColor{Light: "#0969da", Dark: "#58a6ff"}
	colorWarn = lipgloss.AdaptiveColor{Light: "#9a6700", Dark: "#d29922"}
	colorBad  = lipgloss.AdaptiveColor{Light: "#cf222e", Dark: "#f85149"}
	colorDim  = lipgloss.AdaptiveColor{Light: "#6e7781", Dark: "#8b949e"}
	colorAcc  = lipgloss.AdaptiveColor{Light: "#8250df", Dark: "#bc8cff"}
)

// Styles. Use them as ui.GoodS.Render("text") or the helpers below.
var (
	GoodS   = lipgloss.NewStyle().Foreground(colorGood)
	InfoS   = lipgloss.NewStyle().Foreground(colorInfo)
	WarnS   = lipgloss.NewStyle().Foreground(colorWarn)
	BadS    = lipgloss.NewStyle().Foreground(colorBad).Bold(true)
	DimS    = lipgloss.NewStyle().Foreground(colorDim)
	BoldS   = lipgloss.NewStyle().Bold(true)
	AccentS = lipgloss.NewStyle().Foreground(colorAcc).Bold(true)
	TitleS  = lipgloss.NewStyle().Bold(true).Foreground(colorAcc)
)

// Init configures colour output. Call once (the root command does).
func Init(noColor bool) {
	if noColor || os.Getenv("NO_COLOR") != "" || !IsTTY() {
		lipgloss.SetColorProfile(termenv.Ascii)
	}
}

// IsTTY reports whether stdout is a terminal.
func IsTTY() bool { return term.IsTerminal(int(os.Stdout.Fd())) }

// Width returns the terminal width, or 120 when unknown.
func Width() int {
	if w, _, err := term.GetSize(int(os.Stdout.Fd())); err == nil && w > 20 {
		return w
	}
	return 120
}

// Style returns the style for a level.
func Style(l Level) lipgloss.Style {
	switch l {
	case Good:
		return GoodS
	case Info:
		return InfoS
	case Warn:
		return WarnS
	case Bad:
		return BadS
	}
	return DimS
}

// C colours text by level: ui.C(ui.Bad, "rank 1").
func C(l Level, s string) string { return Style(l).Render(s) }

// Dim, Bold, Accent are shorthands.
func Dim(s string) string    { return DimS.Render(s) }
func Bold(s string) string   { return BoldS.Render(s) }
func Accent(s string) string { return AccentS.Render(s) }

// Icon is a one-character marker for a level: ✓ ℹ ⚠ ✗ ?
func Icon(l Level) string {
	switch l {
	case Good:
		return GoodS.Render("✓")
	case Info:
		return InfoS.Render("ℹ")
	case Warn:
		return WarnS.Render("⚠")
	case Bad:
		return BadS.Render("✗")
	}
	return DimS.Render("?")
}

// Badge is an icon plus a word, e.g. "✓ OK", "✗ FAIL".
func Badge(l Level) string {
	switch l {
	case Good:
		return GoodS.Render("✓ OK")
	case Info:
		return InfoS.Render("ℹ INFO")
	case Warn:
		return WarnS.Render("⚠ WARN")
	case Bad:
		return BadS.Render("✗ FAIL")
	}
	return DimS.Render("? N/A")
}
