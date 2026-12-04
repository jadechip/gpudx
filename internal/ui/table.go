package ui

import (
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/lipgloss/table"
)

// Out is where commands print. Tests can swap it.
var Out io.Writer = os.Stdout

// Table is a simple, consistent table. Cells may already be coloured with ui.C(...).
//
//	t := ui.NewTable("GPU", "UTIL", "POWER")
//	t.Row("0", ui.C(ui.Good, "98%"), "320 W")
//	t.Print()
//
// Look: a full grid (square borders, a line between every row, centred headers), which
// reads best for overview tables. Tables with more than GridMaxRows rows switch to compact
// (no lines between rows) so big outputs stay scannable; force either with Grid()/Compact().
type Table struct {
	headers []string
	rows    [][]string
	title   string
	caption string
	align   map[int]lipgloss.Position
	layout  int // 0 auto, 1 grid, 2 compact
}

// GridMaxRows is the row count above which auto layout drops the lines between rows.
var GridMaxRows = 12

var borderColor = lipgloss.AdaptiveColor{Light: "#8c959f", Dark: "#9198a1"}

// Grid forces lines between every row; Compact removes them (dense data, live views).
func (t *Table) Grid() *Table    { t.layout = 1; return t }
func (t *Table) Compact() *Table { t.layout = 2; return t }

func NewTable(headers ...string) *Table {
	return &Table{headers: headers, align: map[int]lipgloss.Position{}}
}

// Title is printed above the table; Caption (dim) below it.
func (t *Table) Title(s string) *Table   { t.title = s; return t }
func (t *Table) Caption(s string) *Table { t.caption = s; return t }

// AlignRight right-aligns the given column indexes (numbers read better that way).
func (t *Table) AlignRight(cols ...int) *Table {
	for _, c := range cols {
		t.align[c] = lipgloss.Right
	}
	return t
}

func (t *Table) Row(cells ...string) *Table {
	r := make([]string, len(t.headers))
	copy(r, cells)
	t.rows = append(t.rows, r)
	return t
}

func (t *Table) Len() int { return len(t.rows) }

func (t *Table) String() string {
	headerS := lipgloss.NewStyle().Bold(true).Padding(0, 1).Align(lipgloss.Center)
	cellS := lipgloss.NewStyle().Padding(0, 1)
	grid := t.layout == 1 || (t.layout == 0 && len(t.rows) <= GridMaxRows)
	tb := table.New().
		Border(lipgloss.NormalBorder()).
		BorderStyle(lipgloss.NewStyle().Foreground(borderColor)).
		BorderHeader(true).
		BorderColumn(true).
		BorderRow(grid).
		Headers(t.headers...).
		Rows(t.rows...).
		StyleFunc(func(row, col int) lipgloss.Style {
			if row == table.HeaderRow {
				return headerS
			}
			s := cellS
			if a, ok := t.align[col]; ok {
				s = s.Align(a)
			}
			return s
		})
	var b strings.Builder
	if t.title != "" {
		b.WriteString(TitleS.Render(t.title) + "\n")
	}
	b.WriteString(tb.Render())
	if t.caption != "" {
		b.WriteString("\n" + DimS.Render(t.caption))
	}
	return b.String()
}

func (t *Table) Print() { fmt.Fprintln(Out, t.String()) }

// Section prints a bold heading with a rule, used to separate parts of a report.
func Section(title string) {
	w := Width()
	if w > 100 {
		w = 100
	}
	rule := strings.Repeat("─", max(0, w-lipgloss.Width(title)-3))
	fmt.Fprintln(Out, "\n"+TitleS.Render(title)+" "+DimS.Render(rule))
}

// KV prints aligned "key  value" lines.
func KV(pairs ...[2]string) {
	wid := 0
	for _, p := range pairs {
		if w := lipgloss.Width(p[0]); w > wid {
			wid = w
		}
	}
	for _, p := range pairs {
		pad := strings.Repeat(" ", wid-lipgloss.Width(p[0]))
		fmt.Fprintf(Out, "  %s%s  %s\n", DimS.Render(p[0]), pad, p[1])
	}
}

// Println prints a line to ui.Out.
func Println(a ...any) { fmt.Fprintln(Out, a...) }

// Printf prints formatted text to ui.Out.
func Printf(format string, a ...any) { fmt.Fprintf(Out, format, a...) }

// Hint prints a dim "→ ..." line: the next thing the user could run.
func Hint(format string, a ...any) {
	fmt.Fprintln(Out, DimS.Render("→ "+fmt.Sprintf(format, a...)))
}

// Finding prints one conclusion line with an icon: the headline of a report.
func Finding(l Level, format string, a ...any) {
	fmt.Fprintf(Out, "%s %s\n", Icon(l), fmt.Sprintf(format, a...))
}
