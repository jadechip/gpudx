package jobview

import (
	"strings"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/muesli/termenv"

	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/ui"
)

// Layout helpers for the terminal app. The contract every view keeps: each line at most
// the terminal's width (cut, never wrapped by the terminal), and exactly the height it
// was given.

var (
	selS    = lipgloss.NewStyle().Reverse(true)
	tabOnS  = lipgloss.NewStyle().Reverse(true).Bold(true)
	tabOffS = lipgloss.NewStyle()
	keyS    = lipgloss.NewStyle().Bold(true)
)

// noColor: NO_COLOR, --no-color or not a terminal; then reverse video is gone too, and
// the cursor and the current tab need a visible mark of their own.
func noColor() bool { return lipgloss.ColorProfile() == termenv.Ascii }

// cut truncates s (styled or not) to w cells, ending in "…" when it had to cut.
func cut(s string, w int) string {
	if w <= 0 {
		return ""
	}
	if ansi.StringWidth(s) <= w {
		return s
	}
	return ansi.Truncate(s, w, "…")
}

// pad fills s with spaces up to w cells.
func pad(s string, w int) string {
	if gap := w - ansi.StringWidth(s); gap > 0 {
		return s + strings.Repeat(" ", gap)
	}
	return s
}

// spread puts left and right on one line of w cells; right goes first when there is no
// room for both (it is the shorter, more stable part), then left is cut.
func spread(left, right string, w int) string {
	lw, rw := ansi.StringWidth(left), ansi.StringWidth(right)
	if right == "" || rw+2 > w {
		return cut(left, w)
	}
	if lw+2+rw > w {
		left = cut(left, w-2-rw)
		lw = ansi.StringWidth(left)
	}
	return left + strings.Repeat(" ", max(2, w-lw-rw)) + right
}

// block makes lines exactly h long (cut, or padded with empty lines) and each at most w
// wide.
func block(lines []string, w, h int) []string {
	if h <= 0 {
		return nil
	}
	out := make([]string, 0, h)
	for _, l := range lines {
		if len(out) == h {
			break
		}
		out = append(out, cut(safeLine(l), w)) // the draw boundary: no escapes but our colours
	}
	for len(out) < h {
		out = append(out, "")
	}
	return out
}

// tail keeps the last n lines.
func tail(lines []string, n int) []string {
	if n <= 0 {
		return nil
	}
	if len(lines) > n {
		return lines[len(lines)-n:]
	}
	return lines
}

// keyHint is "⏎ open" with the key in bold.
func keyHint(pairs ...string) string {
	var parts []string
	for i := 0; i+1 < len(pairs); i += 2 {
		parts = append(parts, keyS.Render(pairs[i])+" "+ui.Dim(pairs[i+1]))
	}
	return strings.Join(parts, ui.Dim(" · "))
}

// tableRow is one rendered row: plain (for the cursor bar and filtering) and styled.
type tableRow struct {
	key    string // a stable identity across refreshes (e.g. the rank number)
	plain  string
	styled string
	lower  string // plain, lower case, for "/" filters
}

// table is a report.Table laid out once, so scrolling 512 rows costs nothing per frame.
type table struct {
	head    string
	width   int // of the widest row
	rows    []tableRow
	caption string
}

// layoutTable renders a report table without borders: aligned columns, bold header,
// cells coloured by severity, or by style when it returns something (the cursor row is
// drawn from the plain text instead, so colours never break the selection bar).
func layoutTable(t *report.Table, keys []string, style func(row, col int, text string) string) table {
	n := len(t.Header)
	wid := make([]int, n)
	for i, h := range t.Header {
		wid[i] = ansi.StringWidth(h)
	}
	for _, row := range t.Rows {
		for i := 0; i < n && i < len(row); i++ {
			wid[i] = max(wid[i], ansi.StringWidth(row[i].Text))
		}
	}
	right := map[int]bool{}
	for _, c := range t.AlignRight {
		right[c] = true
	}
	padCell := func(s string, i int, plainW int) string {
		gap := strings.Repeat(" ", max(0, wid[i]-plainW))
		if right[i] {
			return gap + s
		}
		return s + gap
	}
	var hb strings.Builder
	for i, h := range t.Header {
		if i > 0 {
			hb.WriteString("  ")
		}
		hb.WriteString(padCell(ui.Bold(h), i, ansi.StringWidth(h)))
	}
	out := table{head: strings.TrimRight(hb.String(), " "), caption: t.Caption}
	for i := range wid {
		out.width += wid[i]
		if i > 0 {
			out.width += 2
		}
	}
	for ri, row := range t.Rows {
		var pb, sb strings.Builder
		for i := 0; i < n; i++ {
			c := report.Cell{}
			if i < len(row) {
				c = row[i]
			}
			if i > 0 {
				pb.WriteString("  ")
				sb.WriteString("  ")
			}
			w := ansi.StringWidth(c.Text)
			pb.WriteString(padCell(c.Text, i, w))
			text := c.Text
			if lvl := c.Severity.Level(); lvl != ui.Unknown {
				text = ui.C(lvl, text)
			}
			if style != nil {
				if st := style(ri, i, c.Text); st != "" {
					text = st
				}
			}
			sb.WriteString(padCell(text, i, w))
		}
		r := tableRow{plain: pb.String(), styled: strings.TrimRight(sb.String(), " ")}
		r.lower = strings.ToLower(r.plain)
		if ri < len(keys) {
			r.key = keys[ri]
		}
		out.rows = append(out.rows, r)
	}
	return out
}

// filter keeps the rows whose text contains q (case-insensitive).
func (t table) filter(q string) []tableRow {
	if q == "" {
		return t.rows
	}
	q = strings.ToLower(q)
	var out []tableRow
	for _, r := range t.rows {
		if strings.Contains(r.lower, q) {
			out = append(out, r)
		}
	}
	return out
}

// drawRows draws the window of rows the list shows, with the cursor row highlighted.
func drawRows(rows []tableRow, l *list, h, w, tableW int) []string {
	l.clamp(len(rows), h)
	var out []string
	for i := l.off; i < len(rows) && i < l.off+h; i++ {
		r := rows[i]
		if i == l.cur {
			bar := pad(r.plain, tableW)
			if noColor() {
				out = append(out, cut("▶ "+bar, w))
			} else {
				out = append(out, "▶ "+selS.Render(cut(bar, w-2)))
			}
			continue
		}
		out = append(out, cut("  "+r.styled, w))
	}
	return out
}

// tableCache keeps laid-out tables until the data or the width changes.
type tableCache struct {
	ranks    *table
	ranksKey string
}
