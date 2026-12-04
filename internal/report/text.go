package report

import (
	"strings"

	"github.com/jadechip/gpudx/internal/ui"
)

// TextOptions tune the terminal rendering.
type TextOptions struct {
	Evidence bool // print evidence lines under findings (default true via Print)
	NoTitle  bool // skip the title line (when a command prints its own header)
}

// Print renders the document to the terminal (ui.Out) with colours when attached to a TTY.
func (d *Doc) Print() { d.PrintWith(TextOptions{Evidence: true}) }

// PrintWith renders the document with options.
func (d *Doc) PrintWith(o TextOptions) {
	if !o.NoTitle {
		head := ui.Bold(d.Title)
		if d.Subtitle != "" {
			head += ui.Dim(" · " + d.Subtitle)
		}
		ui.Println(head)
		ui.Println()
	}
	header := len(d.Sections) > 1 || len(d.QA) > 0
	if len(d.QA) > 0 {
		printQA(d.QA, o)
		if !header || len(d.Sections) == 0 {
			ui.Println()
		}
	}
	for _, s := range d.Sections {
		printSection(s, o, header)
	}
	if len(d.Actions) > 0 {
		ui.Println()
		ui.Section("Actions taken")
		for _, a := range d.Actions {
			lvl := ui.Info
			state := "not verified"
			if a.Resolved != nil {
				if *a.Resolved {
					lvl, state = ui.Good, "resolved"
				} else {
					lvl, state = ui.Bad, "not resolved"
				}
			}
			ui.Finding(lvl, "%s %s  %s", a.At.Format("15:04:05"), a.What, ui.Dim("("+state+")"))
			if a.Cmd != "" {
				ui.Println("  " + ui.Dim("$ "+a.Cmd))
			}
			if a.Result != "" {
				ui.Println("  " + a.Result)
			}
		}
	}
	for _, f := range d.Footer {
		ui.Println(ui.Dim(f))
	}
	if steps := d.Steps(); len(steps) > 0 {
		ui.Println()
		printSteps(steps)
	}
}

func printQA(qs []QA, o TextOptions) {
	w := 0
	for _, q := range qs {
		if n := len([]rune(q.Q)); n > w {
			w = n
		}
	}
	for _, q := range qs {
		pad := strings.Repeat(" ", w-len([]rune(q.Q)))
		lvl := q.Severity.Level()
		ans := q.A
		if lvl != ui.Unknown {
			ans = ui.C(lvl, ans)
		}
		ui.Printf("  %s%s  %s\n", ui.Bold(q.Q), pad, ans)
		if o.Evidence {
			for _, e := range q.Evidence {
				ui.Printf("  %s  %s\n", strings.Repeat(" ", w), ui.Dim(evidenceLine(e)))
			}
		}
	}
}

func printSection(s *Section, o TextOptions, header bool) {
	if header {
		title := s.Title
		if s.Summary != "" {
			title += ui.Dim(" · " + s.Summary)
		}
		ui.Section(title)
	} else if s.Summary != "" {
		ui.Println(ui.Dim(s.Summary))
	}
	if s.Skipped != "" {
		ui.Println(ui.Dim("  skipped: " + s.Skipped))
		return
	}
	if len(s.QA) > 0 {
		printQA(s.QA, o)
		ui.Println()
	}
	for _, f := range s.Findings {
		printFinding(f, o)
	}
	for _, t := range s.Tables {
		if len(s.Findings) > 0 || len(s.QA) > 0 {
			ui.Println()
		}
		printTable(t)
	}
	for _, n := range s.Notes {
		ui.Println(ui.Dim(n))
	}
	if len(s.Sources) > 0 && o.Evidence {
		ui.Println(ui.Dim("sources: " + strings.Join(s.Sources, " · ")))
	}
}

func printFinding(f Finding, o TextOptions) {
	title := f.Title
	if f.Preliminary {
		title += ui.Dim(" (preliminary)")
	}
	ui.Finding(f.Severity.Level(), "%s", title)
	if f.Detail != "" {
		for _, line := range strings.Split(f.Detail, "\n") {
			ui.Println("  " + ui.Dim(line))
		}
	}
	if o.Evidence {
		for _, e := range f.Evidence {
			ui.Println("  " + ui.Dim("· "+evidenceLine(e)))
		}
	}
}

func printTable(t *Table) {
	tt := ui.NewTable(t.Header...)
	if t.Title != "" {
		tt.Title(t.Title)
	}
	if t.Caption != "" {
		tt.Caption(t.Caption)
	}
	if len(t.AlignRight) > 0 {
		tt.AlignRight(t.AlignRight...)
	}
	for _, r := range t.Rows {
		cells := make([]string, len(r))
		for i, c := range r {
			if l := c.Severity.Level(); l != ui.Unknown {
				cells[i] = ui.C(l, c.Text)
			} else {
				cells[i] = c.Text
			}
		}
		tt.Row(cells...)
	}
	tt.Print()
}

func printSteps(steps []Step) {
	for _, st := range steps {
		line := st.Text
		if st.Cmd != "" {
			line += ": " + ui.Accent(st.Cmd)
		}
		if st.Changes {
			line += " " + ui.C(ui.Warn, "[makes changes]")
		}
		ui.Println(ui.Dim("→ ") + line)
	}
}

// PrintSteps prints next steps in the standard "→ text: cmd" form (for commands that
// render their own output but want the same hint style).
func PrintSteps(steps ...Step) { printSteps(steps) }

// String renders the document as plain text without colour (for tests and logs).
func (d *Doc) String() string {
	var b strings.Builder
	old := ui.Out
	ui.Out = &b
	defer func() { ui.Out = old }()
	d.Print()
	return b.String()
}

// fmtSev is a text marker for severities in Markdown.
func fmtSev(s Severity) string {
	switch s {
	case Bad:
		return "✗"
	case Warn:
		return "⚠"
	case Info:
		return "ℹ"
	case OK:
		return "✓"
	}
	return "·"
}
