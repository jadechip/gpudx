package report

import (
	"fmt"
	"io"
	"strings"
)

// Markdown writes the document as GitHub-flavoured Markdown, ready to paste into an issue.
func (d *Doc) Markdown(w io.Writer) error {
	p := func(format string, a ...any) { fmt.Fprintf(w, format, a...) }
	p("# %s\n\n", d.Title)
	meta := []string{}
	if d.Subtitle != "" {
		meta = append(meta, d.Subtitle)
	}
	meta = append(meta, "generated "+d.Generated.Format("2006-01-02 15:04:05 MST"))
	if d.Command != "" {
		meta = append(meta, "`"+d.Command+"`")
	}
	meta = append(meta, "gpudx "+d.Version)
	p("_%s_\n\n", strings.Join(meta, " · "))

	if len(d.QA) > 0 {
		mdQA(w, d.QA)
	}
	if fs := d.Findings(); len(fs) > 0 && len(d.Sections) > 1 {
		p("## Summary\n\n")
		for _, f := range fs {
			if f.Severity == Bad || f.Severity == Warn {
				p("- %s **%s**%s\n", fmtSev(f.Severity), mdEsc(f.Title), prelim(f))
			}
		}
		p("\n")
	}
	for _, s := range d.Sections {
		p("## %s\n\n", mdEsc(s.Title))
		if s.Summary != "" {
			p("%s\n\n", mdEsc(s.Summary))
		}
		if s.Skipped != "" {
			p("_Skipped: %s_\n\n", mdEsc(s.Skipped))
			continue
		}
		if len(s.QA) > 0 {
			mdQA(w, s.QA)
		}
		for _, f := range s.Findings {
			p("- %s **%s**%s\n", fmtSev(f.Severity), mdEsc(f.Title), prelim(f))
			if f.Detail != "" {
				for _, line := range strings.Split(f.Detail, "\n") {
					p("  %s\n", mdEsc(line))
				}
			}
			for _, e := range f.Evidence {
				p("  - %s\n", mdEvidence(e))
			}
		}
		if len(s.Findings) > 0 {
			p("\n")
		}
		for _, t := range s.Tables {
			mdTable(w, t)
		}
		for _, n := range s.Notes {
			p("_%s_\n\n", mdEsc(n))
		}
		if len(s.Sources) > 0 {
			p("<sub>Sources: %s</sub>\n\n", mdCodeList(s.Sources))
		}
	}
	if len(d.Actions) > 0 {
		p("## Actions taken\n\n| Time | Action | Command | Result | Resolved |\n|---|---|---|---|---|\n")
		for _, a := range d.Actions {
			res := "not verified"
			if a.Resolved != nil {
				res = map[bool]string{true: "yes", false: "no"}[*a.Resolved]
			}
			p("| %s | %s | %s | %s | %s |\n", a.At.Format("15:04:05"), mdCell(a.What), mdCode(a.Cmd), mdCell(a.Result), res)
		}
		p("\n")
	}
	if steps := d.Steps(); len(steps) > 0 {
		p("## Next steps\n\n")
		for _, st := range steps {
			line := mdEsc(st.Text)
			if st.Cmd != "" {
				line += ": `" + st.Cmd + "`"
			}
			if st.Changes {
				line += " **(makes changes)**"
			}
			p("- %s\n", line)
		}
		p("\n")
	}
	for _, f := range d.Footer {
		p("<sub>%s</sub>\n\n", mdEsc(f))
	}
	return nil
}

func mdQA(w io.Writer, qs []QA) {
	fmt.Fprintf(w, "| Question | Answer |\n|---|---|\n")
	for _, q := range qs {
		ans := mdCell(q.A)
		if q.Severity == Bad || q.Severity == Warn {
			ans = fmtSev(q.Severity) + " " + ans
		}
		fmt.Fprintf(w, "| **%s** | %s |\n", mdCell(q.Q), ans)
	}
	fmt.Fprintln(w)
}

func mdTable(w io.Writer, t *Table) {
	if t.Title != "" {
		fmt.Fprintf(w, "**%s**\n\n", mdEsc(t.Title))
	}
	fmt.Fprintf(w, "| %s |\n", strings.Join(mapStr(t.Header, mdCell), " | "))
	seps := make([]string, len(t.Header))
	for i := range seps {
		seps[i] = "---"
	}
	fmt.Fprintf(w, "|%s|\n", strings.Join(seps, "|"))
	for _, r := range t.Rows {
		cells := make([]string, len(t.Header))
		for i := range cells {
			if i < len(r) {
				c := mdCell(r[i].Text)
				if r[i].Severity == Bad || r[i].Severity == Warn {
					c = fmtSev(r[i].Severity) + " " + c
				}
				cells[i] = c
			}
		}
		fmt.Fprintf(w, "| %s |\n", strings.Join(cells, " | "))
	}
	if t.Caption != "" {
		fmt.Fprintf(w, "\n<sub>%s</sub>\n", mdEsc(t.Caption))
	}
	fmt.Fprintln(w)
}

func mdEvidence(e Evidence) string {
	var parts []string
	if e.Measured != "" {
		parts = append(parts, "measured "+mdEsc(e.Measured))
	}
	if e.Expected != "" {
		parts = append(parts, "expected "+mdEsc(e.Expected))
	}
	if e.Note != "" {
		parts = append(parts, mdEsc(e.Note))
	}
	s := strings.Join(parts, "; ")
	if e.Source != "" {
		s += " — " + mdCode(e.Source)
	}
	if !e.At.IsZero() {
		s += " at " + e.At.Format("15:04:05")
	}
	return s
}

func prelim(f Finding) string {
	if f.Preliminary {
		return " _(preliminary)_"
	}
	return ""
}

func mdEsc(s string) string {
	r := strings.NewReplacer("<", "&lt;", ">", "&gt;", "*", `\*`, "_", `\_`)
	return r.Replace(s)
}

func mdCell(s string) string {
	return strings.ReplaceAll(strings.ReplaceAll(mdEsc(s), "|", `\|`), "\n", "<br>")
}

func mdCode(s string) string {
	if s == "" {
		return ""
	}
	return "`" + strings.ReplaceAll(s, "`", "'") + "`"
}

func mdCodeList(ss []string) string { return strings.Join(mapStr(ss, mdCode), ", ") }

func mapStr(ss []string, f func(string) string) []string {
	out := make([]string, len(ss))
	for i, s := range ss {
		out[i] = f(s)
	}
	return out
}
