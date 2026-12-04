// Package report is gpudx's common language for results. Investigations (hang, comm,
// around, progress, rank, report) are built from small deterministic probes; each probe
// returns a *Section of findings backed by evidence, and a *Doc collects sections and
// renders them as a terminal page, Markdown, HTML or JSON.
//
// The rule every finding follows: say what was measured, where it came from (command,
// file:line, metric), when, what was expected where that means something, what it means,
// and what to do next. Next steps that change a running job or the system are marked
// Changes, so readers (and agents) can tell diagnosis from intervention.
package report

import (
	"sort"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/ui"
)

// Severity of a finding, QA answer or table cell.
type Severity string

const (
	None Severity = ""
	OK   Severity = "ok"
	Info Severity = "info"
	Warn Severity = "warn"
	Bad  Severity = "bad"
)

// Level converts to the ui colour level.
func (s Severity) Level() ui.Level {
	switch s {
	case OK:
		return ui.Good
	case Info:
		return ui.Info
	case Warn:
		return ui.Warn
	case Bad:
		return ui.Bad
	}
	return ui.Unknown
}

// FromLevel converts a ui level (used by older packages) to a Severity.
func FromLevel(l ui.Level) Severity {
	switch l {
	case ui.Good:
		return OK
	case ui.Info:
		return Info
	case ui.Warn:
		return Warn
	case ui.Bad:
		return Bad
	}
	return None
}

func (s Severity) rank() int {
	switch s {
	case Bad:
		return 4
	case Warn:
		return 3
	case Info:
		return 2
	case OK:
		return 1
	}
	return 0
}

// Worst returns the most severe of the given severities.
func Worst(ss ...Severity) Severity {
	w := None
	for _, s := range ss {
		if s.rank() > w.rank() {
			w = s
		}
	}
	return w
}

// Evidence is one observation that supports a finding.
type Evidence struct {
	Source   string    `json:"source"`             // the command, file:line or metric it came from
	At       time.Time `json:"at,omitzero"`        // when it was observed (zero = now / unknown)
	Measured string    `json:"measured,omitempty"` // "4.2 GB/s bus bandwidth"
	Expected string    `json:"expected,omitempty"` // "≈31.5 GB/s (PCIe Gen4 x16, per direction)"
	Note     string    `json:"note,omitempty"`     // the interpretation, in plain words
}

// Step is a suggested next action.
type Step struct {
	Text    string `json:"text"`              // what and why, in plain words
	Cmd     string `json:"cmd,omitempty"`     // the exact command, if there is one
	Changes bool   `json:"changes,omitempty"` // true if it alters a running job or the system
	Ref     string `json:"ref,omitempty"`     // optional doc link
}

// Finding is one conclusion.
type Finding struct {
	Severity    Severity   `json:"severity"`
	Area        string     `json:"area,omitempty"` // gpu, health, link, nccl, job, logs, setup, metrics
	Title       string     `json:"title"`
	Detail      string     `json:"detail,omitempty"`
	Evidence    []Evidence `json:"evidence,omitempty"`
	Next        []Step     `json:"next,omitempty"`
	Preliminary bool       `json:"preliminary,omitempty"` // a rule-of-thumb comparison, not a proof
}

// QA is one line of a question-driven summary ("Stuck?" → "yes: no step for 4m12s").
type QA struct {
	Q        string     `json:"question"`
	A        string     `json:"answer"`
	Severity Severity   `json:"severity,omitempty"`
	Evidence []Evidence `json:"evidence,omitempty"`
}

// Cell is a table cell with an optional severity (coloured in the terminal and HTML).
type Cell struct {
	Text     string   `json:"text"`
	Severity Severity `json:"severity,omitempty"`
}

// Table is plain data; renderers decide how to draw it.
type Table struct {
	Title      string   `json:"title,omitempty"`
	Header     []string `json:"header"`
	Rows       [][]Cell `json:"rows"`
	Caption    string   `json:"caption,omitempty"`
	AlignRight []int    `json:"-"` // column indexes to right-align in the terminal
}

// NewTable starts a table.
func NewTable(header ...string) *Table { return &Table{Header: header} }

// Row adds a row of plain cells.
func (t *Table) Row(cells ...string) *Table {
	r := make([]Cell, len(cells))
	for i, c := range cells {
		r[i] = Cell{Text: c}
	}
	t.Rows = append(t.Rows, r)
	return t
}

// RowCells adds a row of cells with severities.
func (t *Table) RowCells(cells ...Cell) *Table {
	t.Rows = append(t.Rows, cells)
	return t
}

// C is shorthand for a coloured cell.
func C(s Severity, text string) Cell { return Cell{Text: text, Severity: s} }

// Section is what one probe returns.
type Section struct {
	ID       string    `json:"id"`
	Title    string    `json:"title"`
	Summary  string    `json:"summary,omitempty"` // one line under the title
	QA       []QA      `json:"qa,omitempty"`
	Findings []Finding `json:"findings,omitempty"`
	Tables   []*Table  `json:"tables,omitempty"`
	Notes    []string  `json:"notes,omitempty"`   // small print under the tables
	Sources  []string  `json:"sources,omitempty"` // commands and files this section used
	Skipped  string    `json:"skipped,omitempty"` // why the probe could not run (not an error)
	Data     any       `json:"data,omitempty"`    // the probe's raw structured result, for --json
}

// Add appends findings.
func (s *Section) Add(f ...Finding) *Section { s.Findings = append(s.Findings, f...); return s }

// AddTable appends a table.
func (s *Section) AddTable(t *Table) *Section { s.Tables = append(s.Tables, t); return s }

// Source records a command or file the section used (deduplicated).
func (s *Section) Source(src ...string) *Section {
	for _, x := range src {
		if x == "" {
			continue
		}
		dup := false
		for _, y := range s.Sources {
			if y == x {
				dup = true
				break
			}
		}
		if !dup {
			s.Sources = append(s.Sources, x)
		}
	}
	return s
}

// Worst is the most severe finding or QA answer in the section.
func (s *Section) Worst() Severity {
	w := None
	for _, f := range s.Findings {
		w = Worst(w, f.Severity)
	}
	for _, q := range s.QA {
		w = Worst(w, q.Severity)
	}
	return w
}

// Action records something gpudx did that changed a job or the system, and its outcome.
type Action struct {
	At       time.Time `json:"at"`
	What     string    `json:"what"`
	Cmd      string    `json:"cmd,omitempty"`
	Result   string    `json:"result,omitempty"`
	Resolved *bool     `json:"resolved,omitempty"` // nil = not verified
}

// Doc is a whole report.
type Doc struct {
	Title     string     `json:"title"`
	Subtitle  string     `json:"subtitle,omitempty"` // host · GPUs · driver, or the question asked
	Host      string     `json:"host,omitempty"`
	Command   string     `json:"command,omitempty"` // how it was produced: "gpudx comm"
	Generated time.Time  `json:"generated"`
	Version   string     `json:"gpudx_version"`
	QA        []QA       `json:"qa,omitempty"` // the question-driven summary at the top
	Sections  []*Section `json:"sections"`
	Actions   []Action   `json:"actions,omitempty"`
	Footer    []string   `json:"footer,omitempty"` // legends, rules of thumb
}

// New starts a document.
func New(title string) *Doc {
	return &Doc{Title: title, Generated: time.Now(), Version: app.Version}
}

// Add appends sections (nil sections are ignored, so probes can return nil to opt out).
func (d *Doc) Add(ss ...*Section) *Doc {
	for _, s := range ss {
		if s != nil {
			d.Sections = append(d.Sections, s)
		}
	}
	return d
}

// Findings returns every finding in the document, most severe first (stable within a
// severity, so sections keep their order).
func (d *Doc) Findings() []Finding {
	var all []Finding
	for _, s := range d.Sections {
		all = append(all, s.Findings...)
	}
	sort.SliceStable(all, func(i, j int) bool { return all[i].Severity.rank() > all[j].Severity.rank() })
	return all
}

// Worst is the most severe finding or answer in the document.
func (d *Doc) Worst() Severity {
	w := None
	for _, s := range d.Sections {
		w = Worst(w, s.Worst())
	}
	for _, q := range d.QA {
		w = Worst(w, q.Severity)
	}
	return w
}

// ExitCode is the conventional exit status for a document: 2 if anything is bad, else 0.
func (d *Doc) ExitCode() int {
	if d.Worst() == Bad {
		return 2
	}
	return 0
}

// Steps collects the distinct next steps of all findings, most severe findings first.
func (d *Doc) Steps() []Step {
	var out []Step
	seen := map[string]bool{}
	for _, f := range d.Findings() {
		for _, st := range f.Next {
			k := st.Text + "\x00" + st.Cmd
			if !seen[k] {
				seen[k] = true
				out = append(out, st)
			}
		}
	}
	return out
}

// evidenceLine renders evidence compactly as one line of plain text.
func evidenceLine(e Evidence) string {
	var parts []string
	if e.Measured != "" {
		parts = append(parts, e.Measured)
	}
	if e.Expected != "" {
		parts = append(parts, "expected "+e.Expected)
	}
	if e.Note != "" {
		parts = append(parts, e.Note)
	}
	tail := []string{}
	if e.Source != "" {
		tail = append(tail, e.Source)
	}
	if !e.At.IsZero() {
		tail = append(tail, e.At.Format("15:04:05"))
	}
	s := strings.Join(parts, " · ")
	if len(tail) > 0 {
		if s != "" {
			s += "  "
		}
		s += "[" + strings.Join(tail, " @ ") + "]"
	}
	return s
}
