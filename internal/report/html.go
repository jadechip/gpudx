package report

import (
	"html/template"
	"io"
	"strings"
)

// HTML writes the document as one self-contained page (no external assets), readable in
// light and dark mode, suitable for attaching to a ticket.
func (d *Doc) HTML(w io.Writer) error {
	return pageTmpl.Execute(w, map[string]any{
		"D":        d,
		"Summary":  summaryFindings(d),
		"Steps":    d.Steps(),
		"Multi":    len(d.Sections) > 1,
		"Worst":    string(d.Worst()),
		"Verdict":  verdictWord(d.Worst()),
		"Generate": d.Generated.Format("2006-01-02 15:04:05 MST"),
	})
}

func summaryFindings(d *Doc) []Finding {
	var out []Finding
	for _, f := range d.Findings() {
		if f.Severity == Bad || f.Severity == Warn {
			out = append(out, f)
		}
	}
	return out
}

func verdictWord(s Severity) string {
	switch s {
	case Bad:
		return "problems found"
	case Warn:
		return "warnings"
	case OK, Info:
		return "no problems found"
	}
	return ""
}

var funcs = template.FuncMap{
	"sev":  func(s Severity) string { return string(s) },
	"mark": fmtSev,
	"ev": func(e Evidence) string {
		return evidenceLine(Evidence{Measured: e.Measured, Expected: e.Expected, Note: e.Note})
	},
	"time": func(e Evidence) string {
		if e.At.IsZero() {
			return ""
		}
		return e.At.Format("15:04:05")
	},
	"lines": func(s string) []string { return strings.Split(s, "\n") },
	"resolved": func(b *bool) string {
		if b == nil {
			return "not verified"
		}
		if *b {
			return "resolved"
		}
		return "not resolved"
	},
	"clock": func(a Action) string { return a.At.Format("15:04:05") },
}

var pageTmpl = template.Must(template.New("page").Funcs(funcs).Parse(`<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{.D.Title}}</title>
<style>
:root{--bg:#ffffff;--fg:#1f2328;--dim:#59636e;--line:#d1d9e0;--card:#f6f8fa;--ok:#1a7f37;--info:#0969da;--warn:#9a6700;--bad:#cf222e;--acc:#8250df}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--fg:#e6edf3;--dim:#9198a1;--line:#3d444d;--card:#151b23;--ok:#3fb950;--info:#4493f8;--warn:#d29922;--bad:#f85149;--acc:#ab7df8}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:32px 0 8px;padding-bottom:6px;border-bottom:1px solid var(--line)}
.meta{color:var(--dim);font-size:13px}.dim{color:var(--dim)}
.badge{display:inline-block;padding:2px 10px;border-radius:999px;font-size:13px;font-weight:600;border:1px solid currentColor;margin-top:8px}
.ok{color:var(--ok)}.info{color:var(--info)}.warn{color:var(--warn)}.bad{color:var(--bad)}
.qa{display:grid;grid-template-columns:max-content 1fr;gap:6px 16px;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 16px;margin:16px 0}
.qa b{white-space:nowrap}
ul.f{list-style:none;padding:0;margin:8px 0}ul.f>li{margin:8px 0;padding-left:22px;position:relative}
ul.f>li>.m{position:absolute;left:0;font-weight:700}
.detail,.evd{color:var(--dim);font-size:13.5px}.evd{margin:2px 0 0 0;padding-left:14px}
code{font:12.5px ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--card);border:1px solid var(--line);border-radius:4px;padding:0 4px}
.scroll{overflow-x:auto;margin:10px 0}
table{border-collapse:collapse;font-size:13.5px;min-width:50%}
th,td{border:1px solid var(--line);padding:4px 10px;text-align:left;vertical-align:top}
th{background:var(--card);text-align:center}
caption{caption-side:bottom;color:var(--dim);font-size:12.5px;text-align:left;padding-top:4px}
.ttitle{font-weight:600;margin-top:14px}
.chg{color:var(--warn);font-weight:600;font-size:12.5px}
.prelim{color:var(--dim);font-style:italic;font-weight:400}
footer{margin-top:40px;color:var(--dim);font-size:12.5px}
</style></head><body><main>
<h1>{{.D.Title}}</h1>
<div class="meta">{{if .D.Subtitle}}{{.D.Subtitle}} · {{end}}generated {{.Generate}}{{if .D.Command}} · <code>{{.D.Command}}</code>{{end}} · gpudx {{.D.Version}}</div>
{{if .Verdict}}<div class="badge {{.Worst}}">{{.Verdict}}</div>{{end}}
{{if .D.QA}}<div class="qa">{{range .D.QA}}<b>{{.Q}}</b><span class="{{sev .Severity}}">{{.A}}</span>{{end}}</div>{{end}}
{{if and .Multi .Summary}}<h2>Summary</h2><ul class="f">{{range .Summary}}<li><span class="m {{sev .Severity}}">{{mark .Severity}}</span>{{.Title}}{{if .Preliminary}} <span class="prelim">(preliminary)</span>{{end}}</li>{{end}}</ul>{{end}}
{{range .D.Sections}}
<h2>{{.Title}}</h2>{{if .Summary}}<div class="dim">{{.Summary}}</div>{{end}}
{{if .Skipped}}<p class="dim"><i>Skipped: {{.Skipped}}</i></p>{{else}}
{{if .QA}}<div class="qa">{{range .QA}}<b>{{.Q}}</b><span class="{{sev .Severity}}">{{.A}}</span>{{end}}</div>{{end}}
{{if .Findings}}<ul class="f">{{range .Findings}}<li><span class="m {{sev .Severity}}">{{mark .Severity}}</span><b>{{.Title}}</b>{{if .Preliminary}} <span class="prelim">(preliminary)</span>{{end}}
{{if .Detail}}<div class="detail">{{range lines .Detail}}{{.}}<br>{{end}}</div>{{end}}
{{range .Evidence}}<div class="evd">· {{ev .}}{{if .Source}} <code>{{.Source}}</code>{{end}}{{with time .}} at {{.}}{{end}}</div>{{end}}
</li>{{end}}</ul>{{end}}
{{range .Tables}}{{if .Title}}<div class="ttitle">{{.Title}}</div>{{end}}<div class="scroll"><table>
<tr>{{range .Header}}<th>{{.}}</th>{{end}}</tr>
{{range .Rows}}<tr>{{range .}}<td class="{{sev .Severity}}">{{.Text}}</td>{{end}}</tr>{{end}}
{{if .Caption}}<caption>{{.Caption}}</caption>{{end}}</table></div>{{end}}
{{range .Notes}}<div class="dim" style="font-size:13px">{{.}}</div>{{end}}
{{if .Sources}}<div class="dim" style="font-size:12.5px;margin-top:6px">Sources: {{range $i, $s := .Sources}}{{if $i}}, {{end}}<code>{{$s}}</code>{{end}}</div>{{end}}
{{end}}{{end}}
{{if .D.Actions}}<h2>Actions taken</h2><div class="scroll"><table><tr><th>Time</th><th>Action</th><th>Command</th><th>Result</th><th>Outcome</th></tr>
{{range .D.Actions}}<tr><td>{{clock .}}</td><td>{{.What}}</td><td>{{if .Cmd}}<code>{{.Cmd}}</code>{{end}}</td><td>{{.Result}}</td><td>{{resolved .Resolved}}</td></tr>{{end}}</table></div>{{end}}
{{if .Steps}}<h2>Next steps</h2><ul>{{range .Steps}}<li>{{.Text}}{{if .Cmd}}: <code>{{.Cmd}}</code>{{end}}{{if .Changes}} <span class="chg">makes changes</span>{{end}}</li>{{end}}</ul>{{end}}
<footer>{{range .D.Footer}}<div>{{.}}</div>{{end}}</footer>
</main></body></html>
`))
