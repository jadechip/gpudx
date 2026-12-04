package report

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/spf13/cobra"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/ui"
)

// Output is the -o/--output and --format flags every investigation command shares.
type Output struct {
	Path   string // -o FILE: format from the extension (.md, .html, .json, .txt)
	Format string // --format text|md|html|json, printed to stdout
}

// AddFlags registers -o/--output and --format on cmd.
func (o *Output) AddFlags(cmd *cobra.Command) {
	cmd.Flags().StringVarP(&o.Path, "output", "o", "", "also write the result to FILE (.md, .html, .json or .txt)")
	cmd.Flags().StringVar(&o.Format, "format", "", "print as text, md, html or json instead of the terminal view")
}

// FormatFor maps a file name to a format.
func FormatFor(path string) string {
	switch strings.ToLower(filepath.Ext(path)) {
	case ".md", ".markdown":
		return "md"
	case ".html", ".htm":
		return "html"
	case ".json":
		return "json"
	}
	return "text"
}

// Render writes d in the given format ("text", "md", "html", "json").
func (d *Doc) Render(format string, w *bytes.Buffer) error {
	switch format {
	case "md", "markdown":
		return d.Markdown(w)
	case "html":
		return d.HTML(w)
	case "json":
		old := ui.Out
		ui.Out = w
		defer func() { ui.Out = old }()
		return ui.JSON(d)
	case "text", "txt", "":
		old := ui.Out
		ui.Out = w
		defer func() { ui.Out = old }()
		ui.Init(true)
		d.Print()
		ui.Init(app.Opts.NoColor || app.Opts.JSON)
		return nil
	}
	return fmt.Errorf("unknown format %q (use text, md, html or json)", format)
}

// Emit prints d the way the user asked: --json, --format, or the terminal view, and also
// writes -o FILE when given. It only returns rendering or write errors; commands that are
// checks turn d.ExitCode() into their exit status themselves.
func Emit(d *Doc, o Output) error {
	switch {
	case app.Opts.JSON:
		if err := ui.JSON(d); err != nil {
			return err
		}
	case o.Format != "":
		var b bytes.Buffer
		if err := d.Render(o.Format, &b); err != nil {
			return err
		}
		fmt.Fprint(ui.Out, b.String())
	default:
		d.Print()
	}
	if o.Path != "" {
		var b bytes.Buffer
		if err := d.Render(FormatFor(o.Path), &b); err != nil {
			return err
		}
		if err := os.WriteFile(o.Path, b.Bytes(), 0o644); err != nil {
			return err
		}
		if !app.Opts.JSON && o.Format == "" {
			ui.Println(ui.Dim("wrote " + o.Path))
		}
	}
	return nil
}
