package dcgm

import (
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/jadechip/gpudx/internal/ui"
)

// DCGM's health messages repeat themselves: one sentence per NVLink link, each followed by
// the same advice ("GPU 0's NvLink link 0 is currently down Check DCGM and system logs for
// errors. Reset GPU. Restart DCGM. Rerun diagnostics., GPU 0's NvLink link 1 ..."). The
// helpers here turn that into one short line ("NVLink links 0-11 down") plus the advice once.

var (
	linkDownRe = regexp.MustCompile(`(?i)GPU (\d+)'s NvLink link (\d+) is currently down`)
	adviceRe   = regexp.MustCompile(`(?i)\s*Check DCGM and system logs for errors\.\s*Reset GPU\.\s*Restart DCGM\.\s*Rerun diagnostics\.?`)
)

// LinksDown returns the NVLink link IDs a DCGM message reports as "currently down"
// (sorted, de-duplicated) and whether the message says nothing else.
func LinksDown(msg string) (links []int, only bool) {
	seen := map[int]bool{}
	for _, m := range linkDownRe.FindAllStringSubmatch(msg, -1) {
		n, _ := strconv.Atoi(m[2])
		if !seen[n] {
			seen[n] = true
			links = append(links, n)
		}
	}
	sort.Ints(links)
	rest := adviceRe.ReplaceAllString(linkDownRe.ReplaceAllString(msg, ""), "")
	rest = strings.Trim(rest, " ,.;")
	return links, len(links) > 0 && rest == ""
}

// CompressMessage shortens a DCGM health message: per-link "is currently down" sentences
// become one "NVLink links 0-11 down", and repeated sentences appear once.
func CompressMessage(msg string) string {
	msg = strings.TrimSpace(msg)
	if msg == "" {
		return ""
	}
	var parts []string
	links, _ := LinksDown(msg)
	if len(links) > 0 {
		parts = append(parts, "NVLink "+plural(len(links), "link", "links")+" "+ui.Ranks(links)+" down")
	}
	advice := adviceRe.MatchString(msg)
	rest := adviceRe.ReplaceAllString(linkDownRe.ReplaceAllString(msg, ""), ".")
	seen := map[string]bool{}
	for _, s := range splitSentences(rest) {
		k := strings.ToLower(s)
		if !seen[k] {
			seen[k] = true
			parts = append(parts, s)
		}
	}
	out := strings.Join(parts, "; ")
	if advice {
		out += " (DCGM advises: check logs, reset GPU, restart DCGM, rerun diagnostics)"
	}
	return strings.TrimSpace(out)
}

// splitSentences splits DCGM's concatenated messages on ". " / ".," / ", " boundaries and
// drops empty fragments.
func splitSentences(s string) []string {
	s = strings.NewReplacer(".,", ".\n", ". ", ".\n").Replace(s)
	var out []string
	for _, p := range strings.Split(s, "\n") {
		p = strings.Trim(strings.TrimSpace(p), ",;")
		if p == "" || p == "." {
			continue
		}
		out = append(out, strings.TrimSuffix(p, "."))
	}
	return out
}

func plural(n int, one, many string) string {
	if n == 1 {
		return one
	}
	return many
}
