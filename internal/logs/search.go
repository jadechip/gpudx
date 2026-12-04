package logs

import (
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/ui"
)

// SearchOpts controls Search.
type SearchOpts struct {
	Re       *regexp.Regexp
	Before   int
	After    int
	Ranks    map[int]bool // nil = every line
	MaxCount int          // stop after this many matches per file (0 = no limit)
}

// FileHits are the matching line indexes (into Log.Lines) of one log.
type FileHits struct {
	Log     *Log
	Matches []int
}

// LineRank reports whether a line belongs to one of ranks. NCCL lines whose process could
// not be mapped to a rank fall back to their "[N]" device index (= local rank in most
// launches).
func LineRank(l *Log, ln *Line, ranks map[int]bool) bool {
	if ranks == nil {
		return true
	}
	if ln.Rank >= 0 {
		return ranks[ln.Rank]
	}
	if ln.NCCL && ln.Dev >= 0 {
		if _, mapped := l.PIDRank[ln.PID]; !mapped {
			return ranks[ln.Dev]
		}
	}
	return false
}

// Search finds matching lines in every log.
func Search(logs []*Log, o SearchOpts) []FileHits {
	var out []FileHits
	for _, l := range logs {
		fh := FileHits{Log: l}
		for i := range l.Lines {
			ln := &l.Lines[i]
			if !LineRank(l, ln, o.Ranks) {
				continue
			}
			if o.Re.MatchString(ln.Raw) {
				fh.Matches = append(fh.Matches, i)
				if o.MaxCount > 0 && len(fh.Matches) >= o.MaxCount {
					break
				}
			}
		}
		out = append(out, fh)
	}
	return out
}

// SearchJSON is one match for --json.
type SearchJSON struct {
	File string    `json:"file"`
	Line int       `json:"line"`
	Rank *int      `json:"rank"`
	Time time.Time `json:"time,omitzero"`
	Text string    `json:"text"`
}

// MatchesJSON flattens hits for --json.
func MatchesJSON(hits []FileHits) []SearchJSON {
	out := []SearchJSON{}
	for _, fh := range hits {
		for _, i := range fh.Matches {
			ln := fh.Log.Lines[i]
			j := SearchJSON{File: ln.File, Line: ln.No, Text: ln.Raw}
			if ln.Rank >= 0 {
				r := ln.Rank
				j.Rank = &r
			}
			if ln.Exact {
				j.Time = ln.Time
			}
			out = append(out, j)
		}
	}
	return out
}

// RenderMatches prints matches grep-style: file:line, time, rank badge, highlighted text.
func RenderMatches(hits []FileHits, o SearchOpts) int {
	total := 0
	for _, fh := range hits {
		if len(fh.Matches) == 0 {
			continue
		}
		l := fh.Log
		// Expand to context windows and merge overlapping ones.
		type win struct{ a, b int }
		var wins []win
		for _, m := range fh.Matches {
			a, b := max(0, m-o.Before), min(len(l.Lines)-1, m+o.After)
			if n := len(wins); n > 0 && a <= wins[n-1].b+1 {
				wins[n-1].b = max(wins[n-1].b, b)
			} else {
				wins = append(wins, win{a, b})
			}
		}
		isMatch := map[int]bool{}
		for _, m := range fh.Matches {
			isMatch[m] = true
		}
		name := l.Name
		if name == "-" {
			name = "stdin"
		}
		maxNo := l.Lines[wins[len(wins)-1].b].No
		locW := len(name) + 1 + len(strconv.Itoa(maxNo))
		rankW := 2
		for _, w := range wins {
			for i := w.a; i <= w.b; i++ {
				if r := l.Lines[i].Rank; r >= 0 {
					rankW = max(rankW, len(strconv.Itoa(r))+1)
				}
			}
		}
		for wi, w := range wins {
			if wi > 0 && (o.Before > 0 || o.After > 0) {
				ui.Println(ui.Dim("--"))
			}
			for i := w.a; i <= w.b; i++ {
				ln := &l.Lines[i]
				loc := fmt.Sprintf("%s:%d", name, ln.No)
				loc += strings.Repeat(" ", max(0, locW-len(loc)))
				ts := strings.Repeat(" ", 12)
				if ln.Exact {
					c := clockText(ln.Time)
					ts = c + strings.Repeat(" ", max(0, 12-len(c)))
				}
				text := ln.Msg
				if text == "" {
					text = ln.Raw
				}
				if isMatch[i] {
					total++
					text = highlight(text, o.Re.FindAllStringIndex(text, -1))
					ui.Println(ui.Dim(loc) + "  " + ui.Dim(ts) + "  " + rankBadge(ln.Rank, rankW) + "  " + text)
				} else {
					ui.Println(ui.Dim(loc) + ui.Dim("- ") + ui.Dim(ts) + "  " + rankBadge(ln.Rank, rankW) + "  " + ui.Dim(text))
				}
			}
		}
	}
	return total
}

// CountRow is one row of `logs search --count`.
type CountRow struct {
	File    string    `json:"file"`
	Ranks   []int     `json:"ranks"`   // empty = lines without a rank
	Matches int       `json:"matches"` // per rank
	First   time.Time `json:"first,omitzero"`
	Last    time.Time `json:"last,omitzero"`
}

// Counts tallies matches per file and rank; ranks with equal counts are grouped when a
// file has many ranks.
func Counts(hits []FileHits) []CountRow {
	var out []CountRow
	for _, fh := range hits {
		type agg struct {
			n           int
			first, last time.Time
		}
		per := map[int]*agg{}
		for _, i := range fh.Matches {
			ln := fh.Log.Lines[i]
			a := per[ln.Rank]
			if a == nil {
				a = &agg{}
				per[ln.Rank] = a
			}
			a.n++
			if ln.Exact {
				if a.first.IsZero() || ln.Time.Before(a.first) {
					a.first = ln.Time
				}
				if ln.Time.After(a.last) {
					a.last = ln.Time
				}
			}
		}
		ranks := make([]int, 0, len(per))
		for r := range per {
			ranks = append(ranks, r)
		}
		sort.Ints(ranks)
		if len(ranks) > 16 {
			byN := map[int]*CountRow{}
			var order []int
			for _, r := range ranks {
				a := per[r]
				if r < 0 {
					out = append(out, CountRow{File: fh.Log.Name, Matches: a.n, First: a.first, Last: a.last})
					continue
				}
				row := byN[a.n]
				if row == nil {
					row = &CountRow{File: fh.Log.Name, Matches: a.n, First: a.first, Last: a.last}
					byN[a.n] = row
					order = append(order, a.n)
				}
				row.Ranks = append(row.Ranks, r)
				if !a.first.IsZero() && (row.First.IsZero() || a.first.Before(row.First)) {
					row.First = a.first
				}
				if a.last.After(row.Last) {
					row.Last = a.last
				}
			}
			sort.Ints(order)
			for _, n := range order {
				out = append(out, *byN[n])
			}
			continue
		}
		for _, r := range ranks {
			a := per[r]
			row := CountRow{File: fh.Log.Name, Matches: a.n, First: a.first, Last: a.last}
			if r >= 0 {
				row.Ranks = []int{r}
			}
			out = append(out, row)
		}
	}
	return out
}

// RenderCounts prints the --count table.
func RenderCounts(rows []CountRow, re *regexp.Regexp) {
	t := ui.NewTable("FILE", "RANK", "MATCHES", "FIRST", "LAST").AlignRight(2)
	total := 0
	for _, r := range rows {
		rank := ui.Dim("-")
		n := strconv.Itoa(r.Matches)
		switch {
		case len(r.Ranks) == 1:
			rank = rankBadge(r.Ranks[0], 0)
		case len(r.Ranks) > 1:
			rank = ui.Ranks(r.Ranks)
			n += ui.Dim(" each")
		}
		total += r.Matches * max(1, len(r.Ranks))
		t.Row(r.File, rank, n, ui.Dim(clockText(r.First)), ui.Dim(clockText(r.Last)))
	}
	t.Caption(fmt.Sprintf("%d matching lines · pattern %s · \"-\" = lines without a rank (torchrun agent, unprefixed output)", total, re.String()))
	if len(re.String()) > 80 {
		t.Caption(fmt.Sprintf("%d matching lines · \"-\" = lines without a rank (torchrun agent, unprefixed output)", total))
	}
	t.Print()
}
