package comm

import (
	"context"
	"fmt"
	"sort"
	"strings"

	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/smi"
)

// ProbeP2P reads what the driver says about GPU peer-to-peer access between every pair
// (nvidia-smi topo -p2p r and w): OK, or why not (NS, CNS, GNS, TNS).
func ProbeP2P(ctx context.Context) *report.Section { return p2pSection(newFacts(ctx)) }

// P2PData is the P2P probe's structured result.
type P2PData struct {
	Read  *smi.P2PMatrix `json:"read"`
	Write *smi.P2PMatrix `json:"write,omitempty"`
	AllOK bool           `json:"all_ok"` // read and write OK between every pair
	Pairs int            `json:"pairs"`
	NotOK []string       `json:"not_ok,omitempty"` // "GPU0↔GPU2 read CNS"
}

func p2pData(f *facts) (*P2PData, error) {
	r, w, err := f.p2p()
	if err != nil {
		return nil, err
	}
	d := &P2PData{Read: r, Write: w}
	n := len(r.Devices)
	d.Pairs = n * (n - 1) / 2
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			a, b := smi.GPUIndex(r.Devices[i]), smi.GPUIndex(r.Devices[j])
			for _, m := range []*smi.P2PMatrix{r, w} {
				if m == nil {
					continue
				}
				if c := m.Get(a, b); c != "OK" {
					kind := map[string]string{"r": "read", "w": "write"}[m.Kind]
					d.NotOK = append(d.NotOK, fmt.Sprintf("GPU%d↔GPU%d %s %s", a, b, kind, orDash(c)))
				}
			}
		}
	}
	d.AllOK = len(d.NotOK) == 0 && n > 1
	return d, nil
}

func p2pSection(f *facts) *report.Section {
	s := &report.Section{ID: "p2p", Title: "P2P"}
	s.Source("nvidia-smi topo -p2p r", "nvidia-smi topo -p2p w")
	d, err := p2pData(f)
	if err != nil {
		s.Skipped = "nvidia-smi topo -p2p: " + firstLine(err.Error())
		return s
	}
	s.Data = d
	n := len(d.Read.Devices)
	if n < 2 {
		s.Skipped = "a single GPU: no pairs"
		return s
	}
	note := "this is CUDA's view; NCCL decides separately whether to use P2P on a path (NCCL_P2P_LEVEL)"
	what := "read and write"
	if d.Write == nil {
		what = "read"
	}
	switch {
	case d.AllOK:
		s.Summary = fmt.Sprintf("%s OK for all %d pairs", what, d.Pairs)
		s.Add(report.Finding{Severity: report.OK, Area: "link",
			Title:    fmt.Sprintf("CUDA P2P %s supported between all %d GPU pairs", what, d.Pairs),
			Detail:   note,
			Evidence: []report.Evidence{{Source: "nvidia-smi topo -p2p r / w", Measured: "OK for every pair"}}})
	case len(d.NotOK) >= 2*d.Pairs || (d.Write == nil && len(d.NotOK) >= d.Pairs):
		code := strings.Fields(d.NotOK[0])
		c := code[len(code)-1]
		s.Summary = "no P2P between any pair"
		s.Add(report.Finding{Severity: report.Info, Area: "link",
			Title:    fmt.Sprintf("No CUDA P2P between any GPU pair (%s: %s)", c, smi.P2PMeaning(c)),
			Detail:   "NCCL cannot send GPU to GPU directly here and stages data through host memory (SHM); only a different topology, BIOS/ACS settings or an NVLink bridge change that",
			Evidence: []report.Evidence{{Source: "nvidia-smi topo -p2p r", Measured: strings.Join(firstN(d.NotOK, 4), ", ")}}})
	default:
		s.Summary = fmt.Sprintf("%d pair direction(s) without P2P", len(d.NotOK))
		var why []string
		seen := map[string]bool{}
		for _, x := range d.NotOK {
			f := strings.Fields(x)
			c := f[len(f)-1]
			if !seen[c] {
				seen[c] = true
				why = append(why, c+" = "+smi.P2PMeaning(c))
			}
		}
		sort.Strings(why)
		s.Add(report.Finding{Severity: report.Info, Area: "link",
			Title:    fmt.Sprintf("CUDA P2P is not available between some GPU pairs: %s", strings.Join(firstN(d.NotOK, 4), ", ")),
			Detail:   strings.Join(why, "; ") + "\nNCCL routes those pairs through host memory; a ring is as fast as its slowest hop",
			Evidence: []report.Evidence{{Source: "nvidia-smi topo -p2p r / w", Measured: fmt.Sprintf("%d of %d pair directions not OK", len(d.NotOK), 2*d.Pairs)}}})
	}

	// Matrix: one cell per pair, "OK" or "r:OK w:NS".
	hdr := append([]string{""}, d.Read.Devices...)
	t := report.NewTable(hdr...)
	t.Title = "CUDA P2P (read / write)"
	for i, a := range d.Read.Devices {
		row := []report.Cell{{Text: a}}
		for j, b := range d.Read.Devices {
			if i == j {
				row = append(row, report.Cell{Text: "X"})
				continue
			}
			ia, ib := smi.GPUIndex(a), smi.GPUIndex(b)
			r := d.Read.Get(ia, ib)
			txt := r
			w := r
			if d.Write != nil {
				w = d.Write.Get(ia, ib)
				if w != r {
					txt = "r:" + r + " w:" + w
				}
			}
			sev := report.OK
			if r != "OK" || w != "OK" {
				sev = report.Warn
			}
			row = append(row, report.C(sev, txt))
		}
		t.RowCells(row...)
	}
	s.AddTable(t)
	s.Notes = append(s.Notes, "OK = supported · NS = not supported · CNS = chipset · GNS = GPU · TNS = topology not supported · U = unknown")
	return s
}

func firstN(ss []string, n int) []string {
	if len(ss) <= n {
		return ss
	}
	return append(append([]string(nil), ss[:n]...), fmt.Sprintf("+%d more", len(ss)-n))
}
