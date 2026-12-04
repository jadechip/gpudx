package health

import (
	"fmt"
	"sort"
	"strings"

	"github.com/jadechip/gpudx/internal/dcgm"
	"github.com/jadechip/gpudx/internal/ui"
)

// dcgmCellFor is the DCGM column for one GPU. DCGM's messages are compressed ("NVLink
// links 0-11 down" instead of twelve copies of the same sentence), and NVLink "link is
// currently down" incidents on a PCIe card with no active NVLink at all are not faults:
// without an NVLink bridge DCGM still lists the card's unused links, as down. Those are
// returned as ignored (a note for the report) instead of raising the verdict.
func dcgmCellFor(in *Inputs, idx int, name string, l GPULinks, hasL bool) (Cell, string) {
	if in.DCGM == nil {
		return na(dcgmWhy(orErr(in.DCGMErr, "no DCGM report"))), ""
	}
	if len(in.Watches) > 0 && dcgm.WatchesOn(in.Watches) == 0 {
		return na("health watches are off"), ""
	}
	h, ok := in.DCGM.GPU(idx)
	if !ok {
		return Cell{Level: dcgm.StatusLevel(in.DCGM.Overall), Text: strings.ToLower(in.DCGM.Overall)}, ""
	}
	if len(h.Incidents) == 0 {
		c := Cell{Level: dcgm.StatusLevel(h.Status), Text: strings.ToLower(h.Status)}
		switch c.Level {
		case ui.Warn:
			c.Verdict, c.Reason = Monitor, "DCGM health warning"
		case ui.Bad:
			c.Verdict, c.Reason = ResetGPU, "DCGM health failure"
		}
		if c.Text == "" {
			c.Text = "?"
		}
		return c, ""
	}
	var systems, msgs []string
	ignored := ""
	lvl := ui.Unknown
	for _, inc := range h.Incidents {
		if why := unusedNVLink(in, inc, name, l, hasL); why != "" {
			ignored = why
			continue
		}
		il := dcgm.StatusLevel(inc.Status)
		if il == ui.Unknown {
			il = dcgm.StatusLevel(h.Status)
		}
		lvl = ui.Worst(lvl, il)
		systems = append(systems, inc.System)
		if m := dcgm.CompressMessage(inc.Message); m != "" {
			msgs = append(msgs, inc.System+": "+m)
		} else {
			msgs = append(msgs, inc.System+" "+strings.ToLower(inc.Status))
		}
	}
	if len(systems) == 0 { // every incident was the unused-NVLink artefact
		return Cell{Level: ui.Info, Text: "ok (no NVLink)", Reason: ignored}, ignored
	}
	c := Cell{Level: lvl, Text: strings.ToLower(firstWordOf(statusWord(lvl, h.Status))) + " (" + strings.Join(systems, ", ") + ")"}
	switch lvl {
	case ui.Warn:
		c.Verdict, c.Reason = Monitor, "DCGM health warning: "+strings.Join(msgs, "; ")
	case ui.Bad:
		c.Verdict, c.Reason = ResetGPU, "DCGM health failure: "+strings.Join(msgs, "; ")
	}
	return c, ignored
}

// unusedNVLink says why an incident is the "no NVLink bridge" artefact, or "" if it is a
// real one: an NVLink incident that only reports links as currently down, on a PCIe card
// (A100-PCIE, H100 PCIe/NVL) that has no active NVLink at all. SXM/HGX parts are never
// excused: all links down there is a real fault (fabric manager, NVSwitch, a bad board).
func unusedNVLink(in *Inputs, inc dcgm.Incident, name string, l GPULinks, hasL bool) string {
	if !strings.Contains(strings.ToLower(inc.System), "nvlink") || in.LinksErr != nil {
		return ""
	}
	links, only := dcgm.LinksDown(inc.Message)
	if !only || (hasL && l.ActiveCount() > 0) || !pcieCard(name) {
		return ""
	}
	return fmt.Sprintf("no active NVLink (no NVLink bridge?): DCGM lists the %d unused NVLink links as down; not a fault", len(links))
}

// pcieCard reports whether a product name is a PCIe add-in card (which may or may not have
// an NVLink bridge), as opposed to an SXM module on an NVLink board.
func pcieCard(name string) bool {
	u := strings.ToUpper(name)
	if strings.Contains(u, "SXM") {
		return false
	}
	return strings.Contains(u, "PCIE") || strings.HasSuffix(u, " NVL")
}

func statusWord(lvl ui.Level, status string) string {
	switch lvl {
	case ui.Bad:
		return "failure"
	case ui.Warn:
		return "warning"
	}
	if status == "" {
		return "?"
	}
	return status
}

func firstWordOf(s string) string {
	if f := strings.Fields(s); len(f) > 0 {
		return f[0]
	}
	return s
}

func sortedNoteKeys(m map[string][]int) []string {
	ks := make([]string, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	sort.Strings(ks)
	return ks
}
