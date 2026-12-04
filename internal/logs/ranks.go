package logs

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/jadechip/gpudx/internal/ui"
)

// RankPlacement is where one rank ran, merged over the sources that mention it (NCCL
// init lines give host/pid/device/bus id; application lines may add pod and GPU UUID).
type RankPlacement struct {
	Rank      int    `json:"rank"`
	Attempts  []int  `json:"attempts"`
	Host      string `json:"host,omitempty"`
	Pod       string `json:"pod,omitempty"`
	GPU       string `json:"gpu,omitempty"`
	CudaDev   int    `json:"cuda_dev"`
	BusID     string `json:"bus_id,omitempty"`
	LocalRank int    `json:"local_rank"`
	PIDs      []int  `json:"pids,omitempty"`
}

// RanksReport is what `logs ranks` prints.
type RanksReport struct {
	World    int             `json:"world,omitempty"`
	Ranks    []RankPlacement `json:"placements"`
	Findings []Finding       `json:"findings"`
}

// Placements merges identities per (attempt, rank), then folds attempts with identical
// placement into one row.
func Placements(ids []Identity) *RanksReport {
	type key struct{ att, rank int }
	merged := map[key]*Identity{}
	var keys []key
	world := 0
	for _, id := range ids {
		world = max(world, id.World)
		k := key{id.Attempt, id.Rank}
		m := merged[k]
		if m == nil {
			c := id
			merged[k] = &c
			keys = append(keys, k)
			continue
		}
		if m.Host == "" {
			m.Host = id.Host
		}
		if m.Pod == "" {
			m.Pod = id.Pod
		}
		if m.GPU == "" {
			m.GPU = id.GPU
		}
		if m.CudaDev < 0 {
			m.CudaDev = id.CudaDev
		}
		if m.BusID == "" {
			m.BusID = id.BusID
		}
		if m.PID == 0 {
			m.PID = id.PID
		}
		if m.LocalRank < 0 {
			m.LocalRank = id.LocalRank
		}
	}
	rep := &RanksReport{World: world}
	// Fold attempts with the same placement; unknown fields match anything.
	var rows []*RankPlacement
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].rank != keys[j].rank {
			return keys[i].rank < keys[j].rank
		}
		return keys[i].att < keys[j].att
	})
	byAtt := map[int]map[string][]int{} // attempt → gpu uuid or host+bus → ranks
	for _, k := range keys {
		m := merged[k]
		var r *RankPlacement
		for _, cand := range rows {
			if cand.Rank == m.Rank && compatible(cand, m) {
				r = cand
				break
			}
		}
		if r == nil {
			r = &RankPlacement{Rank: m.Rank, CudaDev: -1, LocalRank: -1}
			rows = append(rows, r)
		}
		fill(r, m)
		r.Attempts = append(r.Attempts, k.att)
		if m.PID > 0 {
			r.PIDs = append(r.PIDs, m.PID)
		}
		dev := ""
		switch {
		case m.GPU != "":
			dev = "gpu " + m.GPU
		case m.Host != "" && m.BusID != "":
			dev = m.Host + " bus " + m.BusID
		}
		if dev != "" {
			if byAtt[k.att] == nil {
				byAtt[k.att] = map[string][]int{}
			}
			if !containsInt(byAtt[k.att][dev], m.Rank) {
				byAtt[k.att][dev] = append(byAtt[k.att][dev], m.Rank)
			}
		}
	}
	for _, r := range rows {
		rep.Ranks = append(rep.Ranks, *r)
	}
	// Findings.
	if len(rep.Ranks) == 0 {
		rep.Findings = append(rep.Findings, finding(ui.Info, "No rank placement found in these logs",
			"", "run with NCCL_DEBUG=INFO so NCCL logs its init lines (rank, nranks, cudaDev, busId), or log RANK/LOCAL_RANK/hostname/GPU UUID at startup"))
		return rep
	}
	atts := make([]int, 0, len(byAtt))
	for a := range byAtt {
		atts = append(atts, a)
	}
	sort.Ints(atts)
	for _, a := range atts {
		devs := make([]string, 0, len(byAtt[a]))
		for d := range byAtt[a] {
			devs = append(devs, d)
		}
		sort.Strings(devs)
		for _, d := range devs {
			if rs := byAtt[a][d]; len(rs) > 1 {
				rep.Findings = append(rep.Findings, finding(ui.Bad, fmt.Sprintf("Ranks %s share one GPU (%s) in attempt %d", ui.Ranks(rs), d, a),
					"two processes on one GPU halve its memory and serialise its work", "check LOCAL_RANK → torch.cuda.set_device(...) and CUDA_VISIBLE_DEVICES"))
			}
		}
	}
	moved := map[int]bool{}
	seen := map[int]int{}
	for _, r := range rep.Ranks {
		seen[r.Rank]++
		if seen[r.Rank] > 1 {
			moved[r.Rank] = true
		}
	}
	if len(moved) > 0 {
		var rs []int
		for r := range moved {
			rs = append(rs, r)
		}
		rep.Findings = append(rep.Findings, finding(ui.Info, fmt.Sprintf("%s moved to a different node/GPU between attempts", rankText(rs)),
			"placement can change on restart; compare per-attempt rows below", ""))
	}
	if world > 0 {
		have := map[int]bool{}
		for _, r := range rep.Ranks {
			have[r.Rank] = true
		}
		var missing []int
		for r := 0; r < world; r++ {
			if !have[r] {
				missing = append(missing, r)
			}
		}
		if len(missing) > 0 {
			rep.Findings = append(rep.Findings, finding(ui.Warn, fmt.Sprintf("No placement logged for %s (world size %d)", rankText(missing), world),
				"their logs may be elsewhere, or they died before NCCL init", ""))
		}
	}
	if len(rep.Findings) == 0 {
		hosts := map[string]bool{}
		for _, r := range rep.Ranks {
			if r.Host != "" {
				hosts[r.Host] = true
			}
		}
		n := len(seen)
		rep.Findings = append(rep.Findings, finding(ui.Good, fmt.Sprintf("%s on %s, one GPU each, same placement on every attempt", pluralWord(n, "rank", "ranks"), pluralWord(len(hosts), "node", "nodes")), "", ""))
	}
	return rep
}

// busText turns NCCL's busId ("51000") into the bus:device.function form nvidia-smi
// shows ("51:00.0").
func busText(b string) string {
	if b == "" {
		return ""
	}
	if _, err := strconv.ParseUint(b, 16, 64); err != nil || len(b) > 9 {
		return b
	}
	p := strings.Repeat("0", 9-len(b)) + b // dddd bb dd f
	s := p[4:6] + ":" + p[6:8] + "." + p[8:9]
	if dom := p[:4]; dom != "0000" {
		s = dom + ":" + s
	}
	return s
}

// RenderRanks prints the placement table (grouped by node when there are many ranks).
func RenderRanks(rep *RanksReport) {
	renderFindingList(rep.Findings)
	if len(rep.Ranks) == 0 {
		return
	}
	if len(rep.Ranks) > 32 {
		type nodeAgg struct {
			ranks []int
			devs  map[int]bool
			att   map[int]bool
		}
		nodes := map[string]*nodeAgg{}
		var order []string
		for _, r := range rep.Ranks {
			n := nodes[r.Host]
			if n == nil {
				n = &nodeAgg{devs: map[int]bool{}, att: map[int]bool{}}
				nodes[r.Host] = n
				order = append(order, r.Host)
			}
			if !containsInt(n.ranks, r.Rank) {
				n.ranks = append(n.ranks, r.Rank)
			}
			if r.CudaDev >= 0 {
				n.devs[r.CudaDev] = true
			}
			for _, a := range r.Attempts {
				n.att[a] = true
			}
		}
		// Group nodes with the same shape; odd ones out first.
		type shape struct {
			n, gpus int
			atts    string
		}
		groups := map[shape][]string{}
		var shapes []shape
		for _, h := range order {
			n := nodes[h]
			var atts []int
			for a := range n.att {
				atts = append(atts, a)
			}
			k := shape{len(n.ranks), len(n.devs), ui.Ranks(atts)}
			if _, ok := groups[k]; !ok {
				shapes = append(shapes, k)
			}
			groups[k] = append(groups[k], h)
		}
		sort.SliceStable(shapes, func(i, j int) bool { return len(groups[shapes[i]]) < len(groups[shapes[j]]) })
		ui.Section("Nodes")
		t := ui.NewTable("NODES", "RANKS", "RANKS/NODE", "GPUS/NODE", "ATTEMPTS").AlignRight(2, 3)
		for _, k := range shapes {
			hs := groups[k]
			var rs []int
			for _, h := range hs {
				rs = append(rs, nodes[h].ranks...)
			}
			name := hs[0]
			if len(hs) > 1 {
				name = fmt.Sprintf("%d nodes (%s … %s)", len(hs), hs[0], hs[len(hs)-1])
			}
			if h := hs[0]; h == "" {
				name = ui.Dim("unknown")
			}
			t.Row(name, truncText(ui.Ranks(rs), 40), strconv.Itoa(k.n), strconv.Itoa(k.gpus), k.atts)
		}
		t.Caption(fmt.Sprintf("%d ranks on %d nodes; nodes with the same shape share a row", len(rep.Ranks), len(order)))
		t.Print()
		return
	}
	ui.Section("Rank placement")
	hasPod, hasGPU := false, false
	for _, r := range rep.Ranks {
		hasPod = hasPod || (r.Pod != "" && r.Pod != r.Host)
		hasGPU = hasGPU || r.GPU != ""
	}
	headers := []string{"RANK", "ATTEMPTS", "NODE"}
	if hasPod {
		headers = append(headers, "POD")
	}
	if hasGPU {
		headers = append(headers, "GPU")
	}
	headers = append(headers, "DEV", "BUS ID", "LOCAL", "PIDS")
	t := ui.NewTable(headers...).AlignRight(0)
	for _, r := range rep.Ranks {
		row := []string{rankBadge(r.Rank, 0), ui.Ranks(r.Attempts), dash(r.Host)}
		if hasPod {
			row = append(row, dash(r.Pod))
		}
		if hasGPU {
			row = append(row, dash(ui.Short(r.GPU)))
		}
		dev, local := ui.Dim("-"), ui.Dim("-")
		if r.CudaDev >= 0 {
			dev = strconv.Itoa(r.CudaDev)
		}
		if r.LocalRank >= 0 {
			local = strconv.Itoa(r.LocalRank)
		}
		var pids []string
		for _, p := range r.PIDs {
			pids = append(pids, strconv.Itoa(p))
		}
		row = append(row, dev, dash(busText(r.BusID)), local, ui.Dim(strings.Join(pids, " ")))
		t.Row(row...)
	}
	t.Caption("DEV = CUDA device index inside the process · BUS ID as nvidia-smi shows it · PIDS = one per attempt (container PIDs)")
	t.Print()
}

func dash(s string) string {
	if s == "" {
		return ui.Dim("-")
	}
	return s
}

func compatible(r *RankPlacement, m *Identity) bool {
	same := func(a, b string) bool { return a == "" || b == "" || a == b }
	sameN := func(a, b int) bool { return a < 0 || b < 0 || a == b }
	return same(r.Host, m.Host) && same(r.Pod, m.Pod) && same(r.GPU, m.GPU) && same(r.BusID, m.BusID) &&
		sameN(r.CudaDev, m.CudaDev) && sameN(r.LocalRank, m.LocalRank)
}

func fill(r *RankPlacement, m *Identity) {
	if r.Host == "" {
		r.Host = m.Host
	}
	if r.Pod == "" {
		r.Pod = m.Pod
	}
	if r.GPU == "" {
		r.GPU = m.GPU
	}
	if r.BusID == "" {
		r.BusID = m.BusID
	}
	if r.CudaDev < 0 {
		r.CudaDev = m.CudaDev
	}
	if r.LocalRank < 0 {
		r.LocalRank = m.LocalRank
	}
}

func truncText(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n-1] + "…"
}
