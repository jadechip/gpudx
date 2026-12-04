package logs

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/jadechip/gpudx/internal/ui"
)

// TransportFamily reduces an NCCL "via" string to its family: "P2P/CUMEM/read" → "P2P",
// "NET/IB/0/GDRDMA" → "NET/IB+GDRDMA", "NET/Socket/0" → "NET/Socket", "SHM/direct/direct" → "SHM".
func TransportFamily(via string) string {
	parts := strings.Split(via, "/")
	switch parts[0] {
	case "P2P", "SHM", "COLLNET", "NVLS", "CUMEM":
		return parts[0]
	case "NET":
		if len(parts) < 2 {
			return "NET"
		}
		f := "NET/" + parts[1]
		if strings.Contains(via, "GDRDMA") {
			f += "+GDRDMA"
		}
		return f
	}
	return parts[0]
}

// TransportMeaning explains a transport family in plain words.
func TransportMeaning(fam string) string {
	switch {
	case fam == "P2P":
		return "GPU to GPU directly over NVLink or PCIe peer-to-peer (fastest inside a node)"
	case fam == "SHM":
		return "through host shared memory: each byte crosses PCIe twice and RAM once (P2P off or unavailable)"
	case fam == "NET/Socket":
		return "TCP sockets through the kernel network stack (slowest; no RDMA)"
	case fam == "NET/IB+GDRDMA":
		return "RDMA over InfiniBand/RoCE with GPUDirect: the NIC reads GPU memory directly (healthy multi-node)"
	case strings.HasPrefix(fam, "NET/IB"):
		return "RDMA over InfiniBand/RoCE, staged through host memory (no GPUDirect RDMA)"
	case fam == "COLLNET":
		return "in-network reduction (SHARP) offload"
	case fam == "NVLS":
		return "NVLink SHARP (NVSwitch multicast/reduction)"
	}
	return "NCCL transport " + fam
}

func transportLevel(fam string) ui.Level {
	switch {
	case fam == "P2P", fam == "NVLS", fam == "NET/IB+GDRDMA", fam == "COLLNET":
		return ui.Good
	case fam == "NET/Socket":
		return ui.Warn
	case fam == "SHM", strings.HasPrefix(fam, "NET/IB"):
		return ui.Info
	}
	return ui.Info
}

// PairTransport summarises the channels between two ranks.
type PairTransport struct {
	Attempt   int      `json:"attempt"`
	Src       int      `json:"src"`
	Dst       int      `json:"dst"`
	Transport string   `json:"transport"` // most common via string
	Family    string   `json:"family"`
	Channels  int      `json:"channels"`
	SameHost  bool     `json:"same_host"`
	Hosts     []string `json:"hosts,omitempty"`
}

// TransportReport is what `logs transport` prints.
type TransportReport struct {
	Pairs    []PairTransport   `json:"pairs"`
	Families map[string]int    `json:"families"` // family → channel count
	Env      map[string]string `json:"env,omitempty"`
	Findings []Finding         `json:"findings"`
}

// Transports summarises NCCL "via" lines per rank pair (latest attempt per pair wins in
// the headline; every attempt is listed).
func Transports(ds []*Detected) *TransportReport {
	rep := &TransportReport{Families: map[string]int{}, Env: map[string]string{}}
	type key struct {
		file    string
		attempt int
		src     int
		dst     int
	}
	type agg struct {
		chans map[int]bool
		vias  map[string]int
		hosts map[string]bool
	}
	pairs := map[key]*agg{}
	var order []key
	rankHost := map[[3]any]string{} // (file, attempt, rank) → host
	for _, d := range ds {
		for _, id := range d.Identities {
			if id.Host != "" {
				rankHost[[3]any{d.Log.Name, id.Attempt, id.Rank}] = id.Host
			}
		}
		for _, env := range d.Env {
			for k, v := range env {
				rep.Env[k] = v
			}
		}
		for _, v := range d.Vias {
			k := key{d.Log.Name, v.Attempt, v.Src, v.Dst}
			a := pairs[k]
			if a == nil {
				a = &agg{chans: map[int]bool{}, vias: map[string]int{}, hosts: map[string]bool{}}
				pairs[k] = a
				order = append(order, k)
			}
			a.chans[v.Channel] = true
			a.vias[v.Transport]++
			if v.Host != "" {
				a.hosts[v.Host] = true
			}
		}
	}
	for _, k := range order {
		a := pairs[k]
		best, bestN := "", 0
		for v, n := range a.vias {
			if n > bestN || (n == bestN && v < best) {
				best, bestN = v, n
			}
		}
		p := PairTransport{Attempt: k.attempt, Src: k.src, Dst: k.dst, Transport: best, Family: TransportFamily(best), Channels: len(a.chans)}
		hs, hd := rankHost[[3]any{k.file, k.attempt, k.src}], rankHost[[3]any{k.file, k.attempt, k.dst}]
		if hs != "" && hd != "" {
			p.SameHost = hs == hd
			p.Hosts = []string{hs, hd}
		} else if len(a.hosts) == 1 && hs == "" && hd == "" {
			// Both ends logged from the same host prefix.
			for h := range a.hosts {
				p.Hosts = []string{h}
			}
		}
		rep.Pairs = append(rep.Pairs, p)
		rep.Families[p.Family] += p.Channels
	}
	sort.SliceStable(rep.Pairs, func(i, j int) bool {
		a, b := rep.Pairs[i], rep.Pairs[j]
		if a.Attempt != b.Attempt {
			return a.Attempt < b.Attempt
		}
		if a.Src != b.Src {
			return a.Src < b.Src
		}
		return a.Dst < b.Dst
	})
	rep.Findings = transportFindings(rep)
	return rep
}

func transportFindings(rep *TransportReport) []Finding {
	var out []Finding
	if len(rep.Pairs) == 0 {
		return []Finding{{Level: ui.Info, Severity: "info", Text: "No NCCL transport lines found",
			Hint: "run with NCCL_DEBUG=INFO (and NCCL_DEBUG_SUBSYS=INIT,NET) so NCCL logs the \"Channel .. via ..\" lines"}}
	}
	fams := make([]string, 0, len(rep.Families))
	for f := range rep.Families {
		fams = append(fams, f)
	}
	sort.Slice(fams, func(i, j int) bool { return rep.Families[fams[i]] > rep.Families[fams[j]] })
	var sameHostSocket []PairTransport
	for _, p := range rep.Pairs {
		if p.Family == "NET/Socket" && p.SameHost {
			sameHostSocket = append(sameHostSocket, p)
		}
	}
	for _, f := range fams {
		lvl := transportLevel(f)
		if f == "NET/Socket" && len(sameHostSocket) > 0 {
			lvl = ui.Bad
		}
		out = append(out, Finding{Level: lvl, Severity: lvl.String(), Text: fmt.Sprintf("%s between %s: %s", f, pairsText(rep.Pairs, f), TransportMeaning(f))})
	}
	if len(sameHostSocket) > 0 {
		p := sameHostSocket[0]
		host := ""
		if len(p.Hosts) > 0 {
			host = " (" + p.Hosts[0] + ")"
		}
		why := "NCCL is pushing GPU traffic through TCP although both GPUs are on the same host" + host + "; expect a large slowdown"
		hint := "check NCCL_P2P_DISABLE / NCCL_SHM_DISABLE / NCCL_HOSTID, container IPC (--ipc=host, /dev/shm size) and `gpudx topo`"
		var env []string
		for k, v := range rep.Env {
			env = append(env, k+"="+v)
		}
		sort.Strings(env)
		if len(env) > 0 {
			why += "; environment: " + strings.Join(env, " ")
		}
		out = append([]Finding{{Level: ui.Bad, Severity: "bad", Text: fmt.Sprintf("TCP sockets between GPUs on the same host: ranks %d↔%d use %s", min(p.Src, p.Dst), max(p.Src, p.Dst), p.Transport), Detail: why, Hint: hint}}, out...)
	} else if rep.Families["SHM"] > 0 && rep.Families["P2P"] == 0 {
		why := "GPUs talk through host memory instead of NVLink/PCIe P2P"
		hint := "on PCIe-only nodes NCCL often skips P2P across host bridges; `gpudx comm` measures whether NCCL_P2P_LEVEL helps"
		if v, ok := rep.Env["NCCL_P2P_DISABLE"]; ok && v != "0" {
			why += " because NCCL_P2P_DISABLE=" + v + " is set"
			hint = "NCCL_P2P_DISABLE=" + v + " turns P2P off; `gpudx comm` measures what P2P would gain on this node before you unset it"
		}
		out = append([]Finding{{Level: ui.Warn, Severity: "warn", Text: "Peer-to-peer is not used: traffic goes through host shared memory (SHM)", Detail: why, Hint: hint}}, out...)
	}
	return out
}

// RenderTransport prints the transport report.
func RenderTransport(rep *TransportReport) {
	renderFindingList(rep.Findings)
	if len(rep.Pairs) == 0 {
		return
	}
	ui.Section("Rank pairs")
	t := ui.NewTable("ATTEMPT", "FROM", "TO", "TRANSPORT", "CHANNELS", "HOSTS").AlignRight(0, 1, 2, 4)
	// Group identical (attempt, transport, channels) rows when there are many pairs.
	rows := rep.Pairs
	if len(rows) > 64 {
		type gk struct {
			att      int
			via      string
			channels int
			same     bool
		}
		grp := map[gk][]PairTransport{}
		var order []gk
		for _, p := range rows {
			k := gk{p.Attempt, p.Transport, p.Channels, p.SameHost}
			if _, ok := grp[k]; !ok {
				order = append(order, k)
			}
			grp[k] = append(grp[k], p)
		}
		for _, k := range order {
			ps := grp[k]
			var srcs, dsts []int
			for _, p := range ps {
				srcs, dsts = append(srcs, p.Src), append(dsts, p.Dst)
			}
			t.Row(strconv.Itoa(k.att), ui.Ranks(srcs), ui.Ranks(dsts), viaCell(k.via, k.same), strconv.Itoa(k.channels), ui.Dim(fmt.Sprintf("%d pairs", len(ps))))
		}
	} else {
		for _, p := range rows {
			hosts := strings.Join(p.Hosts, " → ")
			if p.SameHost {
				hosts = p.Hosts[0] + ui.Dim(" (same host)")
			}
			t.Row(strconv.Itoa(p.Attempt), strconv.Itoa(p.Src), strconv.Itoa(p.Dst), viaCell(p.Transport, p.SameHost), strconv.Itoa(p.Channels), hosts)
		}
	}
	var env []string
	for k, v := range rep.Env {
		env = append(env, k+"="+v)
	}
	sort.Strings(env)
	cap := "one row per direction; channels = parallel rings/trees NCCL built for that pair"
	if len(env) > 0 {
		cap += "\nNCCL overrides from the environment: " + strings.Join(env, " ")
	}
	t.Caption(cap)
	t.Print()
}

func viaCell(via string, sameHost bool) string {
	fam := TransportFamily(via)
	l := transportLevel(fam)
	if fam == "NET/Socket" && sameHost {
		l = ui.Bad
	}
	return ui.C(l, via)
}

func plural(n int) string {
	if n == 1 {
		return ""
	}
	return "s"
}

// pairsText is "ranks 0↔1 (24 channels)" or "12 rank pairs (up to 8 channels)".
func pairsText(ps []PairTransport, fam string) string {
	pairs := map[[2]int]bool{}
	ch := 0
	for _, p := range ps {
		if p.Family != fam {
			continue
		}
		pairs[[2]int{min(p.Src, p.Dst), max(p.Src, p.Dst)}] = true
		ch = max(ch, p.Channels)
	}
	if len(pairs) == 1 {
		for k := range pairs {
			return fmt.Sprintf("ranks %d↔%d (%d channel%s)", k[0], k[1], ch, plural(ch))
		}
	}
	return fmt.Sprintf("%d rank pairs (up to %d channels)", len(pairs), ch)
}
