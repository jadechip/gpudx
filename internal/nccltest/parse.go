// Package nccltest runs NVIDIA's nccl-tests (all_reduce_perf and friends), parses their
// output, works out which transport NCCL chose (NVLink P2P, shared memory, TCP sockets,
// InfiniBand) and judges the bandwidth against what the node's topology should deliver.
package nccltest

import (
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// Perf is one half (out-of-place or in-place) of a result row.
type Perf struct {
	TimeUS float64 `json:"time_us"`
	AlgBW  float64 `json:"algbw_gbs"`
	BusBW  float64 `json:"busbw_gbs"`
	Wrong  int64   `json:"wrong"` // -1 when not checked (N/A)
}

// Row is one message size.
type Row struct {
	Size  int64  `json:"size_bytes"`
	Count int64  `json:"count"`
	Type  string `json:"type"`
	Redop string `json:"redop"`
	Root  int    `json:"root"`
	OOP   Perf   `json:"out_of_place"`
	IP    Perf   `json:"in_place"`
}

// Best returns the faster half of the row (higher bus bandwidth).
func (r Row) Best() Perf {
	if r.IP.BusBW > r.OOP.BusBW {
		return r.IP
	}
	return r.OOP
}

// Transport is one way NCCL connected two ranks, with how many channels used it.
type Transport struct {
	Name     string `json:"name"`  // as NCCL prints it: "P2P/CUMEM/read", "SHM/direct/direct", "NET/Socket/0"
	Class    string `json:"class"` // P2P, SHM, NET/Socket, NET/IB, NVLS, CollNet
	Channels int    `json:"channels"`
}

// Result is a parsed nccl-tests run.
type Result struct {
	Op          string      `json:"op"`
	Command     string      `json:"command,omitempty"`
	GPUs        int         `json:"gpus"`
	Devices     []string    `json:"devices,omitempty"`
	NCCLVersion string      `json:"nccl_version,omitempty"`
	TestVersion string      `json:"nccl_tests_version,omitempty"`
	Rows        []Row       `json:"rows"`
	AvgBusBW    float64     `json:"avg_busbw_gbs"`
	PeakBusBW   float64     `json:"peak_busbw_gbs"`
	PeakSize    int64       `json:"peak_size_bytes"`
	Wrong       int64       `json:"wrong"`
	Transports  []Transport `json:"transports,omitempty"`
	Errors      []string    `json:"errors,omitempty"`
	Env         []string    `json:"env,omitempty"`
	Hosts       []string    `json:"hosts,omitempty"` // hosts of the ranks (nccl-tests "# Rank N ... on HOST")
	Log         LogFacts    `json:"nccl_log"`
}

// SingleNode reports whether every rank ran on one host. NCCL's own nNodes is not
// reliable for that: with shared memory disabled it counts every rank as its own node.
func (r *Result) SingleNode() bool {
	if len(r.Hosts) > 0 {
		return len(r.Hosts) == 1
	}
	return r.Log.Nodes <= 1
}

// LogFacts are what NCCL's own INFO log says about its decisions in this run: the
// evidence for why it picked a transport.
type LogFacts struct {
	// P2PCheck is NCCL's "Check P2P Type" line: isAllDirectP2p (NCCL will use direct P2P
	// between every pair), isAllCudaP2p (CUDA allows P2P between every pair).
	P2PCheck     string `json:"p2p_check,omitempty"`
	AllDirectP2P *bool  `json:"all_direct_p2p,omitempty"`
	AllCudaP2P   *bool  `json:"all_cuda_p2p,omitempty"`
	// EnvSet lists the settings NCCL reports it read from the environment ("NCCL_P2P_LEVEL=SYS").
	EnvSet []string `json:"env_set,omitempty"`
	// GraphType is the path type of NCCL's topology search ("PHB/PIX": intra-node/inter-node).
	GraphType string `json:"graph_type,omitempty"`
	Nodes     int    `json:"nodes,omitempty"`   // nNodes from the communicator init line
	Network   string `json:"network,omitempty"` // "Socket", "IB", ... ("Using network X")
	// Notes are other lines worth showing as evidence (P2P refused, no IB device, ...).
	Notes []string `json:"notes,omitempty"`
}

// MainTransport is the transport used by the most channels ("" if none was logged).
func (r *Result) MainTransport() Transport {
	if len(r.Transports) == 0 {
		return Transport{}
	}
	return r.Transports[0]
}

var (
	channelRe = regexp.MustCompile(`Channel (\d+)(?:/\d+)? : \d+\[[0-9a-fx]+\] -> \d+\[[0-9a-fx]+\](?: \[(?:send|receive)\])? via (\S+(?: pointer)?)`)
	p2pTypeRe = regexp.MustCompile(`Check P2P Type (isAllDirectP2p (\d) .*?isAllCudaP2p (\d).*?)\s*$`)
	envSetRe  = regexp.MustCompile(`NCCL INFO (NCCL_[A-Z0-9_]+) set by environment to (\S+?)\.?\s*$`)
	graphRe   = regexp.MustCompile(`NCCL INFO Pattern \d+, crossNic \d+, nChannels \d+, bw [\d.]+/[\d.]+, type (\S+?),`)
	nNodesRe  = regexp.MustCompile(`NCCL INFO comm \S+ rank \d+ nRanks \d+ nNodes (\d+)`)
	netRe     = regexp.MustCompile(`NCCL INFO Using network (\S+)`)
	noteRe    = regexp.MustCompile(`NCCL INFO ((?:P2P is disabled|Could not enable P2P|peer query failed|NET/IB : No device found|NCCL_SHM_DISABLE|SHM is disabled|P2P disabled).*?)\s*$`)
	libRe     = regexp.MustCompile(`nccl-library=(\d+)`)
	testVerRe = regexp.MustCompile(`nccl-tests version (\S+)`)
	ncclVerRe = regexp.MustCompile(`NCCL INFO NCCL version (\S+)`)
	avgRe     = regexp.MustCompile(`# Avg bus bandwidth\s*:\s*([\d.]+)`)
	nGpusRe   = regexp.MustCompile(`nGpus (\d+)`)
	hostRe    = regexp.MustCompile(`#\s+Rank\s+\d+ .*? on (\S+) device`)
	deviceRe  = regexp.MustCompile(`#\s+Rank\s+\d+ .*device\s+(\d+) \[[^\]]+\] (.+)$`)
	errRe     = regexp.MustCompile(`(Test (?:NCCL|CUDA) failure.*|Test failure.*|NCCL WARN .*|Cuda failure .*|Invalid number of GPUs.*|unhandled (?:cuda|system) error.*)`)
	testName  = regexp.MustCompile(`Collective test (?:starting|concluded): (\w+)_perf`)
)

// Parse reads nccl-tests output (stdout and stderr, NCCL_DEBUG lines may be interleaved).
func Parse(out string) *Result {
	r := &Result{}
	chans := map[string]int{}
	seenErr := map[string]bool{}
	fromLog := false
	for _, line := range strings.Split(out, "\n") {
		line = strings.TrimRight(line, "\r")
		if m := channelRe.FindStringSubmatch(line); m != nil {
			chans[m[2]]++
			continue
		}
		if m := ncclVerRe.FindStringSubmatch(line); m != nil && !fromLog {
			r.NCCLVersion, fromLog = m[1], true // NCCL's own banner beats the header ("+cuda12.9")
		}
		if strings.Contains(line, "NCCL INFO") {
			r.Log.add(line)
			continue
		}
		if m := errRe.FindStringSubmatch(line); m != nil {
			e := strings.TrimSpace(m[1])
			if !seenErr[e] {
				seenErr[e] = true
				r.Errors = append(r.Errors, e)
			}
			continue
		}
		t := strings.TrimSpace(line)
		if strings.HasPrefix(t, "#") {
			if m := libRe.FindStringSubmatch(t); m != nil && r.NCCLVersion == "" {
				r.NCCLVersion = VersionFromCode(m[1])
			}
			if m := testVerRe.FindStringSubmatch(t); m != nil {
				r.TestVersion = m[1]
			}
			if m := avgRe.FindStringSubmatch(t); m != nil {
				r.AvgBusBW, _ = strconv.ParseFloat(m[1], 64)
			}
			if m := nGpusRe.FindStringSubmatch(t); m != nil && r.GPUs == 0 {
				r.GPUs, _ = strconv.Atoi(m[1])
			}
			if m := deviceRe.FindStringSubmatch(t); m != nil {
				r.Devices = append(r.Devices, strings.TrimSpace(m[2]))
			}
			if m := hostRe.FindStringSubmatch(t); m != nil {
				r.Hosts = appendUnique(r.Hosts, m[1])
			}
			if m := testName.FindStringSubmatch(t); m != nil {
				r.Op = m[1]
			}
			continue
		}
		if row, ok := parseRow(t); ok {
			r.Rows = append(r.Rows, row)
		}
	}
	for _, row := range r.Rows {
		b := row.Best()
		if b.BusBW > r.PeakBusBW {
			r.PeakBusBW, r.PeakSize = b.BusBW, row.Size
		}
		for _, p := range []Perf{row.OOP, row.IP} {
			if p.Wrong > 0 {
				r.Wrong += p.Wrong
			}
		}
	}
	if r.GPUs == 0 && len(r.Devices) > 0 {
		r.GPUs = len(r.Devices)
	}
	for name, n := range chans {
		r.Transports = append(r.Transports, Transport{Name: name, Class: Classify(name), Channels: n})
	}
	sort.Slice(r.Transports, func(i, j int) bool {
		if r.Transports[i].Channels != r.Transports[j].Channels {
			return r.Transports[i].Channels > r.Transports[j].Channels
		}
		return r.Transports[i].Name < r.Transports[j].Name
	})
	return r
}

func (l *LogFacts) add(line string) {
	switch {
	case p2pTypeRe.MatchString(line):
		if l.P2PCheck == "" {
			m := p2pTypeRe.FindStringSubmatch(line)
			d, c := m[2] == "1", m[3] == "1"
			l.P2PCheck, l.AllDirectP2P, l.AllCudaP2P = m[1], &d, &c
		}
	case envSetRe.MatchString(line):
		m := envSetRe.FindStringSubmatch(line)
		l.EnvSet = appendUnique(l.EnvSet, m[1]+"="+m[2])
	case graphRe.MatchString(line):
		if l.GraphType == "" {
			l.GraphType = graphRe.FindStringSubmatch(line)[1]
		}
	case nNodesRe.MatchString(line):
		l.Nodes, _ = strconv.Atoi(nNodesRe.FindStringSubmatch(line)[1])
	case netRe.MatchString(line):
		l.Network = netRe.FindStringSubmatch(line)[1]
	case noteRe.MatchString(line):
		l.Notes = appendUnique(l.Notes, noteRe.FindStringSubmatch(line)[1])
	}
}

func appendUnique(ss []string, s string) []string {
	for _, x := range ss {
		if x == s {
			return ss
		}
	}
	return append(ss, s)
}

// Env returns the value NCCL reported reading for an NCCL_* variable ("" if it did not).
func (l LogFacts) Env(key string) string {
	for _, kv := range l.EnvSet {
		if k, v, _ := strings.Cut(kv, "="); k == key {
			return v
		}
	}
	return ""
}

// parseRow parses "size count type redop root  time algbw busbw #wrong  time algbw busbw #wrong".
func parseRow(t string) (Row, bool) {
	f := strings.Fields(t)
	if len(f) < 13 {
		return Row{}, false
	}
	size, err1 := strconv.ParseInt(f[0], 10, 64)
	count, err2 := strconv.ParseInt(f[1], 10, 64)
	if err1 != nil || err2 != nil {
		return Row{}, false
	}
	root, _ := strconv.Atoi(f[4])
	r := Row{Size: size, Count: count, Type: f[2], Redop: f[3], Root: root}
	var ok1, ok2 bool
	r.OOP, ok1 = parsePerf(f[5:9])
	r.IP, ok2 = parsePerf(f[9:13])
	return r, ok1 || ok2
}

func parsePerf(f []string) (Perf, bool) {
	var p Perf
	var err error
	if p.TimeUS, err = strconv.ParseFloat(f[0], 64); err != nil {
		return p, false
	}
	p.AlgBW, _ = strconv.ParseFloat(f[1], 64)
	p.BusBW, _ = strconv.ParseFloat(f[2], 64)
	if w, err := strconv.ParseInt(f[3], 10, 64); err == nil {
		p.Wrong = w
	} else {
		p.Wrong = -1
	}
	return p, true
}

// Classify maps an NCCL transport string to its family.
func Classify(name string) string {
	switch {
	case strings.HasPrefix(name, "P2P"):
		return "P2P"
	case strings.HasPrefix(name, "SHM"):
		return "SHM"
	case strings.HasPrefix(name, "NET/IB"):
		return "NET/IB"
	case strings.HasPrefix(name, "NET/Socket"):
		return "NET/Socket"
	case strings.HasPrefix(name, "NET"):
		return "NET"
	case strings.HasPrefix(name, "NVLS"):
		return "NVLS"
	case strings.HasPrefix(name, "CollNet"):
		return "CollNet"
	}
	return name
}

// Describe explains a transport in plain words. nvlink says whether the GPUs are joined
// by NVLink (so P2P runs over it rather than over PCIe).
func Describe(t Transport, nvlink bool) string {
	switch t.Class {
	case "P2P":
		if nvlink {
			return "NVLink, GPU to GPU directly"
		}
		return "PCIe peer-to-peer, GPU to GPU"
	case "SHM":
		return "through host shared memory (crosses PCIe twice)"
	case "NET/Socket":
		return "TCP sockets through the kernel network stack"
	case "NET/IB":
		if strings.Contains(t.Name, "GDRDMA") {
			return "InfiniBand/RoCE with GPUDirect RDMA"
		}
		return "InfiniBand/RoCE, staged through host memory (no GPUDirect RDMA)"
	case "NVLS":
		return "NVSwitch multicast (NVLink SHARP)"
	case "":
		return "not logged"
	}
	return t.Name
}

// VersionFromCode turns NCCL's version code (22907) into "2.29.7".
func VersionFromCode(code string) string {
	n, err := strconv.Atoi(code)
	if err != nil || n < 1000 {
		return code
	}
	if n >= 20900 { // NCCL >= 2.9: major*10000 + minor*100 + patch
		return fmt.Sprintf("%d.%d.%d", n/10000, (n%10000)/100, n%100)
	}
	return fmt.Sprintf("%d.%d.%d", n/1000, (n%1000)/100, n%100)
}

// ParseSize parses nccl-tests sizes: "8M", "1G", "512K", "4096".
func ParseSize(s string) (int64, error) {
	s = strings.TrimSpace(strings.ToUpper(s))
	mult := int64(1)
	switch {
	case strings.HasSuffix(s, "K"):
		mult, s = 1<<10, strings.TrimSuffix(s, "K")
	case strings.HasSuffix(s, "M"):
		mult, s = 1<<20, strings.TrimSuffix(s, "M")
	case strings.HasSuffix(s, "G"):
		mult, s = 1<<30, strings.TrimSuffix(s, "G")
	}
	n, err := strconv.ParseInt(s, 10, 64)
	if err != nil || n <= 0 {
		return 0, fmt.Errorf("bad size %q (use e.g. 8M, 1G)", s)
	}
	return n * mult, nil
}

// HumanSize formats a power-of-two message size compactly: 8 MiB, 1 GiB, 512 KiB.
func HumanSize(n int64) string {
	switch {
	case n >= 1<<30 && n%(1<<30) == 0:
		return fmt.Sprintf("%d GiB", n>>30)
	case n >= 1<<20 && n%(1<<20) == 0:
		return fmt.Sprintf("%d MiB", n>>20)
	case n >= 1<<10 && n%(1<<10) == 0:
		return fmt.Sprintf("%d KiB", n>>10)
	}
	return fmt.Sprintf("%d B", n)
}
