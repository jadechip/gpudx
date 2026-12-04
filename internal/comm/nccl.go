package comm

import (
	"context"
	"fmt"
	"sort"
	"strings"

	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/runx"
)

// ProbeNCCL reports the NCCL settings in effect for this shell (NCCL_* variables,
// /etc/nccl.conf, ~/.nccl.conf) and the installed NCCL version.
func ProbeNCCL(ctx context.Context) *report.Section { return ncclSection(newFacts(ctx), nil) }

// NCCLSetting is one NCCL_* setting and where it came from.
type NCCLSetting struct {
	Key      string          `json:"key"`
	Value    string          `json:"value"`
	From     string          `json:"from"` // "environment", "/etc/nccl.conf", ...
	Meaning  string          `json:"meaning,omitempty"`
	Severity report.Severity `json:"severity,omitempty"`
	Logged   bool            `json:"logged_by_nccl,omitempty"` // NCCL's log confirms it read it
}

// NCCLConfig is the NCCL probe's structured result.
type NCCLConfig struct {
	Settings  []NCCLSetting `json:"settings"`
	Version   string        `json:"version,omitempty"`
	VersionOf string        `json:"version_source,omitempty"`
	Installed []string      `json:"installed,omitempty"`
}

// Get returns the value of a setting ("" if unset).
func (c NCCLConfig) Get(key string) string {
	for _, s := range c.Settings {
		if s.Key == key {
			return s.Value
		}
	}
	return ""
}

// settingMeaning explains an NCCL variable and how much it matters for speed.
func settingMeaning(k, v string) (string, report.Severity) {
	on := v == "1"
	switch k {
	case "NCCL_P2P_DISABLE":
		if on {
			return "GPU-to-GPU P2P (NVLink or PCIe) is off: traffic goes through host memory", report.Warn
		}
		return "P2P allowed", report.None
	case "NCCL_SHM_DISABLE":
		if on {
			return "shared-memory transport is off: without P2P, GPUs of one node talk over sockets", report.Warn
		}
		return "shared memory allowed", report.None
	case "NCCL_P2P_LEVEL":
		return "farthest path P2P may use (LOC < NVL < PIX < PXB < PHB < SYS)", report.Info
	case "NCCL_IB_DISABLE":
		if on {
			return "InfiniBand/RoCE off: traffic between nodes goes over TCP sockets", report.Info
		}
		return "InfiniBand allowed", report.None
	case "NCCL_NET_GDR_LEVEL":
		return "farthest NIC↔GPU path for GPUDirect RDMA", report.Info
	case "NCCL_NET_GDR_READ":
		return "GPUDirect RDMA for sends", report.None
	case "NCCL_SOCKET_IFNAME":
		return "network interface(s) for TCP traffic and bootstrap", report.None
	case "NCCL_IB_HCA":
		return "which RDMA devices/ports NCCL uses", report.None
	case "NCCL_ALGO":
		return "forces the algorithm (Ring, Tree, …): can cost bandwidth", report.Info
	case "NCCL_PROTO":
		return "forces the protocol (LL, LL128, Simple): can cost bandwidth", report.Info
	case "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS", "NCCL_MIN_CTAS", "NCCL_MAX_CTAS", "NCCL_NCHANNELS_PER_NET_PEER":
		return "limits parallel channels: fewer channels, less bandwidth", report.Info
	case "NCCL_TOPO_FILE":
		return "a topology file replaces detection: a wrong one misleads NCCL", report.Info
	case "NCCL_CUMEM_ENABLE":
		return "CUDA VMM (cuMem) buffers", report.None
	case "NCCL_NVLS_ENABLE":
		return "NVLink SHARP (NVSwitch multicast)", report.None
	case "NCCL_DEBUG", "NCCL_DEBUG_SUBSYS", "NCCL_DEBUG_FILE":
		return "logging", report.None
	case "NCCL_CONF_FILE":
		return "an extra NCCL config file", report.None
	}
	return "", report.None
}

func readConf(path string) map[string]string {
	b, err := runx.ReadFile(path)
	if err != nil {
		return nil
	}
	m := map[string]string{}
	for _, l := range strings.Split(string(b), "\n") {
		l = strings.TrimSpace(l)
		if l == "" || strings.HasPrefix(l, "#") {
			continue
		}
		if k, v, ok := strings.Cut(l, "="); ok && strings.HasPrefix(strings.TrimSpace(k), "NCCL_") {
			m[strings.TrimSpace(k)] = strings.TrimSpace(v)
		}
	}
	return m
}

// ncclConfig merges the settings NCCL would read in this shell: config files first, the
// environment wins (NCCL's own precedence). run (optional) adds the version in effect and
// marks the settings NCCL's log confirms.
func ncclConfig(f *facts, run *BenchRun) NCCLConfig {
	env := f.shellEnv()
	merged := map[string]NCCLSetting{}
	files := []string{"/etc/nccl.conf"}
	if h := env["HOME"]; h != "" {
		files = append(files, strings.TrimSuffix(h, "/")+"/.nccl.conf")
	}
	if c := env["NCCL_CONF_FILE"]; c != "" {
		files = append(files, c)
	}
	for _, p := range files {
		for k, v := range readConf(p) {
			merged[k] = NCCLSetting{Key: k, Value: v, From: p}
		}
	}
	for k, v := range env {
		if strings.HasPrefix(k, "NCCL_") {
			merged[k] = NCCLSetting{Key: k, Value: v, From: "environment"}
		}
	}
	var c NCCLConfig
	for _, s := range merged {
		s.Meaning, s.Severity = settingMeaning(s.Key, s.Value)
		if run != nil && run.Result != nil && run.Result.Log.Env(s.Key) != "" {
			s.Logged = true
		}
		c.Settings = append(c.Settings, s)
	}
	sort.Slice(c.Settings, func(i, j int) bool { return c.Settings[i].Key < c.Settings[j].Key })
	if run != nil && run.Result != nil && run.Result.NCCLVersion != "" {
		c.Version, c.VersionOf = run.Result.NCCLVersion, "loaded by "+run.Command
	} else {
		c.Installed = f.installedNCCL()
	}
	return c
}

func ncclSection(f *facts, run *BenchRun) *report.Section {
	s := &report.Section{ID: "nccl", Title: "NCCL settings"}
	s.Source("environment (NCCL_*)", "/etc/nccl.conf", "~/.nccl.conf")
	c := ncclConfig(f, run)
	s.Data = c
	var effective []NCCLSetting
	for _, st := range c.Settings {
		if !strings.HasPrefix(st.Key, "NCCL_DEBUG") {
			effective = append(effective, st)
		}
	}
	switch {
	case c.Version != "":
		s.Summary = "NCCL " + c.Version
	case len(c.Installed) > 0:
		s.Summary = "NCCL " + strings.Fields(c.Installed[0])[0] + " installed"
	}
	if len(effective) == 0 {
		s.Add(report.Finding{Severity: report.OK, Area: "nccl",
			Title:    "No NCCL_* settings in this shell or nccl.conf: NCCL chooses transports by itself",
			Evidence: []report.Evidence{{Source: "environment, /etc/nccl.conf, ~/.nccl.conf", Measured: "no NCCL_* overrides"}}})
	}
	for _, st := range effective {
		if st.Severity == report.None {
			continue
		}
		ev := report.Evidence{Source: st.From, Measured: st.Key + "=" + st.Value}
		if st.Logged {
			ev.Note = "NCCL's log confirms it read this setting"
		}
		s.Add(report.Finding{Severity: st.Severity, Area: "nccl", Title: fmt.Sprintf("%s=%s (%s): %s", st.Key, st.Value, st.From, st.Meaning),
			Evidence: []report.Evidence{ev}})
	}
	switch {
	case c.Version != "":
		s.Add(report.Finding{Severity: report.Info, Area: "nccl", Title: "NCCL " + c.Version + " (the library nccl-tests loaded in this run)",
			Evidence: []report.Evidence{{Source: "NCCL_DEBUG=INFO log of " + run.Command, Measured: "NCCL version " + c.Version}}})
	case len(c.Installed) > 0:
		s.Add(report.Finding{Severity: report.Info, Area: "nccl", Title: "NCCL installed: " + strings.Join(c.Installed, "; "),
			Detail:   "the version a job actually loads is in its NCCL_DEBUG=INFO log (\"NCCL version …\")",
			Evidence: []report.Evidence{{Source: "PyTorch wheel dist-info", Measured: strings.Join(c.Installed, "; ")}}})
	}
	if len(c.Settings) > 0 {
		t := report.NewTable("VARIABLE", "VALUE", "FROM", "MEANING")
		for _, st := range c.Settings {
			t.RowCells(report.Cell{Text: st.Key}, report.C(st.Severity, st.Value), report.Cell{Text: st.From}, report.Cell{Text: st.Meaning})
		}
		s.AddTable(t)
	}
	s.Notes = append(s.Notes, "a job's own environment can differ (launcher, pod spec, torchrun): with NCCL_DEBUG=INFO, NCCL logs \"NCCL_X set by environment to Y\" for each setting it reads")
	return s
}
