package doctor

import (
	"context"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"github.com/jadechip/gpudx/internal/runx"
)

// Probe helpers that runx does not offer (directory listings, existence checks, PATH
// lookups of many binaries at once). They follow runx's record/replay conventions: in
// replay mode they read <fixtures>/files/<path>.ls / .exists, in record mode they write
// them. Candidates to move into runx.

var unsafeChars = regexp.MustCompile(`[^A-Za-z0-9._=,+-]+`)

func fixtureFile(path, suffix string) string {
	return unsafeChars.ReplaceAllString(strings.TrimPrefix(path, "/"), "-") + suffix
}

// listDir returns the names in a directory, sorted.
func listDir(path string) ([]string, error) {
	if dir := os.Getenv("GPUDX_FIXTURES"); dir != "" {
		b, err := os.ReadFile(filepath.Join(dir, "files", fixtureFile(path, ".ls")))
		if err != nil {
			return nil, err
		}
		var out []string
		for _, l := range strings.Split(string(b), "\n") {
			if l = strings.TrimSpace(l); l != "" {
				out = append(out, l)
			}
		}
		return out, nil
	}
	ents, err := os.ReadDir(path)
	if err != nil {
		return nil, err
	}
	var out []string
	for _, e := range ents {
		out = append(out, e.Name())
	}
	sort.Strings(out)
	if dir := os.Getenv("GPUDX_RECORD"); dir != "" {
		_ = os.MkdirAll(filepath.Join(dir, "files"), 0o755)
		_ = os.WriteFile(filepath.Join(dir, "files", fixtureFile(path, ".ls")), []byte(strings.Join(out, "\n")+"\n"), 0o644)
	}
	return out, nil
}

// exists reports whether a path exists (any type).
func exists(path string) bool {
	if dir := os.Getenv("GPUDX_FIXTURES"); dir != "" {
		for _, suf := range []string{"", ".exists", ".ls"} {
			if _, err := os.Stat(filepath.Join(dir, "files", fixtureFile(path, suf))); err == nil {
				return true
			}
		}
		return false
	}
	_, err := os.Stat(path)
	if err == nil {
		if dir := os.Getenv("GPUDX_RECORD"); dir != "" {
			_ = os.MkdirAll(filepath.Join(dir, "files"), 0o755)
			_ = os.WriteFile(filepath.Join(dir, "files", fixtureFile(path, ".exists")), nil, 0o644)
		}
	}
	return err == nil
}

func notExist(err error) bool { return errors.Is(err, fs.ErrNotExist) }

// toolNames are the executables doctor and setup care about (looked up in one call).
var toolNames = []string{
	"nvidia-smi", "dcgmi", "nv-hostengine", "nvcc", "py-spy", "ibstat", "dmesg", "journalctl",
	"supervisorctl", "systemctl", "uv", "pip3", "git", "curl", "make", "apt-get", "dnf", "sudo",
}

// which looks up executables on PATH with one `which` call (replayable as one fixture),
// falling back to runx.Has per name. Values are the resolved paths.
func which(ctx context.Context, names ...string) map[string]string {
	found := map[string]string{}
	res, err := runx.Run(ctx, "which", names...)
	if err == nil || res.Stdout != "" {
		for _, l := range strings.Split(res.Stdout, "\n") {
			l = strings.TrimSpace(l)
			if l == "" {
				continue
			}
			found[filepath.Base(l)] = l
		}
	}
	if err != nil && res.Stdout == "" { // `which` itself missing, or no fixture
		for _, n := range names {
			if runx.Has(n) {
				found[n] = n
			}
		}
	}
	return found
}

// procStatusCaps returns the CapEff bitmask from /proc/self/status, and whether this
// process runs as root.
func procStatusCaps() (caps uint64, root bool, err error) {
	b, err := runx.ReadFile("/proc/self/status")
	if err != nil {
		return 0, false, err
	}
	err = errors.New("no CapEff in /proc/self/status")
	for _, l := range strings.Split(string(b), "\n") {
		if v, ok := strings.CutPrefix(l, "CapEff:"); ok {
			caps, err = parseHex(strings.TrimSpace(v))
		}
		if v, ok := strings.CutPrefix(l, "Uid:"); ok {
			f := strings.Fields(v)
			root = len(f) > 0 && f[0] == "0"
		}
	}
	return caps, root, err
}

func parseHex(s string) (uint64, error) {
	var n uint64
	for _, c := range s {
		var d uint64
		switch {
		case c >= '0' && c <= '9':
			d = uint64(c - '0')
		case c >= 'a' && c <= 'f':
			d = uint64(c-'a') + 10
		case c >= 'A' && c <= 'F':
			d = uint64(c-'A') + 10
		default:
			return 0, errors.New("bad hex " + s)
		}
		n = n<<4 | d
	}
	return n, nil
}

// Linux capability bits.
const (
	capSysPtrace = 19
	capSysAdmin  = 21
	capSyslog    = 34
)

func hasCap(caps uint64, bit uint) bool { return caps&(1<<bit) != 0 }
