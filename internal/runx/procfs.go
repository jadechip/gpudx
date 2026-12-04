package runx

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Process inspection (/proc/<pid>/..., log files, a local HTTP endpoint, the clock) with
// record/replay, for commands that look at a running job (rank, hang).
//
// Unlike ReadFile, nothing here is recorded automatically: /proc/<pid>/environ and
// cmdline of arbitrary processes can hold secrets, so callers read with Proc*, scrub,
// and then record only what they report on with ProcRecord*. Replay reads the same
// fixture names ReadFile uses ("<fixtures>/files/<path with / → ->"), plus suffixes:
// ".link" (a symlink target), ".dir" (directory entries, one per line) and ".stat"
// (size and modification time of a file).

func procFixture(dir, path, suffix string) string {
	return filepath.Join(dir, "files", sanitize(strings.TrimPrefix(path, "/"))+suffix)
}

func recordDir() string {
	if Replaying() {
		return ""
	}
	return os.Getenv("GPUDX_RECORD")
}

func writeFixture(path, suffix string, b []byte) {
	dir := recordDir()
	if dir == "" {
		return
	}
	_ = os.MkdirAll(filepath.Join(dir, "files"), 0o755)
	_ = os.WriteFile(procFixture(dir, path, suffix), b, 0o644)
}

// ProcRead reads a host file without recording it (see ProcRecord).
func ProcRead(path string) ([]byte, error) {
	if dir := os.Getenv("GPUDX_FIXTURES"); dir != "" {
		return os.ReadFile(procFixture(dir, path, ""))
	}
	return os.ReadFile(path)
}

// A file read several times in one run (a process's stat before and after a CPU sample)
// is recorded once per read: path, then path@2, path@3, … (fixtures "-2", "-3"), and
// replay gives the reads back in that order. Recordings made before this (no
// files/gpudx-reads) kept only one copy of most files; see ProcLegacyReads.

const readsMarker = "gpudx-reads"

// ReadKey is the name the n-th read (1-based) of path is recorded under: path, path@2, …
func ReadKey(path string, n int) string {
	if n <= 1 {
		return path
	}
	return path + "@" + strconv.Itoa(n)
}

// ProcReadNth is ProcRead for the n-th read of path in this run. Live it reads the file;
// in replay it reads the fixture recorded for that read, or the last one recorded before
// it (a file read more often than when it was recorded keeps its last value).
func ProcReadNth(path string, n int) ([]byte, error) {
	dir := os.Getenv("GPUDX_FIXTURES")
	if dir == "" {
		return os.ReadFile(path)
	}
	for k := n; k > 1; k-- {
		if b, err := os.ReadFile(procFixture(dir, ReadKey(path, k), "")); err == nil {
			return b, nil
		}
	}
	return os.ReadFile(procFixture(dir, path, ""))
}

// ProcLegacyReads reports whether we replay a recording made before reads were numbered:
// there a CPU sample's first reading is under path and its second under path@2.
func ProcLegacyReads() bool {
	dir := os.Getenv("GPUDX_FIXTURES")
	if dir == "" {
		return false
	}
	_, err := os.Stat(filepath.Join(dir, "files", readsMarker))
	return err != nil
}

// ProcRecordRead saves (already scrubbed) content of the n-th read of path in this run.
func ProcRecordRead(path string, n int, b []byte) {
	if n > 1 && recordDir() != "" {
		writeFixture(readsMarker, "", []byte("numbered\n"))
	}
	writeFixture(ReadKey(path, n), "", b)
}

// ProcReadTail reads at most the last max bytes of a file (all of it when max <= 0).
func ProcReadTail(path string, max int64) ([]byte, error) {
	p := path
	if dir := os.Getenv("GPUDX_FIXTURES"); dir != "" {
		p = procFixture(dir, path, "")
	}
	f, err := os.Open(p)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if max > 0 && st.Size() > max {
		if _, err := f.Seek(st.Size()-max, io.SeekStart); err != nil {
			return nil, err
		}
	}
	return io.ReadAll(f)
}

// ProcReadlink reads a symlink (e.g. /proc/<pid>/fd/1) without recording it.
func ProcReadlink(path string) (string, error) {
	if dir := os.Getenv("GPUDX_FIXTURES"); dir != "" {
		b, err := os.ReadFile(procFixture(dir, path, ".link"))
		return strings.TrimSpace(string(b)), err
	}
	return os.Readlink(path)
}

// ProcReadDir lists a directory's entry names without recording them.
func ProcReadDir(path string) ([]string, error) {
	if dir := os.Getenv("GPUDX_FIXTURES"); dir != "" {
		b, err := os.ReadFile(procFixture(dir, path, ".dir"))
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
	out := make([]string, 0, len(ents))
	for _, e := range ents {
		out = append(out, e.Name())
	}
	return out, nil
}

// ProcStat returns a file's size and modification time.
func ProcStat(path string) (int64, time.Time, error) {
	if dir := os.Getenv("GPUDX_FIXTURES"); dir != "" {
		b, err := os.ReadFile(procFixture(dir, path, ".stat"))
		if err != nil {
			// A recorded file without a .stat: use the fixture itself.
			st, err2 := os.Stat(procFixture(dir, path, ""))
			if err2 != nil {
				return 0, time.Time{}, err
			}
			return st.Size(), st.ModTime(), nil
		}
		var size, ns int64
		if _, err := fmt.Sscanf(strings.TrimSpace(string(b)), "%d %d", &size, &ns); err != nil {
			return 0, time.Time{}, err
		}
		return size, time.Unix(0, ns).UTC(), nil
	}
	st, err := os.Stat(path)
	if err != nil {
		return 0, time.Time{}, err
	}
	return st.Size(), st.ModTime(), nil
}

// ProcExists reports whether a host path exists (a fixture of any kind in replay).
func ProcExists(path string) bool {
	if dir := os.Getenv("GPUDX_FIXTURES"); dir != "" {
		for _, sfx := range []string{"", ".stat", ".dir", ".link"} {
			if _, err := os.Stat(procFixture(dir, path, sfx)); err == nil {
				return true
			}
		}
		return false
	}
	_, err := os.Stat(path)
	return err == nil
}

// FileModTime is the modification time of a file opened by its local path (LocalPath):
// in replay, the time recorded with it (<fixture>.stat) when there is one. Zero when
// unknown.
func FileModTime(local string) time.Time {
	if Replaying() {
		if b, err := os.ReadFile(local + ".stat"); err == nil {
			var size, ns int64
			if _, err := fmt.Sscanf(strings.TrimSpace(string(b)), "%d %d", &size, &ns); err == nil {
				return time.Unix(0, ns).UTC()
			}
		}
	}
	st, err := os.Stat(local)
	if err != nil {
		return time.Time{}
	}
	return st.ModTime().UTC()
}

// LocalPath is where to open a host file from this process: the path itself live, its
// fixture in replay (for code that opens files itself, e.g. logs.Read, fr.Load).
func LocalPath(path string) string {
	if dir := os.Getenv("GPUDX_FIXTURES"); dir != "" {
		return procFixture(dir, path, "")
	}
	return path
}

// ProcRecord saves (already scrubbed) file content as the fixture for path.
func ProcRecord(path string, b []byte) { writeFixture(path, "", b) }

// ProcRecordLink saves a symlink target as the fixture for path.
func ProcRecordLink(path, target string) { writeFixture(path, ".link", []byte(target+"\n")) }

// ProcRecordDir saves directory entry names as the fixture for path.
func ProcRecordDir(path string, names []string) {
	writeFixture(path, ".dir", []byte(strings.Join(names, "\n")+"\n"))
}

// ProcRecordStat saves a file's size and modification time as the fixture for path.
func ProcRecordStat(path string, size int64, mtime time.Time) {
	writeFixture(path, ".stat", []byte(fmt.Sprintf("%d %d\n", size, mtime.UnixNano())))
}

// ProcForgetReadsAfter removes the recordings of reads of path after the n-th: a live
// view records every refresh over the last, and a refresh that read a file fewer times
// must not leave an earlier refresh's later reads behind.
func ProcForgetReadsAfter(path string, n int) {
	dir := recordDir()
	if dir == "" {
		return
	}
	for k := max(n, 1) + 1; ; k++ {
		if os.Remove(procFixture(dir, ReadKey(path, k), "")) != nil {
			return
		}
	}
}

// ProcRecordClock records t as the moment the recording shows (files/gpudx-clock). A live
// view records every refresh over the last; each says when it was taken.
func ProcRecordClock(t time.Time) {
	if d := recordDir(); d != "" {
		_ = os.MkdirAll(filepath.Join(d, "files"), 0o755)
		_ = os.WriteFile(filepath.Join(d, "files", "gpudx-clock"), []byte(t.UTC().Format(time.RFC3339Nano)+"\n"), 0o644)
	}
}

// ProcRecording reports whether this run records fixtures (GPUDX_RECORD, not replaying).
func ProcRecording() bool { return recordDir() != "" }

// ProcRecordFile copies a host file (e.g. a Flight Recorder dump) into the fixtures.
func ProcRecordFile(path string) {
	if recordDir() == "" {
		return
	}
	if b, err := os.ReadFile(path); err == nil {
		writeFixture(path, "", b)
	}
}

var (
	clockOnce sync.Once
	clockAt   time.Time
)

// ProcNow is the time process state was observed. Live it is time.Now() (and the first
// value is recorded); in replay it is the recorded time, so "no step for 4m12s" is
// reproducible on a laptop.
func ProcNow() time.Time {
	if dir := os.Getenv("GPUDX_FIXTURES"); dir != "" {
		if b, err := os.ReadFile(filepath.Join(dir, "files", "gpudx-clock")); err == nil {
			if t, err := time.Parse(time.RFC3339Nano, strings.TrimSpace(string(b))); err == nil {
				return t
			}
		}
		return time.Now()
	}
	now := time.Now()
	clockOnce.Do(func() {
		clockAt = now
		if d := recordDir(); d != "" {
			_ = os.MkdirAll(filepath.Join(d, "files"), 0o755)
			_ = os.WriteFile(filepath.Join(d, "files", "gpudx-clock"), []byte(now.UTC().Format(time.RFC3339Nano)+"\n"), 0o644)
		}
	})
	return now
}

// ProcSleep waits for d (or until ctx is done); in replay it returns at once.
func ProcSleep(ctx context.Context, d time.Duration) {
	if Replaying() {
		return
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
	case <-t.C:
	}
}

// ProbeResult is the outcome of one HTTP GET.
type ProbeResult struct {
	Status  int           `json:"status,omitempty"`
	Body    string        `json:"-"`
	Err     string        `json:"error,omitempty"`
	Latency time.Duration `json:"latency_ns,omitempty"`
}

// OK reports a 2xx answer.
func (p ProbeResult) OK() bool { return p.Err == "" && p.Status >= 200 && p.Status < 300 }

// ProcHTTP GETs a (local) URL with a short timeout, e.g. a trainer's metrics endpoint: a
// rank that is frozen stops answering. Recorded as files/http-<url>, body capped at 256 KiB.
func ProcHTTP(ctx context.Context, url string, timeout time.Duration) ProbeResult {
	name := "http-" + url
	if dir := os.Getenv("GPUDX_FIXTURES"); dir != "" {
		b, err := os.ReadFile(procFixture(dir, name, ""))
		if err != nil {
			return ProbeResult{Err: "no fixture for " + url}
		}
		head, body, _ := strings.Cut(string(b), "\n")
		if e, ok := strings.CutPrefix(head, "error "); ok {
			return ProbeResult{Err: e}
		}
		code, _ := strconv.Atoi(strings.TrimPrefix(head, "status "))
		return ProbeResult{Status: code, Body: body}
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	start := time.Now()
	res := ProbeResult{}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err == nil {
		var resp *http.Response
		resp, err = http.DefaultClient.Do(req)
		if err == nil {
			b, _ := io.ReadAll(io.LimitReader(resp.Body, 256<<10))
			resp.Body.Close()
			res.Status, res.Body = resp.StatusCode, string(b)
		}
	}
	res.Latency = time.Since(start)
	if err != nil {
		res.Err = err.Error()
		if ctx.Err() == context.DeadlineExceeded {
			res.Err = fmt.Sprintf("no answer within %s", timeout)
		}
	}
	if recordDir() != "" {
		if res.Err != "" {
			writeFixture(name, "", []byte("error "+res.Err+"\n"))
		} else {
			writeFixture(name, "", []byte(fmt.Sprintf("status %d\n%s", res.Status, res.Body)))
		}
	}
	return res
}
