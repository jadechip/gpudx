package runx

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/jadechip/gpudx/internal/app"
)

func TestFixtureNameShortAndLong(t *testing.T) {
	if got := FixtureName("nvidia-smi", []string{"-q", "-x"}); got != "nvidia-smi__-q_-x.txt" {
		t.Fatalf("got %q", got)
	}
	long := []string{"--query-gpu=" + strings.Repeat("field,", 60), "--format=csv"}
	a, b := FixtureName("nvidia-smi", long), FixtureName("nvidia-smi", append(long, "x"))
	if len(a) > 190 || a == b {
		t.Fatalf("long names must be bounded and unique: %q %q", a, b)
	}
}

func TestReplayAndLegacyNames(t *testing.T) {
	dir := t.TempDir()
	long := []string{"--query-gpu=" + strings.Repeat("field,", 60)}
	os.WriteFile(filepath.Join(dir, legacyFixtureName("nvidia-smi", long)), []byte("legacy"), 0o644)
	os.WriteFile(filepath.Join(dir, FixtureName("dcgmi", []string{"health", "-c"})), []byte("ok"), 0o644)
	os.WriteFile(filepath.Join(dir, FixtureName("dcgmi", []string{"health", "-c"})+".meta"), []byte("exit=3\nboom"), 0o644)
	t.Setenv("GPUDX_FIXTURES", dir)

	if r, err := Run(context.Background(), "nvidia-smi", long...); err != nil || r.Stdout != "legacy" {
		t.Fatalf("legacy fixture not replayed: %v %q", err, r.Stdout)
	}
	r, err := Run(context.Background(), "dcgmi", "health", "-c")
	if err == nil || r.ExitCode != 3 || r.Stdout != "ok" || !strings.Contains(r.Stderr, "boom") {
		t.Fatalf("meta not applied: %v %+v", err, r)
	}
	if _, err := Run(context.Background(), "missing-tool"); err == nil {
		t.Fatal("expected not-found in replay")
	}
	if !Has("dcgmi") || Has("missing-tool") || !Replaying() {
		t.Fatal("Has/Replaying wrong in replay mode")
	}
}

// A file read several times in one run is recorded once per read (path, path@2, …) and
// replayed in order; a later read than recorded keeps the last value.
func TestNumberedReads(t *testing.T) {
	rec := t.TempDir()
	t.Setenv("GPUDX_FIXTURES", "")
	t.Setenv("GPUDX_RECORD", rec)
	ProcRecordRead("/proc/7/stat", 1, []byte("7 (python) D"))
	ProcRecordRead("/proc/7/stat", 2, []byte("7 (python) R"))
	if _, err := os.Stat(filepath.Join(rec, "files", "proc-7-stat-2")); err != nil {
		t.Fatalf("second read not recorded as -2: %v", err)
	}
	t.Setenv("GPUDX_RECORD", "")
	t.Setenv("GPUDX_FIXTURES", rec)
	if ProcLegacyReads() {
		t.Error("a numbered recording is not legacy")
	}
	for n, want := range map[int]string{1: "7 (python) D", 2: "7 (python) R", 3: "7 (python) R"} {
		if b, err := ProcReadNth("/proc/7/stat", n); err != nil || string(b) != want {
			t.Errorf("read %d: %q %v", n, b, err)
		}
	}
	// Recordings from before (no files/gpudx-reads marker) are legacy.
	old := t.TempDir()
	os.MkdirAll(filepath.Join(old, "files"), 0o755)
	os.WriteFile(filepath.Join(old, "files", "proc-7-stat"), []byte("x"), 0o644)
	t.Setenv("GPUDX_FIXTURES", old)
	if !ProcLegacyReads() {
		t.Error("a recording without the marker is legacy")
	}
	if b, err := ProcReadNth("/proc/7/stat", 2); err != nil || string(b) != "x" {
		t.Errorf("legacy second read: %q %v", b, err)
	}
}

// A command whose child keeps stdout open must not hold Run past its timeout (WaitDelay):
// without it Run waited for the child, 8.5 s for a 1 s timeout.
func TestRunTimeoutWithChildHoldingStdout(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "gpudx-fake-hang"), []byte("#!/bin/sh\nsleep 6 &\nsleep 6\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", dir+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("GPUDX_FIXTURES", "")
	t.Setenv("GPUDX_RECORD", "")
	old := app.Opts.Timeout
	app.Opts.Timeout = time.Second
	defer func() { app.Opts.Timeout = old }()
	start := time.Now()
	_, err := Run(context.Background(), "gpudx-fake-hang")
	if el := time.Since(start); el > time.Second+WaitDelay+time.Second {
		t.Errorf("Run returned after %s", el)
	}
	if err == nil || !strings.Contains(err.Error(), "timed out") {
		t.Errorf("err %v", err)
	}
}

// Round 1 #12: a recording holds one refresh. A refresh's command outputs are written with
// its /proc reads (Commit); a command run outside a refresh (a health check) doesn't
// overwrite them; the next refresh does; an answer that comes after its refresh
// committed is recorded at once.
func TestRecordingHoldsOneRefresh(t *testing.T) {
	bin, rec := t.TempDir(), t.TempDir()
	out := filepath.Join(bin, "out")
	if err := os.WriteFile(filepath.Join(bin, "gpudx-fake-smi"), []byte("#!/bin/sh\ncat "+out+"\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("GPUDX_FIXTURES", "")
	t.Setenv("GPUDX_RECORD", rec)
	fixture := filepath.Join(rec, FixtureName("gpudx-fake-smi", nil))
	run := func(ctx context.Context, say string) {
		t.Helper()
		os.WriteFile(out, []byte(say), 0o644)
		if _, err := Run(ctx, "gpudx-fake-smi"); err != nil {
			t.Fatal(err)
		}
	}
	recorded := func() string { b, _ := os.ReadFile(fixture); return string(b) }

	c := &Capture{}
	run(WithCapture(context.Background(), c), "refresh 1")
	if recorded() != "" {
		t.Error("written before its refresh committed")
	}
	c.Commit()
	if recorded() != "refresh 1" {
		t.Errorf("after commit: %q", recorded())
	}
	run(context.Background(), "health check")
	if recorded() != "refresh 1" {
		t.Errorf("a command outside a refresh overwrote it: %q", recorded())
	}
	c2 := &Capture{}
	run(WithCapture(context.Background(), c2), "refresh 2")
	c2.Commit()
	run(WithCapture(context.Background(), c2), "late answer to refresh 2")
	if recorded() != "late answer to refresh 2" {
		t.Errorf("late answer: %q", recorded())
	}
}
