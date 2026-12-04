// Package testfx edits copies of recorded fixtures for tests: what a node looked like a
// moment earlier, or with a second job on it.
package testfx

import (
	"math"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// Copy copies a fixture directory into a temporary one the test may edit.
func Copy(t *testing.T, src string) string {
	t.Helper()
	dst := t.TempDir()
	err := filepath.Walk(src, func(p string, info os.FileInfo, err error) error {
		if err != nil {
			return err
		}
		rel, _ := filepath.Rel(src, p)
		if info.IsDir() {
			return os.MkdirAll(filepath.Join(dst, rel), 0o755)
		}
		b, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		return os.WriteFile(filepath.Join(dst, rel), b, 0o644)
	})
	if err != nil {
		t.Fatal(err)
	}
	return dst
}

// Edit rewrites one file of a fixture.
func Edit(t *testing.T, dir, name string, f func(string) string) {
	t.Helper()
	p := filepath.Join(dir, name)
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(f(string(b))), 0o644); err != nil {
		t.Fatal(err)
	}
}

// Read returns one file of a fixture.
func Read(t *testing.T, dir, name string) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(dir, name))
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// Write sets one file of a fixture.
func Write(t *testing.T, dir, name, content string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

// SigstopPIDs are the launcher, tee and ranks of testdata/vast-a100x4/live-sigstop.
var SigstopPIDs = []int{15548, 15549, 15625, 15626, 15627, 15628}

// TwoJobs copies the live-sigstop recording (sigstop: its directory) and adds a second
// copy of its job, every PID +1000 and its own rendezvous: two torchrun jobs on a node.
func TwoJobs(t *testing.T, sigstop string) string {
	t.Helper()
	dir := Copy(t, sigstop)
	files := filepath.Join(dir, "files")
	names, _ := os.ReadDir(files)
	words := map[string]string{}
	for _, p := range SigstopPIDs {
		words[strconv.Itoa(p)] = strconv.Itoa(p + 1000)
	}
	re := regexp.MustCompile(`\b(15548|15549|1562[5-8])\b`)
	pidFile := regexp.MustCompile(`^proc-(15548|15549|1562[5-8])-`)
	for _, n := range names {
		if !pidFile.MatchString(n.Name()) {
			continue
		}
		b, _ := os.ReadFile(filepath.Join(files, n.Name()))
		s := re.ReplaceAllStringFunc(string(b), func(w string) string { return words[w] })
		s = strings.ReplaceAll(s, "MASTER_PORT=49535", "MASTER_PORT=49999")
		s = strings.ReplaceAll(s, "d5644446-da28-4eb3-b7aa-8755fe256298", "second-run")
		name := re.ReplaceAllStringFunc(n.Name(), func(w string) string { return words[w] })
		if err := os.WriteFile(filepath.Join(files, name), []byte(s), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	add := ""
	for _, p := range SigstopPIDs {
		add += strconv.Itoa(p+1000) + "\n"
	}
	Edit(t, files, "proc.dir", func(s string) string { return s + add })
	return dir
}

// NaNs sets every float reachable from v (a pointer) to NaN: nil pointers are allocated,
// empty slices and maps get one element. A test then checks that the result still
// encodes as JSON (encoding/json refuses NaN; gpudx uses it for "unknown").
func NaNs(v any) { nans(reflect.ValueOf(v), map[reflect.Type]bool{}) }

func nans(v reflect.Value, path map[reflect.Type]bool) {
	if path[v.Type()] { // a recursive type: once is enough
		return
	}
	path[v.Type()] = true
	defer delete(path, v.Type())
	switch v.Kind() {
	case reflect.Pointer:
		if v.IsNil() {
			if !v.CanSet() {
				return
			}
			v.Set(reflect.New(v.Type().Elem()))
		}
		nans(v.Elem(), path)
	case reflect.Struct:
		for i := 0; i < v.NumField(); i++ {
			if f := v.Field(i); f.CanSet() {
				nans(f, path)
			}
		}
	case reflect.Slice:
		if v.Len() == 0 && v.CanSet() {
			v.Set(reflect.MakeSlice(v.Type(), 1, 1))
		}
		for i := 0; i < v.Len(); i++ {
			nans(v.Index(i), path)
		}
	case reflect.Map:
		if !v.CanSet() {
			return
		}
		if v.IsNil() {
			v.Set(reflect.MakeMap(v.Type()))
		}
		keys := v.MapKeys()
		if len(keys) == 0 {
			keys = []reflect.Value{reflect.New(v.Type().Key()).Elem()}
		}
		for _, k := range keys {
			e := reflect.New(v.Type().Elem()).Elem()
			if old := v.MapIndex(k); old.IsValid() {
				e.Set(old)
			}
			nans(e, path)
			v.SetMapIndex(k, e)
		}
	case reflect.Float32, reflect.Float64:
		if v.CanSet() {
			v.SetFloat(math.NaN())
		}
	}
}
