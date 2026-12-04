// Package logs turns torchrun / NCCL / PyTorch logs into answers: a searchable,
// rank-aware view of the lines (search), an incident timeline with findings (timeline),
// the rank → node/GPU map (ranks) and the NCCL transports in use (transport).
//
// Library use:
//
//	logs, _ := logs.Read([]string{"job.log"}, nil)   // parse (files, dirs, globs, .gz)
//	inc := logs.Analyze(logs)                       // events, runs, findings
//	for _, run := range inc.Runs { for _, ev := range run.Events { ... } }
package logs

import (
	"bufio"
	"compress/gzip"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"

	"github.com/jadechip/gpudx/internal/runx"
)

// logExts are the file types picked up when a directory is given.
var logExts = map[string]bool{".log": true, ".txt": true, ".out": true, ".err": true, ".gz": true}

// Expand turns files, directories (recursive: *.log *.txt *.out *.err, also .gz) and glob
// patterns into a sorted list of files.
func Expand(paths []string) ([]string, error) {
	var out []string
	seen := map[string]bool{}
	add := func(p string) {
		if !seen[p] {
			seen[p] = true
			out = append(out, p)
		}
	}
	for _, p := range paths {
		matches := []string{p}
		if strings.ContainsAny(p, "*?[") {
			m, err := filepath.Glob(p)
			if err != nil {
				return nil, fmt.Errorf("bad pattern %q: %v", p, err)
			}
			if len(m) == 0 {
				return nil, fmt.Errorf("%s: no files match", p)
			}
			matches = m
		}
		for _, m := range matches {
			st, err := os.Stat(m)
			if err != nil {
				return nil, err
			}
			if !st.IsDir() {
				add(m)
				continue
			}
			var found []string
			_ = filepath.WalkDir(m, func(fp string, de os.DirEntry, err error) error {
				if err != nil {
					return nil
				}
				name := de.Name()
				if de.IsDir() {
					if fp != m && strings.HasPrefix(name, ".") {
						return filepath.SkipDir
					}
					return nil
				}
				ext := strings.ToLower(filepath.Ext(name))
				if ext == ".gz" {
					ext = strings.ToLower(filepath.Ext(strings.TrimSuffix(name, filepath.Ext(name))))
				}
				if logExts[ext] && de.Type().IsRegular() {
					found = append(found, fp)
				}
				return nil
			})
			if len(found) == 0 {
				return nil, fmt.Errorf("%s: no log files (*.log, *.txt, *.out, *.err)", m)
			}
			sort.Strings(found)
			for _, f := range found {
				add(f)
			}
		}
	}
	return out, nil
}

// Read expands paths and parses every file. With no paths, stdin (if not nil) is read as
// a single log named "-". Files are parsed in parallel.
func Read(paths []string, stdin io.Reader) ([]*Log, error) {
	if len(paths) == 0 {
		if stdin == nil {
			return nil, fmt.Errorf("no log files given (pass files, directories or globs, or pipe a log on stdin)")
		}
		l, err := Parse("-", stdin)
		if err != nil {
			return nil, err
		}
		return []*Log{l}, nil
	}
	files, err := Expand(paths)
	if err != nil {
		return nil, err
	}
	names := displayNames(files)
	logs := make([]*Log, len(files))
	errs := make([]error, len(files))
	var wg sync.WaitGroup
	sem := make(chan struct{}, max(2, runtime.NumCPU()))
	for i, f := range files {
		wg.Add(1)
		go func(i int, f string) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			logs[i], errs[i] = ReadFile(f, names[i])
		}(i, f)
	}
	wg.Wait()
	var out []*Log
	for i, l := range logs {
		if errs[i] != nil {
			return nil, errs[i]
		}
		out = append(out, l)
	}
	return out, nil
}

// ReadFile parses one file (transparently gunzipping *.gz). name is used for display.
func ReadFile(path, name string) (*Log, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var r io.Reader = bufio.NewReaderSize(f, 1<<20)
	if strings.HasSuffix(strings.ToLower(path), ".gz") {
		gz, err := gzip.NewReader(r)
		if err != nil {
			return nil, fmt.Errorf("%s: %v", path, err)
		}
		defer gz.Close()
		r = gz
	}
	if name == "" {
		name = filepath.Base(path)
	}
	l, err := Parse(name, r)
	if err != nil {
		return nil, fmt.Errorf("%s: %v", path, err)
	}
	l.Path = path
	l.ModTime = runx.FileModTime(path)
	return l, nil
}

// displayNames uses base names when they are unique, otherwise the paths as given.
func displayNames(files []string) []string {
	count := map[string]int{}
	for _, f := range files {
		count[filepath.Base(f)]++
	}
	out := make([]string, len(files))
	for i, f := range files {
		if count[filepath.Base(f)] == 1 {
			out[i] = filepath.Base(f)
		} else {
			out[i] = f
		}
	}
	return out
}

// StdinPiped reports whether stdin is a pipe or file rather than a terminal.
func StdinPiped() bool {
	st, err := os.Stdin.Stat()
	if err != nil {
		return false
	}
	return st.Mode()&os.ModeCharDevice == 0
}
