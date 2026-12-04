package job

import (
	"encoding/json"
	"fmt"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/runx"
)

// ErrorFiles is where torchrun's error handler writes a failing rank's exception
// (TORCHELASTIC_ERROR_FILE = <run>/attempt_N/<local rank>/error.json), and the files this
// run's attempts have written so far.
type ErrorFiles struct {
	Run     string `json:"run"`     // torchrun's run directory
	Attempt string `json:"attempt"` // this attempt's directory: Run/attempt_N
	// Written are the error files present, relative to Run ("attempt_0/1/error.json"),
	// every attempt, oldest first.
	Written []ErrorFile `json:"written,omitempty"`
	// Ranks are this attempt's ranks (global rank numbers) whose error file is written.
	Ranks map[int]bool `json:"ranks_written,omitempty"`
}

// ErrorFile is one error.json torchrun wrote.
type ErrorFile struct {
	Path    string    `json:"path"` // relative to the run directory
	Size    int64     `json:"size_bytes"`
	ModTime time.Time `json:"modified,omitzero"`
	Message string    `json:"message,omitempty"` // the exception's first line
}

// ReadErrorFiles finds a job's torchrun error files through runx, so that recordings
// (GPUDX_RECORD) keep them and replays show them. Nil when no rank has
// TORCHELASTIC_ERROR_FILE (not torchrun, or no error handler).
func ReadErrorFiles(j *Job) *ErrorFiles {
	if j == nil {
		return nil
	}
	var ef string
	for _, r := range j.Ranks {
		if p := r.Env["TORCHELASTIC_ERROR_FILE"]; p != "" {
			ef = p
			break
		}
	}
	if ef == "" {
		return nil
	}
	e := &ErrorFiles{Attempt: filepath.Dir(filepath.Dir(ef))}
	e.Run = filepath.Dir(e.Attempt)
	attempts, err := runx.ProcReadDir(e.Run)
	if err == nil {
		var keep []string
		for _, a := range attempts {
			if strings.HasPrefix(a, "attempt_") {
				keep = append(keep, a)
			}
		}
		sort.Slice(keep, func(x, y int) bool { return attemptNum(keep[x]) < attemptNum(keep[y]) })
		runx.ProcRecordDir(e.Run, keep)
		for _, a := range keep {
			dir := filepath.Join(e.Run, a)
			ranks, _ := runx.ProcReadDir(dir)
			sort.Slice(ranks, func(x, y int) bool { return numOr(ranks[x]) < numOr(ranks[y]) })
			runx.ProcRecordDir(dir, ranks)
			for _, lr := range ranks {
				p := filepath.Join(dir, lr, "error.json")
				size, mt, err := runx.ProcStat(p)
				if err != nil {
					continue
				}
				runx.ProcRecordStat(p, size, mt)
				f := ErrorFile{Path: filepath.Join(a, lr, "error.json"), Size: size, ModTime: mt}
				if b, err := runx.ProcReadTail(p, 256<<10); err == nil {
					f.Message = errorMessage(b)
					// Keep only the message: the call stack can be long and holds local paths.
					runx.ProcRecord(p, []byte(fmt.Sprintf("{\"message\": {\"message\": %q}}\n", f.Message)))
				}
				e.Written = append(e.Written, f)
			}
		}
	}
	for _, r := range j.Ranks {
		p := r.Env["TORCHELASTIC_ERROR_FILE"]
		if p == "" {
			continue
		}
		rel, err := filepath.Rel(e.Run, p)
		if err != nil {
			continue
		}
		for _, f := range e.Written {
			if f.Path == rel {
				if e.Ranks == nil {
					e.Ranks = map[int]bool{}
				}
				e.Ranks[r.Rank] = true
			}
		}
	}
	return e
}

// Pattern is this attempt's error files for the given local ranks:
// "<run>/attempt_1/{0-3}/error.json".
func (e *ErrorFiles) Pattern(locals string) string {
	return fmt.Sprintf("%s/{%s}/error.json", e.Attempt, locals)
}

func attemptNum(name string) int { return numOr(strings.TrimPrefix(name, "attempt_")) }

func numOr(s string) int {
	n, err := strconv.Atoi(s)
	if err != nil {
		return 1 << 30
	}
	return n
}

// errorMessage is the first line of the exception in torchrun's error.json
// ({"message": {"message": "RuntimeError: …", "extraInfo": {…}}}, or a plain string).
func errorMessage(b []byte) string {
	var v struct {
		Message json.RawMessage `json:"message"`
	}
	if json.Unmarshal(b, &v) != nil {
		return ""
	}
	var msg string
	var inner struct {
		Message string `json:"message"`
	}
	if json.Unmarshal(v.Message, &inner) == nil && inner.Message != "" {
		msg = inner.Message
	} else {
		_ = json.Unmarshal(v.Message, &msg)
	}
	msg = strings.TrimSpace(msg)
	if i := strings.IndexByte(msg, '\n'); i >= 0 {
		msg = msg[:i]
	}
	return trunc(msg, 300)
}
