package runx

import (
	"bytes"
	"context"
	"crypto/sha1"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/app"
)

// HTTPGet fetches url with the same conveniences as Run: the global timeout (or the
// context's deadline, if sooner), -v tracing, GPUDX_RECORD recording and GPUDX_FIXTURES
// replay. Fixtures live in "<dir>/http/<name>.txt" (see HTTPFixtureName); a non-200
// status or a connection error is kept next to it in "<name>.txt.meta", so an
// unreachable server replays as unreachable.
//
// A non-200 response returns the body, the status and a nil error; err is only for
// transport failures (refused, timeout, no fixture).
func HTTPGet(ctx context.Context, rawURL string) (body []byte, status int, err error) {
	if dir := os.Getenv("GPUDX_FIXTURES"); dir != "" {
		return httpReplay(dir, rawURL)
	}
	timeout := app.Opts.Timeout
	if timeout <= 0 {
		timeout = 30 * time.Second
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	if app.Opts.Verbose {
		fmt.Fprintf(os.Stderr, "\033[2m$ GET %s\033[0m\n", rawURL)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return nil, 0, err
	}
	req.Header.Set("User-Agent", "gpudx/"+app.Version)
	resp, err := http.DefaultClient.Do(req)
	if err == nil {
		defer resp.Body.Close()
		body, err = io.ReadAll(io.LimitReader(resp.Body, 64<<20))
		status = resp.StatusCode
	}
	if err != nil {
		if ctx.Err() == context.DeadlineExceeded {
			err = fmt.Errorf("GET %s: timed out", redactURL(rawURL))
		} else {
			err = fmt.Errorf("GET %s: %w", redactURL(rawURL), unwrapURLError(err))
		}
	}
	if dir := os.Getenv("GPUDX_RECORD"); dir != "" {
		httpRecord(dir, rawURL, body, status, err)
	}
	return body, status, err
}

// HTTPFixtureName is the fixture file for a URL: a readable, sanitized prefix of
// host+path+query and a hash of the full URL (query strings are long and must stay unique).
func HTTPFixtureName(rawURL string) string {
	s := rawURL
	if u, err := url.Parse(rawURL); err == nil {
		s = u.Host + u.Path
		if u.RawQuery != "" {
			q, _ := url.QueryUnescape(u.RawQuery)
			s += "_" + q
		}
	}
	s = strings.Trim(sanitize(s), "-")
	if len(s) > 96 {
		s = s[:96]
	}
	sum := sha1.Sum([]byte(rawURL))
	return s + "-" + hex.EncodeToString(sum[:])[:12] + ".txt"
}

func httpRecord(dir, rawURL string, body []byte, status int, err error) {
	d := filepath.Join(dir, "http")
	_ = os.MkdirAll(d, 0o755)
	p := filepath.Join(d, HTTPFixtureName(rawURL))
	_ = os.WriteFile(p, body, 0o644)
	if status != http.StatusOK || err != nil {
		meta := fmt.Sprintf("status=%d\nurl=%s\n", status, redactURL(rawURL))
		if err != nil {
			meta += "error=" + err.Error() + "\n"
		}
		_ = os.WriteFile(p+".meta", []byte(meta), 0o644)
	}
}

func httpReplay(dir, rawURL string) ([]byte, int, error) {
	p := filepath.Join(dir, "http", HTTPFixtureName(rawURL))
	if app.Opts.Verbose {
		fmt.Fprintf(os.Stderr, "\033[2m$ GET %s  (fixture %s)\033[0m\n", rawURL, filepath.Base(p))
	}
	b, err := os.ReadFile(p)
	if err != nil {
		return nil, 0, fmt.Errorf("GET %s: no fixture %s: %w", redactURL(rawURL), filepath.Base(p), ErrNotFound)
	}
	status := http.StatusOK
	if m, err := os.ReadFile(p + ".meta"); err == nil {
		var msg string
		for _, line := range strings.Split(string(m), "\n") {
			if v, ok := strings.CutPrefix(line, "status="); ok {
				fmt.Sscanf(v, "%d", &status)
			}
			if v, ok := strings.CutPrefix(line, "error="); ok {
				msg = v
			}
		}
		if msg != "" {
			return b, status, errors.New(msg)
		}
	}
	return b, status, nil
}

// unwrapURLError drops net/http's `Get "url": ` prefix (we print the URL ourselves).
func unwrapURLError(err error) error {
	var ue *url.Error
	if errors.As(err, &ue) {
		return ue.Err
	}
	return err
}

// redactURL hides credentials in a URL (user:password@ and secret-looking query values).
func redactURL(rawURL string) string {
	u, err := url.Parse(rawURL)
	if err != nil {
		return rawURL
	}
	if u.User != nil {
		u.User = url.User("REDACTED")
	}
	q := u.Query()
	changed := false
	for k := range q {
		if secretKey(k) {
			q.Set(k, "REDACTED")
			changed = true
		}
	}
	if changed {
		u.RawQuery = q.Encode()
	}
	return u.String()
}

func secretKey(k string) bool {
	k = strings.ToLower(k)
	for _, s := range []string{"token", "key", "secret", "password", "passwd", "auth"} {
		if strings.Contains(k, s) {
			return true
		}
	}
	return false
}

// RunFiltered is Run for commands whose raw output must never be written to disk, such
// as `ps` (other users' command lines carry tokens and API keys): filter is applied to
// stdout before anything else sees it, and record mode saves only the filtered output,
// which is also what replay mode returns.
func RunFiltered(ctx context.Context, filter func(stdout string) string, name string, args ...string) (Result, error) {
	if dir := os.Getenv("GPUDX_FIXTURES"); dir != "" {
		return replay(dir, name, args)
	}
	if _, err := exec.LookPath(name); err != nil {
		return Result{ExitCode: -1}, fmt.Errorf("%s: %w", name, ErrNotFound)
	}
	timeout := app.Opts.Timeout
	if timeout <= 0 {
		timeout = 30 * time.Second
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, name, args...)
	var out, errb bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &errb
	if app.Opts.Verbose {
		fmt.Fprintf(os.Stderr, "\033[2m$ %s  (output filtered)\033[0m\n", shellJoin(name, args))
	}
	start := time.Now()
	err := cmd.Run()
	res := Result{Stdout: filter(out.String()), Stderr: errb.String(), Duration: time.Since(start)}
	if cmd.ProcessState != nil {
		res.ExitCode = cmd.ProcessState.ExitCode()
	}
	if ctx.Err() == context.DeadlineExceeded {
		err = fmt.Errorf("%s timed out after %s", name, timeout)
	} else if err != nil {
		err = fmt.Errorf("%s: %w (exit %d): %s", name, err, res.ExitCode, firstLine(res.Stderr))
	}
	if dir := os.Getenv("GPUDX_RECORD"); dir != "" {
		record(dir, name, args, res)
	}
	return res, err
}
