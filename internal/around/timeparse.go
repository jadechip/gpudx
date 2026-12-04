package around

import (
	"fmt"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/logs"
)

// Clock is a parsed TIME argument: a clock time, with a date when one was given.
type Clock struct {
	Text    string
	HasDate bool
	T       time.Time // full UTC time when HasDate; otherwise only the clock fields matter
}

var (
	reClock    = regexp.MustCompile(`^(\d{1,2}):(\d\d)(?::(\d\d)(?:\.(\d+))?)?$`)
	reDateTime = regexp.MustCompile(`^(\d{4})-(\d\d)-(\d\d)[ T_](\d{1,2}):(\d\d)(?::(\d\d)(?:\.(\d+))?)?$`)
)

// ParseClock reads TIME: "07:26", "07:26:40", "2026-11-20 07:26", "2026-11-20T07:26:40",
// or RFC3339 with a zone ("2026-11-20T07:26:40Z", "...+07:00"). Times without a zone are
// UTC, the clock the GPU box and its logs use.
func ParseClock(s string) (Clock, error) {
	s = strings.TrimSpace(s)
	c := Clock{Text: s}
	if t, err := time.Parse(time.RFC3339Nano, s); err == nil {
		c.T, c.HasDate = t.UTC(), true
		return c, nil
	}
	if m := reDateTime.FindStringSubmatch(s); m != nil {
		t, err := build(m[1], m[2], m[3], m[4], m[5], m[6], m[7])
		if err != nil {
			return c, err
		}
		c.T, c.HasDate = t, true
		return c, nil
	}
	if m := reClock.FindStringSubmatch(s); m != nil {
		t, err := build("2000", "01", "01", m[1], m[2], m[3], m[4])
		if err != nil {
			return c, err
		}
		c.T = t
		return c, nil
	}
	return c, fmt.Errorf("can't read time %q: use 07:26, 07:26:40, \"2026-11-20 07:26\" or RFC3339 (2026-11-20T07:26:00Z)", s)
}

func build(y, mo, d, h, mi, sec, frac string) (time.Time, error) {
	n := func(s string) int { v, _ := strconv.Atoi(s); return v }
	if n(h) > 23 || n(mi) > 59 || n(sec) > 59 || n(mo) < 1 || n(mo) > 12 || n(d) < 1 || n(d) > 31 {
		return time.Time{}, fmt.Errorf("time out of range: %s-%s-%s %s:%s:%s", y, mo, d, h, mi, sec)
	}
	ns := 0
	if frac != "" {
		f, _ := strconv.ParseFloat("0."+frac, 64)
		ns = int(f * 1e9)
	}
	return time.Date(n(y), time.Month(n(mo)), n(d), n(h), n(mi), n(sec), ns, time.UTC), nil
}

var reFileDate = regexp.MustCompile(`(20\d\d)(\d\d)(\d\d)`)

// runDate is the calendar day a run started on. Logs that only carry month and day (glog
// "W1120") get the current year from the parser; a YYYYMMDD in the file name fixes that.
func runDate(run *logs.Run) (time.Time, bool) {
	if run.Start.IsZero() || run.Start.Year() < 1971 {
		return time.Time{}, false
	}
	d := time.Date(run.Start.Year(), run.Start.Month(), run.Start.Day(), 0, 0, 0, 0, time.UTC)
	if !run.HasDate {
		for _, f := range run.Files {
			if m := reFileDate.FindStringSubmatch(filepath.Base(f)); m != nil {
				y, _ := strconv.Atoi(m[1])
				mo, _ := strconv.Atoi(m[2])
				dd, _ := strconv.Atoi(m[3])
				if time.Month(mo) == d.Month() && dd == d.Day() {
					d = time.Date(y, d.Month(), d.Day(), 0, 0, 0, 0, time.UTC)
				}
			}
		}
	}
	return d, true
}

// Resolve gives a clock time its date: from the run whose span contains it, else the
// latest run's day, else today (UTC; yesterday if that would be in the future). The
// second result says where the date came from.
func (c Clock) Resolve(runs []*logs.Run, now time.Time, window time.Duration) (time.Time, string) {
	if c.HasDate {
		return c.T, ""
	}
	at := func(day time.Time) time.Time {
		return time.Date(day.Year(), day.Month(), day.Day(), c.T.Hour(), c.T.Minute(), c.T.Second(), c.T.Nanosecond(), time.UTC)
	}
	var latest time.Time
	for _, r := range runs {
		day, ok := runDate(r)
		if !ok {
			continue
		}
		if day.After(latest) {
			latest = day
		}
		for _, d := range []time.Time{day, day.AddDate(0, 0, 1)} { // a run may cross midnight
			t := at(d)
			if !t.Before(r.Start.Add(-window)) && !t.After(r.End.Add(window)) {
				return t, "date from the logs"
			}
		}
	}
	if !latest.IsZero() {
		return at(latest), "date from the logs (outside their time range)"
	}
	now = now.UTC()
	t := at(now)
	if t.After(now.Add(time.Minute)) {
		t = t.AddDate(0, 0, -1)
		return t, "yesterday (UTC)"
	}
	return t, "today (UTC)"
}
