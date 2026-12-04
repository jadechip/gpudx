package fr

import (
	"fmt"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/ui"
)

// Report is the analysis of a Dump: one PGReport per process group plus headline findings.
type Report struct {
	Version   string      `json:"fr_version,omitempty"`
	CommLib   string      `json:"nccl_version,omitempty"`
	DumpRanks []int       `json:"dump_ranks"`
	Warnings  []string    `json:"warnings,omitempty"`
	Findings  []Finding   `json:"findings"`
	PGs       []*PGReport `json:"process_groups"`
}

// Finding is one conclusion: Text is the headline, Detail explains why, Hint is what to do.
type Finding struct {
	Level    ui.Level `json:"-"`
	Severity string   `json:"severity"`
	PG       string   `json:"pg,omitempty"`
	Text     string   `json:"text"`
	Detail   string   `json:"detail,omitempty"`
	Hint     string   `json:"hint,omitempty"`
}

// PGReport is the analysis of one process group.
type PGReport struct {
	Name       string      `json:"name"`
	Desc       string      `json:"desc,omitempty"`
	Members    []int       `json:"members"`
	NoDump     []int       `json:"no_dump,omitempty"`
	Progress   []*Progress `json:"progress"`
	Classes    []*Class    `json:"classes"`
	Culprit    *Culprit    `json:"culprit,omitempty"`
	Stuck      *Stuck      `json:"stuck,omitempty"`
	Desync     *Desync     `json:"desync,omitempty"` // a mismatched collective that is the root cause
	Mismatches []*Mismatch `json:"mismatches,omitempty"`
	InSync     bool        `json:"in_sync"`
	MinSeq     int64       `json:"min_seq"` // oldest collective still in any ring buffer
	MaxSeq     int64       `json:"max_seq"` // newest enqueued collective on any rank

	byRank map[int]*Progress
}

// Label is "0 default_pg".
func (p *PGReport) Label() string { return PG{Name: p.Name, Desc: p.Desc}.Label() }

// Progress is how far one rank got in one process group.
type Progress struct {
	Rank          int       `json:"rank"`
	NoDump        bool      `json:"no_dump,omitempty"`
	LastEnqueued  int64     `json:"last_enqueued"`
	LastStarted   int64     `json:"last_started"`
	LastCompleted int64     `json:"last_completed"`
	LastDoneAt    time.Time `json:"last_completed_at,omitzero"`
	Pending       []Op      `json:"pending,omitempty"` // enqueued but not completed, oldest first
	PendingP2P    []Op      `json:"pending_p2p,omitempty"`

	bySeq map[int64]*Entry
}

// InFlight is the first pending op that has started (nil if none).
func (p *Progress) InFlight() *Op {
	for i := range p.Pending {
		if p.Pending[i].State == "started" {
			return &p.Pending[i]
		}
	}
	return nil
}

// Queued counts pending ops that have not started.
func (p *Progress) Queued() int {
	n := 0
	for _, o := range p.Pending {
		if o.State != "started" {
			n++
		}
	}
	return n
}

// Op is a compact description of one recorded collective.
type Op struct {
	Seq     int64     `json:"seq"`
	Name    string    `json:"op"`
	Numel   int64     `json:"numel"`
	Dtype   string    `json:"dtype,omitempty"`
	Sizes   [][]int64 `json:"input_sizes,omitempty"`
	State   string    `json:"state,omitempty"`
	Created time.Time `json:"created,omitzero"`
}

func opOf(e *Entry) Op {
	return Op{Seq: e.Seq, Name: e.Op, Numel: e.Numel(), Dtype: e.Dtype(), Sizes: e.InSizes, State: e.State, Created: e.CreatedAt()}
}

// Bytes is the payload size of the op's input (0 if the dtype is unknown).
func (o Op) Bytes() float64 { return float64(o.Numel) * float64(dtypeSize(o.Dtype)) }

// Class is a set of ranks with an identical progress signature.
type Class struct {
	ID            string `json:"id"`
	Ranks         []int  `json:"ranks"`
	Role          string `json:"role"` // culprit | victim | behind | ok | no-dump
	NoDump        bool   `json:"no_dump,omitempty"`
	LastCompleted int64  `json:"last_completed"`
	LastEnqueued  int64  `json:"last_enqueued"`
	InFlight      *Op    `json:"in_flight,omitempty"`
	Queued        int    `json:"queued"`
	Next          *Op    `json:"next,omitempty"` // first pending op
}

// Culprit is the first collective that some ranks never joined.
type Culprit struct {
	Op
	Missing      []int      `json:"missing_ranks"`
	Lag          []LagGroup `json:"lag_groups"`
	Joined       []int      `json:"joined_ranks"`
	Started      []int      `json:"started_ranks,omitempty"`
	Scheduled    []int      `json:"scheduled_ranks,omitempty"`
	Behind       []int      `json:"behind_ranks,omitempty"` // joined, but enqueued less than the leaders
	QueuedBehind []Op       `json:"queued_behind,omitempty"`
	WaitingSince time.Time  `json:"waiting_since,omitzero"`
	LastProgress time.Time  `json:"missing_last_progress,omitzero"`
}

// LagGroup is a set of missing ranks that stopped at the same point.
type LagGroup struct {
	Ranks         []int     `json:"ranks"`
	LastEnqueued  int64     `json:"last_enqueued"`
	LastCompleted int64     `json:"last_completed"`
	StuckIn       *Op       `json:"stuck_in,omitempty"` // a collective they started but never finished
	LastDoneAt    time.Time `json:"last_completed_at,omitzero"`
}

// Stuck means every rank joined a collective but it never completed (mismatch, fabric, GPU).
type Stuck struct {
	Op
	Completed []int `json:"completed_ranks,omitempty"`
	Running   []int `json:"running_ranks"`
}

// Mismatch is a collective whose op/sizes/dtypes differ across ranks: a desync bug.
type Mismatch struct {
	Seq      int64     `json:"seq"`
	Variants []Variant `json:"variants"`
}

// Desync is a mismatched collective that explains the hang: the first sequence number
// at which ranks disagree on what the collective is, and that not every rank got past.
// The ranks with the minority signature are the culprits (they called something the
// others did not); everyone after that point waits forever. Later disagreements and
// "rank X never joined #N" are consequences: the culprit's sequence numbers are shifted.
type Desync struct {
	Seq       int64 `json:"seq"`
	Culprits  []int `json:"culprit_ranks,omitempty"` // minority signature (empty when ambiguous)
	Others    []int `json:"majority_ranks,omitempty"`
	Suspects  []int `json:"suspect_ranks,omitempty"` // when no majority exists (e.g. 2 ranks): all sides
	Ambiguous bool  `json:"ambiguous,omitempty"`
	Odd       Op    `json:"culprit_op"`  // what the culprits called at Seq
	Majority  Op    `json:"majority_op"` // what the others called at Seq
	// Shift is +1 when the culprits issued one extra collective (their later ops match
	// the others' ops one position earlier), -1 when they skipped one, 0 if unknown.
	Shift       int      `json:"shift,omitempty"`
	Later       []int64  `json:"later_mismatches,omitempty"` // later seqs that differ too (consequences)
	Consequence *Culprit `json:"consequence,omitempty"`      // "never joined #N" caused by the shift
}

// Variant is one flavour of a mismatched collective and the ranks that issued it.
type Variant struct {
	Ranks []int `json:"ranks"`
	Op
}

// Analyze computes per-process-group progress, rank classes, culprits, victims and
// mismatches. It never fails: odd input simply produces fewer conclusions.
func Analyze(d *Dump) *Report {
	rep := &Report{Warnings: d.Warnings}
	pgs := map[string]*PG{}
	var pgOrder []string
	addPG := func(name, desc string, ranks []int) {
		p, ok := pgs[name]
		if !ok {
			p = &PG{Name: name, Desc: desc}
			pgs[name] = p
			pgOrder = append(pgOrder, name)
		}
		if p.Desc == "" {
			p.Desc = desc
		}
		p.Ranks = unionInts(p.Ranks, ranks)
	}
	ranks := sortedKeys(d.Ranks)
	rep.DumpRanks = ranks
	for _, r := range ranks {
		rd := d.Ranks[r]
		if rep.Version == "" {
			rep.Version = rd.Version
		}
		if rep.CommLib == "" {
			rep.CommLib = rd.CommLib
		}
		for _, k := range sortedStrKeys(rd.PGs) {
			pg := rd.PGs[k]
			addPG(k, pg.Desc, pg.Ranks)
		}
		for name := range rd.Status {
			addPG(name, "", nil)
		}
		for i := range rd.Entries {
			e := &rd.Entries[i]
			if e.PGName != "" {
				if _, ok := pgs[e.PGName]; !ok {
					addPG(e.PGName, e.PGDesc, nil)
				}
			}
		}
	}
	sort.SliceStable(pgOrder, func(i, j int) bool { return pgLess(pgOrder[i], pgOrder[j]) })
	for _, name := range pgOrder {
		pr := analyzePG(d, *pgs[name])
		if pr == nil {
			continue
		}
		rep.PGs = append(rep.PGs, pr)
	}
	rep.Findings = findings(rep)
	return rep
}

func pgLess(a, b string) bool {
	ai, errA := strconv.Atoi(a)
	bi, errB := strconv.Atoi(b)
	if errA == nil && errB == nil {
		return ai < bi
	}
	if (errA == nil) != (errB == nil) {
		return errA == nil
	}
	return a < b
}

func analyzePG(d *Dump, pg PG) *PGReport {
	pr := &PGReport{Name: pg.Name, Desc: pg.Desc, byRank: map[int]*Progress{}, MinSeq: -1, MaxSeq: -1}
	members := pg.Ranks
	if len(members) == 0 {
		for r, rd := range d.Ranks {
			if _, ok := rd.PGs[pg.Name]; ok {
				members = append(members, r)
				continue
			}
			for i := range rd.Entries {
				if rd.Entries[i].PGName == pg.Name {
					members = append(members, r)
					break
				}
			}
		}
	}
	// The trailing digits of the file name are global ranks; also include any dump
	// that has data for this group even if pg_config did not list it.
	for r, rd := range d.Ranks {
		if _, ok := rd.Status[pg.Name]; ok {
			members = unionInts(members, []int{r})
		}
	}
	sort.Ints(members)
	pr.Members = members
	if len(members) == 0 {
		return nil
	}
	for _, r := range members {
		rd := d.Ranks[r]
		if rd == nil {
			pr.NoDump = append(pr.NoDump, r)
			p := &Progress{Rank: r, NoDump: true, LastEnqueued: -1, LastStarted: -1, LastCompleted: -1}
			pr.Progress = append(pr.Progress, p)
			pr.byRank[r] = p
			continue
		}
		p := progressOf(rd, pg.Name)
		pr.Progress = append(pr.Progress, p)
		pr.byRank[r] = p
	}

	var have []*Progress
	for _, p := range pr.Progress {
		if !p.NoDump {
			have = append(have, p)
		}
	}
	if len(have) == 0 {
		pr.Classes = classify(pr)
		return pr
	}
	minEnq, maxEnq := have[0].LastEnqueued, have[0].LastEnqueued
	for _, p := range have {
		minEnq = min(minEnq, p.LastEnqueued)
		maxEnq = max(maxEnq, p.LastEnqueued)
		for s := range p.bySeq {
			if pr.MinSeq < 0 || s < pr.MinSeq {
				pr.MinSeq = s
			}
		}
	}
	pr.MaxSeq = maxEnq
	pr.Mismatches = findMismatches(have)

	switch {
	case minEnq < maxEnq:
		pr.Culprit = findCulprit(have, minEnq+1, maxEnq)
	default:
		var done, running []int
		for _, p := range have {
			if p.LastCompleted >= maxEnq {
				done = append(done, p.Rank)
			} else {
				running = append(running, p.Rank)
			}
		}
		if len(running) == 0 {
			pr.InSync = true
		} else {
			// Everyone joined the newest collective; find the oldest one not done everywhere.
			minComp := have[0].LastCompleted
			for _, p := range have {
				minComp = min(minComp, p.LastCompleted)
			}
			st := &Stuck{Op: Op{Seq: minComp + 1}}
			done, running = nil, nil
			for _, p := range have {
				if p.LastCompleted >= st.Seq {
					done = append(done, p.Rank)
				} else {
					running = append(running, p.Rank)
				}
				if e := p.bySeq[st.Seq]; e != nil && st.Name == "" {
					st.Op = opOf(e)
				}
			}
			st.Completed, st.Running = done, running
			pr.Stuck = st
		}
	}
	if d := findDesync(have, pr.Mismatches); d != nil {
		pr.Desync = d
		if pr.Culprit != nil {
			// "ranks X never joined #N" is what the shifted sequence looks like from the
			// other side: a consequence of the desync, not a second culprit.
			d.Consequence, pr.Culprit = pr.Culprit, nil
		}
	}
	pr.Classes = classify(pr)
	return pr
}

// findDesync picks the mismatch that explains the hang: the first one not every rank
// completed (an earlier mismatch that completed everywhere was harmless for progress).
// The minority signature at that seq is the culprit; with no majority (two ranks, or a
// tie) it is ambiguous.
func findDesync(have []*Progress, ms []*Mismatch) *Desync {
	if len(ms) == 0 || len(have) < 2 {
		return nil
	}
	minComp := have[0].LastCompleted
	byRank := map[int]*Progress{}
	for _, p := range have {
		minComp = min(minComp, p.LastCompleted)
		byRank[p.Rank] = p
	}
	var root *Mismatch
	for _, m := range ms {
		if m.Seq > minComp {
			root = m
			break
		}
	}
	if root == nil {
		return nil
	}
	d := &Desync{Seq: root.Seq, Majority: root.Variants[0].Op}
	if len(root.Variants) > 1 && len(root.Variants[1].Ranks) == len(root.Variants[0].Ranks) {
		d.Ambiguous = true
		for _, v := range root.Variants {
			d.Suspects = append(d.Suspects, v.Ranks...)
		}
		sort.Ints(d.Suspects)
		d.Odd = root.Variants[1].Op
	} else {
		d.Others = append([]int(nil), root.Variants[0].Ranks...)
		for _, v := range root.Variants[1:] {
			d.Culprits = append(d.Culprits, v.Ranks...)
		}
		sort.Ints(d.Culprits)
		d.Odd = root.Variants[1].Op
	}
	for _, m := range ms {
		if m.Seq > root.Seq {
			d.Later = append(d.Later, m.Seq)
		}
	}
	if len(root.Variants) == 2 {
		a, b := byRank[root.Variants[1].Ranks[0]], byRank[root.Variants[0].Ranks[0]]
		d.Shift = shiftOf(a, b, root.Seq)
	}
	return d
}

// shiftOf compares two ranks' collectives after seq: +1 when a's op at s matches b's at
// s-1 everywhere (a issued one extra collective), -1 when a's at s-1 matches b's at s (a
// skipped one), 0 when neither holds or there is nothing to compare.
func shiftOf(a, b *Progress, seq int64) int {
	if a == nil || b == nil {
		return 0
	}
	try := func(k int64) bool {
		n := 0
		for s := seq + 1; s <= max(a.LastEnqueued, b.LastEnqueued)+1; s++ {
			ea, eb := a.bySeq[s], b.bySeq[s-k]
			if k < 0 {
				ea, eb = a.bySeq[s+k], b.bySeq[s]
			}
			if ea == nil || eb == nil {
				continue
			}
			if sigOf(ea, true) != sigOf(eb, true) {
				return false
			}
			n++
		}
		return n > 0
	}
	switch {
	case try(1):
		return 1
	case try(-1):
		return -1
	}
	return 0
}

func progressOf(rd *RankDump, pgName string) *Progress {
	p := &Progress{Rank: rd.Rank, LastEnqueued: -1, LastStarted: -1, LastCompleted: -1, bySeq: map[int64]*Entry{}}
	if st, ok := rd.Status[pgName]; ok {
		p.LastEnqueued, p.LastStarted, p.LastCompleted = st.LastEnqueued, st.LastStarted, st.LastCompleted
	}
	var p2p []*Entry
	for i := range rd.Entries {
		e := &rd.Entries[i]
		if e.PGName != pgName {
			continue
		}
		if e.IsP2P {
			if e.State != "completed" {
				p2p = append(p2p, e)
			}
			continue
		}
		if e.Seq < 0 {
			continue
		}
		// Keep the newest record for a seq (coalesced ops can repeat it).
		if prev, ok := p.bySeq[e.Seq]; !ok || prev.RecordID < e.RecordID {
			p.bySeq[e.Seq] = e
		}
		p.LastEnqueued = max(p.LastEnqueued, e.Seq)
		switch e.State {
		case "completed":
			p.LastCompleted = max(p.LastCompleted, e.Seq)
			p.LastStarted = max(p.LastStarted, e.Seq)
		case "started":
			p.LastStarted = max(p.LastStarted, e.Seq)
		}
	}
	for _, s := range sortedSeqs(p.bySeq) {
		e := p.bySeq[s]
		if s == p.LastCompleted {
			if e.Completed > 0 {
				p.LastDoneAt = nsTime(e.Completed)
			} else {
				p.LastDoneAt = e.CreatedAt()
			}
		}
		if s > p.LastCompleted && e.State != "completed" {
			p.Pending = append(p.Pending, opOf(e))
		}
	}
	for _, e := range p2p {
		p.PendingP2P = append(p.PendingP2P, opOf(e))
	}
	return p
}

func findCulprit(have []*Progress, seq, maxEnq int64) *Culprit {
	c := &Culprit{Op: Op{Seq: seq}}
	type lagKey struct {
		enq, comp, stuck int64
	}
	lag := map[lagKey]*LagGroup{}
	var lagOrder []lagKey
	votes := map[string]int{}
	sample := map[string]*Entry{}
	bestKey := ""
	var leader *Progress
	for _, p := range have {
		if p.LastEnqueued < seq {
			c.Missing = append(c.Missing, p.Rank)
			k := lagKey{p.LastEnqueued, p.LastCompleted, -1}
			var stuck *Op
			if in := p.InFlight(); in != nil {
				k.stuck = in.Seq
				o := *in
				stuck = &o
			} else if len(p.Pending) > 0 {
				k.stuck = p.Pending[0].Seq
				o := p.Pending[0]
				stuck = &o
			}
			g, ok := lag[k]
			if !ok {
				g = &LagGroup{LastEnqueued: p.LastEnqueued, LastCompleted: p.LastCompleted, StuckIn: stuck}
				lag[k] = g
				lagOrder = append(lagOrder, k)
			}
			g.Ranks = append(g.Ranks, p.Rank)
			if p.LastDoneAt.After(g.LastDoneAt) {
				g.LastDoneAt = p.LastDoneAt
			}
			if p.LastDoneAt.After(c.LastProgress) {
				c.LastProgress = p.LastDoneAt
			}
			continue
		}
		c.Joined = append(c.Joined, p.Rank)
		if p.LastEnqueued < maxEnq {
			c.Behind = append(c.Behind, p.Rank)
		}
		if e := p.bySeq[seq]; e != nil {
			switch e.State {
			case "started", "completed":
				c.Started = append(c.Started, p.Rank)
			default:
				c.Scheduled = append(c.Scheduled, p.Rank)
			}
			k := sigOf(e, true)
			votes[k]++
			if _, ok := sample[k]; !ok {
				sample[k] = e
			}
			if bestKey == "" || votes[k] > votes[bestKey] {
				bestKey = k
			}
			if t := e.CreatedAt(); !t.IsZero() && (c.WaitingSince.IsZero() || t.Before(c.WaitingSince)) {
				c.WaitingSince = t
			}
		}
		if leader == nil || p.LastEnqueued > leader.LastEnqueued {
			leader = p
		}
	}
	if e := sample[bestKey]; e != nil {
		c.Op = opOf(e)
		c.State = ""
		c.Created = time.Time{}
	} else {
		c.Name = "?"
	}
	if leader != nil {
		for _, o := range leader.Pending {
			if o.Seq > seq {
				c.QueuedBehind = append(c.QueuedBehind, o)
			}
		}
	}
	sort.Slice(lagOrder, func(i, j int) bool {
		a, b := lagOrder[i], lagOrder[j]
		if a.enq != b.enq {
			return a.enq < b.enq
		}
		return a.comp < b.comp
	})
	for _, k := range lagOrder {
		c.Lag = append(c.Lag, *lag[k])
	}
	return c
}

// sigOf is the cross-rank identity of a collective: op, dtype and (for ops where all
// ranks pass equal shapes) input sizes.
func sigOf(e *Entry, withSizes bool) string {
	if !withSizes || !sizesMustMatch(e.Op) {
		return e.Op + "|" + e.Dtype()
	}
	return e.Op + "|" + e.Dtype() + "|" + fmt.Sprint(e.InSizes)
}

func sizesMustMatch(op string) bool {
	op = strings.ToLower(op)
	for _, s := range []string{"all_to_all", "alltoall", "coalesced", "gather", "scatter", "send", "recv"} {
		if strings.Contains(op, s) && !strings.Contains(op, "all_gather") && !strings.Contains(op, "reduce_scatter") {
			return false
		}
	}
	return !strings.Contains(op, "coalesced")
}

func findMismatches(have []*Progress) []*Mismatch {
	if len(have) < 2 {
		return nil
	}
	seqs := map[int64]bool{}
	for _, p := range have {
		for s := range p.bySeq {
			seqs[s] = true
		}
	}
	var out []*Mismatch
	for _, s := range sortedSeqs(seqs) {
		groups := map[string]*Variant{}
		var order []string
		for _, p := range have {
			e := p.bySeq[s]
			if e == nil {
				continue
			}
			k := sigOf(e, true)
			v, ok := groups[k]
			if !ok {
				o := opOf(e)
				o.State, o.Created = "", time.Time{}
				v = &Variant{Op: o}
				groups[k] = v
				order = append(order, k)
			}
			v.Ranks = append(v.Ranks, p.Rank)
		}
		if len(groups) < 2 {
			continue
		}
		m := &Mismatch{Seq: s}
		for _, k := range order {
			m.Variants = append(m.Variants, *groups[k])
		}
		sort.SliceStable(m.Variants, func(i, j int) bool { return len(m.Variants[i].Ranks) > len(m.Variants[j].Ranks) })
		out = append(out, m)
		if len(out) >= 50 {
			break
		}
	}
	return out
}

func classify(pr *PGReport) []*Class {
	type key struct {
		noDump     bool
		enq, comp  int64
		inflight   int64
		queued     int
		next       string
		p2pPending int
	}
	missing := map[int]bool{}
	behind := map[int]bool{}
	if pr.Culprit != nil {
		for _, r := range pr.Culprit.Missing {
			missing[r] = true
		}
		for _, r := range pr.Culprit.Behind {
			behind[r] = true
		}
	}
	suspect := map[int]bool{}
	if d := pr.Desync; d != nil {
		for _, r := range d.Culprits {
			missing[r] = true
		}
		for _, r := range d.Suspects {
			suspect[r] = true
		}
	}
	running := map[int]bool{}
	if pr.Stuck != nil {
		for _, r := range pr.Stuck.Running {
			running[r] = true
		}
	}
	classes := map[key]*Class{}
	var order []key
	for _, p := range pr.Progress {
		k := key{noDump: p.NoDump, enq: p.LastEnqueued, comp: p.LastCompleted, inflight: -1, queued: p.Queued(), p2pPending: len(p.PendingP2P)}
		var in *Op
		if f := p.InFlight(); f != nil {
			k.inflight = f.Seq
			o := *f
			in = &o
		}
		var next *Op
		if len(p.Pending) > 0 {
			o := p.Pending[0]
			next = &o
			k.next = o.Name + fmt.Sprint(o.Numel)
		}
		c, ok := classes[k]
		if !ok {
			c = &Class{NoDump: p.NoDump, LastCompleted: p.LastCompleted, LastEnqueued: p.LastEnqueued, InFlight: in, Queued: k.queued, Next: next}
			switch {
			case p.NoDump:
				c.Role = "no-dump"
			case missing[p.Rank]:
				c.Role = "culprit"
			case suspect[p.Rank]:
				c.Role = "suspect"
			case behind[p.Rank]:
				c.Role = "behind"
			case pr.Culprit != nil, pr.Desync != nil && !pr.Desync.Ambiguous:
				c.Role = "victim"
			case running[p.Rank]:
				c.Role = "stuck"
			case pr.Stuck != nil:
				c.Role = "waiting"
			case len(p.PendingP2P) > 0:
				c.Role = "p2p"
			default:
				c.Role = "ok"
			}
			classes[k] = c
			order = append(order, k)
		}
		c.Ranks = append(c.Ranks, p.Rank)
	}
	out := make([]*Class, 0, len(order))
	for _, k := range order {
		out = append(out, classes[k])
	}
	sort.SliceStable(out, func(i, j int) bool {
		a, b := out[i], out[j]
		if a.NoDump != b.NoDump {
			return a.NoDump
		}
		if (a.Role == "culprit") != (b.Role == "culprit") {
			return a.Role == "culprit"
		}
		if a.LastEnqueued != b.LastEnqueued {
			return a.LastEnqueued < b.LastEnqueued
		}
		if a.LastCompleted != b.LastCompleted {
			return a.LastCompleted < b.LastCompleted
		}
		return len(a.Ranks) < len(b.Ranks)
	})
	for i, c := range out {
		c.ID = classID(i)
	}
	return out
}

func classID(i int) string {
	s := ""
	for {
		s = string(rune('A'+i%26)) + s
		i = i/26 - 1
		if i < 0 {
			return s
		}
	}
}

// --- findings ---

func findings(rep *Report) []Finding {
	var out []Finding
	add := func(l ui.Level, pg, text, detail, hint string) {
		out = append(out, Finding{Level: l, Severity: l.String(), PG: pg, Text: text, Detail: detail, Hint: hint})
	}
	multiPG := len(rep.PGs) > 1
	for _, pr := range rep.PGs {
		where := "pg " + pr.Label()
		if c := pr.Culprit; c != nil {
			who := rankWord(c.Missing)
			verb := "never joined"
			text := fmt.Sprintf("%s %s collective #%d %s (%s, %s)", who, verb, c.Seq, c.Name, sizeText(c.Op), where)
			var det []string
			for _, g := range c.Lag {
				s := fmt.Sprintf("%s: last completed #%d", rankWord(g.Ranks), g.LastCompleted)
				if !g.LastDoneAt.IsZero() {
					s += " at " + clock(g.LastDoneAt)
				}
				if g.StuckIn != nil {
					s += fmt.Sprintf("; stuck inside #%d %s (%s)", g.StuckIn.Seq, g.StuckIn.Name, g.StuckIn.State)
				} else {
					s += "; nothing pending, so it is stuck outside NCCL (data loading, host code, a deadlock, or a dead process)"
				}
				det = append(det, s)
			}
			add(ui.Bad, pr.Name, "Culprit: "+text, strings.Join(det, "\n"),
				fmt.Sprintf("look at what %s was doing: its stack (py-spy dump --pid PID) and last log lines (gpudx logs search --rank %d -p errors LOGS)", rankWord(c.Missing), c.Missing[0]))
			vt := fmt.Sprintf("Victims: %s", rankWord(c.Joined))
			are := "are"
			if len(c.Joined) == 1 {
				are = "is"
			}
			switch {
			case len(c.Started) > 0 && len(c.Scheduled) == 0:
				vt += fmt.Sprintf(" started #%d and %s waiting for the culprit", c.Seq, are)
			case len(c.Started) > 0:
				vt += fmt.Sprintf(" entered #%d (%s started, %s scheduled) and %s waiting", c.Seq, ui.Ranks(c.Started), ui.Ranks(c.Scheduled), are)
			default:
				vt += fmt.Sprintf(" enqueued #%d and %s waiting", c.Seq, are)
			}
			if !c.WaitingSince.IsZero() {
				vt += " since " + clock(c.WaitingSince)
			}
			var vd []string
			if len(c.QueuedBehind) > 0 {
				vd = append(vd, "queued behind it: "+opList(c.QueuedBehind, 4))
				if len(c.QueuedBehind) > 0 && allSameName(append([]Op{c.Op}, c.QueuedBehind...)) && strings.Contains(c.Name, "all_reduce") {
					vd = append(vd, "several all_reduce buckets in flight: DDP gradient sync during backward()")
				}
			}
			if len(c.Behind) > 0 {
				who := "they are blocked behind the same hang, not culprits"
				if len(c.Behind) == 1 {
					who = "it is blocked behind the same hang, not a culprit"
				}
				vd = append(vd, fmt.Sprintf("%s joined #%d but enqueued fewer ops than the others: %s", rankWord(c.Behind), c.Seq, who))
			}
			vd = append(vd, "victims are the ranks that time out and get blamed (NCCL watchdog, torchrun Root Cause)")
			add(ui.Warn, pr.Name, vt, strings.Join(vd, "\n"), "")
		}
		stuckExplained := false
		if d := pr.Desync; d != nil {
			stuckExplained = pr.Stuck != nil && (pr.Stuck.Seq == d.Seq || containsInt64(d.Later, pr.Stuck.Seq))
			text, detail, hint := desyncText(pr, d, where)
			add(ui.Bad, pr.Name, text, detail, hint)
			if !d.Ambiguous {
				add(ui.Warn, pr.Name, desyncVictims(pr, d), "victims are the ranks that time out and get blamed (NCCL watchdog, torchrun Root Cause)", "")
			}
		}
		harmless := 0
		for _, m := range pr.Mismatches {
			if pr.Desync != nil && (m.Seq == pr.Desync.Seq || containsInt64(pr.Desync.Later, m.Seq)) {
				continue
			}
			if harmless++; harmless > 3 {
				continue
			}
			odd := m.Variants[len(m.Variants)-1]
			add(ui.Warn, pr.Name, fmt.Sprintf("Collective #%d differed across ranks but completed: %s called %s; the others %s (%s)", m.Seq, rankWord(odd.Ranks), opDesc(odd.Op, m.Variants[0].Op), opDesc(m.Variants[0].Op, odd.Op), where),
				"it did not stop progress, but mismatched sizes can silently corrupt results", "")
		}
		if harmless > 3 {
			add(ui.Warn, pr.Name, fmt.Sprintf("… and %d more mismatched collectives in %s", harmless-3, where), "", "")
		}
		if st := pr.Stuck; st != nil && !stuckExplained {
			switch {
			case len(pr.NoDump) > 0:
				add(ui.Bad, pr.Name, fmt.Sprintf("Likely culprit: %s wrote no dump while %s are all waiting in #%d %s (%s, %s)", rankWord(pr.NoDump), rankWord(st.Running), st.Seq, st.Name, sizeText(st.Op), where),
					"every rank that dumped is inside the collective, so the missing piece is a rank that could not dump: it crashed, was OOM-killed, or hangs hard (e.g. in a CUDA call)",
					fmt.Sprintf("check that rank's log and exit status: gpudx logs search --rank %d -p errors -p oom LOGS", pr.NoDump[0]))
			default:
				text := fmt.Sprintf("All ranks joined #%d %s (%s, %s) but it never completed on %s", st.Seq, st.Name, sizeText(st.Op), where, rankWord(st.Running))
				detail := "every rank is inside the collective and the arguments match, so nobody is missing: suspect the fabric (link, NIC, switch) or a stuck GPU"
				add(ui.Bad, pr.Name, text, detail, "check the fabric and GPUs: gpudx nvlink, gpudx xid, dmesg")
			}
		}
		if len(pr.NoDump) > 0 && (pr.Stuck == nil || stuckExplained) {
			add(ui.Warn, pr.Name, fmt.Sprintf("No dump from %s (members of %s)", rankWord(pr.NoDump), where),
				"they may have crashed or been killed before dumping, or their files are elsewhere; a rank with no dump is a suspect", "")
		}
		if pr.Culprit == nil && pr.Stuck == nil && len(pr.Mismatches) == 0 {
			var p2p []int
			for _, p := range pr.Progress {
				if len(p.PendingP2P) > 0 {
					p2p = append(p2p, p.Rank)
				}
			}
			if len(p2p) > 0 {
				add(ui.Warn, pr.Name, fmt.Sprintf("%s have unfinished send/recv ops in %s", rankWord(p2p), where), "collectives are in sync; a pipeline-parallel peer may be missing", "gpudx fr --view entries --rank "+ui.Ranks(p2p))
			} else if pr.InSync && pr.MaxSeq >= 0 {
				l := ui.Good
				if multiPG {
					l = ui.Good
				}
				add(l, pr.Name, fmt.Sprintf("%s: all %d ranks completed every collective up to #%d", where, len(pr.Members)-len(pr.NoDump), pr.MaxSeq), "", "")
			}
		}
	}
	if len(out) == 0 {
		add(ui.Info, "", "No collectives recorded", "the dumps contain no entries (Flight Recorder disabled? set TORCH_FR_BUFFER_SIZE=2000)", "")
	}
	// The answer first: problems before healthy groups.
	sort.SliceStable(out, func(i, j int) bool { return out[i].Level > out[j].Level })
	return out
}

// desyncText is the headline, detail and hint for a desync.
func desyncText(pr *PGReport, d *Desync, where string) (string, string, string) {
	var det []string
	var later string
	if n := len(d.Later); n > 0 {
		later = fmt.Sprintf("#%d", d.Later[0])
		if n > 1 {
			later += fmt.Sprintf("–#%d", d.Later[n-1])
		}
	}
	if d.Ambiguous {
		var sides []string
		for _, v := range mismatchAt(pr, d.Seq).Variants {
			sides = append(sides, fmt.Sprintf("%s %s", rankWord(v.Ranks), opDesc(v.Op, d.Majority)))
		}
		text := fmt.Sprintf("Desync: collective #%d differs across ranks: %s (%s)", d.Seq, strings.Join(sides, " vs "), where)
		det = append(det, "no majority, so gpudx can't tell which side is wrong: compare what each side was doing at this call")
		if later != "" {
			det = append(det, later+" differ too: consequences of the first mismatch")
		}
		return text, strings.Join(det, "\n"), "look for rank-dependent control flow around this call (if rank == …, unequal batch counts, a different config) on every suspect rank"
	}
	who := rankWord(d.Culprits)
	text := fmt.Sprintf("Desync: collective #%d differs across ranks: %s called %s; the others %s (%s)", d.Seq, who, opDesc(d.Odd, d.Majority), opDesc(d.Majority, d.Odd), where)
	det = append(det, fmt.Sprintf("%s is the odd one out (%d of %d ranks): the culprit; the others wait in #%d for a matching call that never comes",
		who, len(d.Culprits), len(d.Culprits)+len(d.Others), d.Seq))
	switch d.Shift {
	case 1:
		s := fmt.Sprintf("%s issued one extra collective here: everything after it is shifted by one", who)
		if later != "" {
			s += fmt.Sprintf(" (%s differ too)", later)
		}
		det = append(det, s)
	case -1:
		s := fmt.Sprintf("%s skipped one collective here: everything after it is shifted by one", who)
		if later != "" {
			s += fmt.Sprintf(" (%s differ too)", later)
		}
		det = append(det, s)
	default:
		if later != "" {
			det = append(det, later+" differ too: consequences of the first mismatch")
		}
	}
	if c := d.Consequence; c != nil {
		det = append(det, fmt.Sprintf("%s never enqueued #%d: a consequence of the shift, not a culprit", rankWord(c.Missing), c.Seq))
	}
	hint := fmt.Sprintf("look for rank-dependent control flow around this call on %s (if rank == …, unequal batch counts, a different config): gpudx logs search --rank %d -p errors LOGS", who, d.Culprits[0])
	return text, strings.Join(det, "\n"), hint
}

func desyncVictims(pr *PGReport, d *Desync) string {
	var started []int
	var since time.Time
	for _, r := range d.Others {
		p := pr.byRank[r]
		if p == nil {
			continue
		}
		if e := p.bySeq[d.Seq]; e != nil {
			if e.State == "started" {
				started = append(started, r)
			}
			if t := e.CreatedAt(); !t.IsZero() && (since.IsZero() || t.Before(since)) {
				since = t
			}
		}
	}
	are := "are"
	if len(d.Others) == 1 {
		are = "is"
	}
	verb := "enqueued"
	if len(started) == len(d.Others) {
		verb = "started"
	}
	s := fmt.Sprintf("Victims: %s %s #%d and %s waiting for %s", rankWord(d.Others), verb, d.Seq, are, rankWord(d.Culprits))
	if !since.IsZero() {
		s += " since " + clock(since)
	}
	return s
}

// opDesc describes an op for a desync sentence: "all_reduce of 7 elems (28 B)", adding
// the dtype when it differs from the other side's.
func opDesc(o, other Op) string {
	s := o.Name + " of " + commas(o.Numel)
	if o.Dtype != "" && other.Dtype != "" && !strings.EqualFold(o.Dtype, other.Dtype) {
		s += " " + o.Dtype
	}
	s += " elems"
	if b := o.Bytes(); b > 0 {
		s += " (" + ui.Bytes(b) + ")"
	}
	return s
}

func containsInt64(xs []int64, x int64) bool {
	for _, v := range xs {
		if v == x {
			return true
		}
	}
	return false
}

// --- small helpers ---

func rankWord(rs []int) string {
	if len(rs) == 1 {
		return "rank " + strconv.Itoa(rs[0])
	}
	return fmt.Sprintf("%d ranks (%s)", len(rs), ui.Ranks(rs))
}

func allSameName(ops []Op) bool {
	for _, o := range ops {
		if o.Name != ops[0].Name {
			return false
		}
	}
	return true
}

func opList(ops []Op, n int) string {
	var parts []string
	for i, o := range ops {
		if i >= n {
			parts = append(parts, fmt.Sprintf("+%d more", len(ops)-n))
			break
		}
		parts = append(parts, fmt.Sprintf("#%d %s %s", o.Seq, o.Name, commas(o.Numel)))
	}
	return strings.Join(parts, " · ")
}

func sizeText(o Op) string {
	s := commas(o.Numel) + " elems"
	if o.Dtype != "" {
		s += " " + o.Dtype
	}
	if b := o.Bytes(); b > 0 {
		s += ", " + ui.Bytes(b)
	}
	return s
}

func clock(t time.Time) string { return t.UTC().Format("15:04:05") + " UTC" }

func commas(n int64) string {
	s := strconv.FormatInt(n, 10)
	neg := strings.HasPrefix(s, "-")
	if neg {
		s = s[1:]
	}
	var b strings.Builder
	for i, c := range s {
		if i > 0 && (len(s)-i)%3 == 0 {
			b.WriteByte(',')
		}
		b.WriteRune(c)
	}
	if neg {
		return "-" + b.String()
	}
	return b.String()
}

func dtypeSize(dt string) int {
	switch strings.ToLower(dt) {
	case "float", "float32", "int", "int32", "uint32", "complexhalf":
		return 4
	case "double", "float64", "long", "int64", "uint64", "complexfloat":
		return 8
	case "half", "float16", "bfloat16", "short", "int16", "uint16":
		return 2
	case "byte", "char", "bool", "int8", "uint8", "float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz":
		return 1
	case "complexdouble":
		return 16
	}
	return 0
}

func unionInts(a, b []int) []int {
	seen := map[int]bool{}
	var out []int
	for _, x := range append(append([]int(nil), a...), b...) {
		if !seen[x] {
			seen[x] = true
			out = append(out, x)
		}
	}
	sort.Ints(out)
	return out
}

func sortedKeys[V any](m map[int]V) []int {
	out := make([]int, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Ints(out)
	return out
}

func sortedStrKeys[V any](m map[string]V) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Slice(out, func(i, j int) bool { return pgLess(out[i], out[j]) })
	return out
}

func sortedSeqs[V any](m map[int64]V) []int64 {
	out := make([]int64, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	return out
}
