import sys, time, statistics
sys.path.insert(0, '.')
import ringrec
M = sys.monitoring
E = M.events
TOOL = 3  # free tool id (not debugger/coverage/profiler)
M.use_tool_id(TOOL, "flightrec")
PY314 = sys.version_info >= (3, 14)

def work(n):
    # ~10 executed lines per iteration incl. two data-dependent branches
    acc = 0
    for i in range(n):
        x = i * 3
        y = x + 1
        if x & 1:
            acc += y
        else:
            acc -= 1
        z = acc ^ y
        if z > 10**9:
            acc = 0
        acc += 1
    return acc

def leaf(a):  # tiny function for call-heavy (out-of-scope) workload
    return a + 1
def calls(n):
    s = 0
    for i in range(n):
        s = leaf(s)
    return s

N = 200_000
def timeit(f, *a, reps=7):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter_ns(); f(*a); ts.append(time.perf_counter_ns() - t0)
    return min(ts)

# count events
cnt = {"line": 0, "branch": 0}
def count_line(code, line): cnt["line"] += 1
def count_branch(code, a, b): cnt["branch"] += 1
M.register_callback(TOOL, E.LINE, count_line)
M.set_local_events(TOOL, work.__code__, E.LINE); work(N); M.set_local_events(TOOL, work.__code__, 0)
BR = (E.BRANCH_LEFT | E.BRANCH_RIGHT) if PY314 else E.BRANCH
if PY314:
    M.register_callback(TOOL, E.BRANCH_LEFT, count_branch); M.register_callback(TOOL, E.BRANCH_RIGHT, count_branch)
else:
    M.register_callback(TOOL, E.BRANCH, count_branch)
M.set_local_events(TOOL, work.__code__, BR); work(N); M.set_local_events(TOOL, work.__code__, 0)
lines, branches = cnt["line"], cnt["branch"]

base = timeit(work, N)
res = {}
# Python ring buffer callbacks
RING = 4096; MASK = RING - 1
buf = [None] * RING
pos = [0]
pc = time.perf_counter_ns
def py_noop(code, line): return None
def py_ring_ts(code, line):
    i = pos[0]; buf[i & MASK] = (code, line, pc()); pos[0] = i + 1
def py_ring_nots(code, line):
    i = pos[0]; buf[i & MASK] = (code, line); pos[0] = i + 1
def py_branch_ring(code, src, dst):
    i = pos[0]; buf[i & MASK] = (code, src, dst, pc()); pos[0] = i + 1
H = [0]
def py_branch_hash(code, src, dst):
    H[0] = hash((H[0], src, dst))

def run_line(cb):
    M.register_callback(TOOL, E.LINE, cb)
    M.set_local_events(TOOL, work.__code__, E.LINE)
    t = timeit(work, N)
    M.set_local_events(TOOL, work.__code__, 0)
    M.register_callback(TOOL, E.LINE, None)
    return t
def run_branch(cb):
    if PY314:
        M.register_callback(TOOL, E.BRANCH_LEFT, cb); M.register_callback(TOOL, E.BRANCH_RIGHT, cb)
    else:
        M.register_callback(TOOL, E.BRANCH, cb)
    M.set_local_events(TOOL, work.__code__, BR)
    t = timeit(work, N)
    M.set_local_events(TOOL, work.__code__, 0)
    for ev in ((E.BRANCH_LEFT, E.BRANCH_RIGHT) if PY314 else (E.BRANCH,)):
        M.register_callback(TOOL, ev, None)
    return t

for name, cb in [("LINE py noop", py_noop), ("LINE py ring (code,line,ts)", py_ring_ts),
                 ("LINE py ring (code,line)", py_ring_nots), ("LINE C builtin noop (slice)", slice),
                 ("LINE C ring (code,line)", ringrec.line_nots), ("LINE C ring (code,line,ts)", ringrec.line)]:
    res[name] = (run_line(cb), lines)
for name, cb in [("BRANCH py ring (+ts)", py_branch_ring), ("BRANCH py rolling hash", py_branch_hash),
                 ("BRANCH C ring (+ts)", ringrec.branch), ("BRANCH C rolling hash", ringrec.branch_hash)]:
    res[name] = (run_branch(cb), branches)

# legacy settrace (line) for comparison
def tracer(frame, event, arg):
    if frame.f_code is work.__code__:
        def lt(frame, event, arg):
            i = pos[0]; buf[i & MASK] = (frame.f_code, frame.f_lineno, pc()); pos[0] = i + 1
            return lt
        return lt
    return None
sys.settrace(tracer); t = timeit(work, N); sys.settrace(None)
res["settrace py ring (+ts)"] = (t, lines)

# Scoping: global PY_START that DISABLEs out-of-scope code; measure call-heavy workload
cbase = timeit(calls, N)
def py_start(code, off):
    if code is work.__code__:
        M.set_local_events(TOOL, code, E.LINE)
    return M.DISABLE
M.register_callback(TOOL, E.PY_START, py_start)
M.set_events(TOOL, E.PY_START)
calls(10)  # warm: leaf/calls get DISABLEd at first PY_START
cscoped = timeit(calls, N)
M.set_events(TOOL, 0)
# Global LINE (not scoped) on call-heavy code with noop -> cost of not scoping
M.register_callback(TOOL, E.LINE, py_noop); M.set_events(TOOL, E.LINE)
cglobal = timeit(calls, N); M.set_events(TOOL, 0)

print(f"Python {sys.version.split()[0]}  work(N={N}): base={base/1e6:.2f} ms, LINE events={lines}, branch events={branches} ({'BRANCH_LEFT|RIGHT' if PY314 else 'BRANCH'})")
print(f"  baseline per executed line: {base/lines:.1f} ns")
for k, (t, ev) in res.items():
    print(f"  {k:32s} total={t/1e6:8.2f} ms  slowdown={t/base:5.2f}x  added/event={(t-base)/ev:6.1f} ns")
print(f"  call-heavy calls(N): base={cbase/1e6:.2f} ms; PY_START scoped (out-of-scope DISABLEd)={cscoped/1e6:.2f} ms ({cscoped/cbase:.2f}x); global LINE noop={cglobal/1e6:.2f} ms ({cglobal/cbase:.2f}x)")
