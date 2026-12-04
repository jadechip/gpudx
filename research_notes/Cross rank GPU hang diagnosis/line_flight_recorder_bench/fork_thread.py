import sys, os, threading, collections
M = sys.monitoring; E = M.events; TOOL = 3; M.use_tool_id(TOOL, "fr")
seen = collections.Counter()
def on_line(code, ln): seen[(os.getpid(), threading.get_ident(), code.co_name)] += 1
def f():
    a = 1
    b = a + 1
    return b
M.register_callback(TOOL, E.LINE, on_line); M.set_local_events(TOOL, f.__code__, E.LINE)
f()
t = threading.Thread(target=f); t.start(); t.join()
threads = {k[1] for k in seen if k[0] == os.getpid()}
print(f"parent: LINE events seen from {len(threads)} distinct threads (main + worker thread) -> events are interpreter-wide")
r, w = os.pipe()
pid = os.fork()
if pid == 0:
    os.close(r)
    before = len(seen)
    f()
    child_events = sum(v for k, v in seen.items() if k[0] == os.getpid())
    os.write(w, f"child: local events on f still set={M.get_local_events(TOOL, f.__code__)!=0}, tool still registered={M.get_tool(TOOL)!r}, LINE events in child={child_events}, inherited parent entries in child's buffer={before}".encode())
    os._exit(0)
os.close(w); os.waitpid(pid, 0); print(os.read(r, 4096).decode())
