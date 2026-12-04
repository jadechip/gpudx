# Does sys.monitoring (enabled BEFORE torch.compile traces) break Dynamo, cause recompiles, and do LINE events fire inside compiled frames?
import sys, os, collections, torch, torch.nn as nn, torch.nn.functional as F
M = sys.monitoring; E = M.events; TOOL = 3; M.use_tool_id(TOOL, "fr")
USER = os.path.abspath(__file__)
hits = collections.Counter()
def on_line(code, ln): hits[(code.co_name, ln)] += 1
def py_start(code, off):
    if code.co_filename == USER: M.set_local_events(TOOL, code, E.LINE | E.BRANCH)
    return M.DISABLE
br = collections.Counter()
def on_branch(code, a, b): br[code.co_name] += 1
M.register_callback(TOOL, E.LINE, on_line); M.register_callback(TOOL, E.PY_START, py_start); M.register_callback(TOOL, E.BRANCH, on_branch)
GLOBAL = os.environ.get("GLOBAL") == "1"
M.set_events(TOOL, 0 if os.environ.get("NOMON") else ((E.LINE | E.BRANCH) if GLOBAL else E.PY_START))
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.a = nn.Linear(64, 64); s.b = nn.Linear(64, 64)
    def forward(s, x, flag: bool):
        h = F.relu(s.a(x))
        if flag:              # python-level branch that Dynamo specializes on
            h = h * 2
        return s.b(h).sum()
net = torch.compile(Net())
x = torch.randn(8, 64)
for i in range(6):
    hits.clear(); br.clear()
    net(x, i % 2 == 0).backward()
    fw = {k: v for k, v in hits.items() if k[0] == "forward"}
    print(f"step {i}: LINE events in Net.forward={sum(fw.values())} lines={sorted(set(k[1] for k in fw))}, BRANCH events in forward={br["forward"]}")
from torch._dynamo.utils import counters
print("GLOBAL monitoring" if GLOBAL else "scoped monitoring", "dynamo counters:", {k: dict(v) for k, v in counters.items() if k in ("stats", "recompiles", "graph_break", "frames")})
