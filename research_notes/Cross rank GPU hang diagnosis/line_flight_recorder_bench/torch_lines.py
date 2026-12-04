import sys, os, time, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ringrec, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(4)
M = sys.monitoring; E = M.events; TOOL = 3; M.use_tool_id(TOOL, "fr")
USER = os.path.abspath(__file__)
MODE = sys.argv[1] if len(sys.argv) > 1 else "eager"

class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h
        s.ln1 = nn.LayerNorm(d); s.qkv = nn.Linear(d, 3*d); s.proj = nn.Linear(d, d)
        s.ln2 = nn.LayerNorm(d); s.fc1 = nn.Linear(d, 4*d); s.fc2 = nn.Linear(4*d, d)
    def forward(s, x):
        B, T, C = x.shape
        q, k, v = s.qkv(s.ln1(x)).split(C, dim=2)
        q, k, v = [t.view(B, T, s.h, C // s.h).transpose(1, 2) for t in (q, k, v)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + s.proj(y.transpose(1, 2).reshape(B, T, C))
        x = x + s.fc2(F.gelu(s.fc1(s.ln2(x))))
        return x
class GPT(nn.Module):
    def __init__(s, V=1024, d=128, L=8, h=4, T=64):
        super().__init__()
        s.tok = nn.Embedding(V, d); s.pos = nn.Embedding(T, d)
        s.blocks = nn.ModuleList([Block(d, h) for _ in range(L)]); s.lnf = nn.LayerNorm(d); s.head = nn.Linear(d, V)
    def forward(s, idx):
        T = idx.shape[1]
        x = s.tok(idx) + s.pos(torch.arange(T))
        for b in s.blocks:
            x = b(x)
        return s.head(s.lnf(x))

model = GPT()
if MODE in ("ddp", "fsdp2"):
    import torch.distributed as dist
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", "29511")
    dist.init_process_group("gloo", rank=0, world_size=1)
    if MODE == "ddp":
        model = nn.parallel.DistributedDataParallel(model)
    else:
        from torch.distributed.fsdp import fully_shard
        from torch.distributed.device_mesh import init_device_mesh; mesh = init_device_mesh("cpu", (1,))
        for b in model.blocks: fully_shard(b, mesh=mesh)
        fully_shard(model, mesh=mesh)
if MODE == "compile":
    model = torch.compile(model)
foreach = os.environ.get("FOREACH", "0") == "1"
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=foreach)
data = torch.randint(0, 1024, (8, 65))

def train_step(step):
    x, y = data[:, :-1], data[:, 1:]
    logits = model(x)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
    if not torch.isfinite(loss):
        raise RuntimeError("nan")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return loss

for i in range(5): train_step(i)  # warmup (compile happens here)

def bucket(fn):
    if fn == USER: return "user script"
    i = fn.find("/torch/")
    if i < 0: return "other:" + os.path.basename(fn)
    rel = fn[i+7:]
    parts = rel.split("/")
    if parts[0] in ("nn",) and len(parts) > 1: return "torch/nn/" + parts[1]
    if parts[0] == "distributed" and len(parts) > 1: return "torch/distributed/" + "/".join(parts[1:3])
    return "torch/" + parts[0]
lines = collections.Counter(); calls = collections.Counter()
def on_line(code, ln): lines[bucket(code.co_filename)] += 1
def on_start(code, off): calls[bucket(code.co_filename)] += 1
brs = collections.Counter()
def on_br(code, a, b): brs[bucket(code.co_filename)] += 1
M.register_callback(TOOL, E.BRANCH, on_br)
M.register_callback(TOOL, E.LINE, on_line); M.register_callback(TOOL, E.PY_START, on_start)
M.set_events(TOOL, E.LINE | E.PY_START | E.BRANCH)
NS = 3
for i in range(NS): train_step(i)
M.set_events(TOOL, 0); M.register_callback(TOOL, E.LINE, None); M.register_callback(TOOL, E.PY_START, None)
tot = sum(lines.values()) / NS; totc = sum(calls.values()) / NS
print(f"== mode={MODE} foreach={foreach} torch={torch.__version__} py={sys.version.split()[0]}")
print(f"LINE events/step (all code): {tot:.0f}; PY_START (python calls)/step: {totc:.0f}; BRANCH/step: {sum(brs.values())/NS:.0f}; user-script LINE={lines['user script']/NS:.0f} BRANCH={brs['user script']/NS:.0f}")
if os.environ.get("ONLYCOUNT"): sys.exit(0)
for k, v in lines.most_common(14): print(f"   {k:40s} {v/NS:8.0f} lines  {calls[k]/NS:6.0f} calls")

def t_steps(n=20):
    ts = []
    for i in range(n):
        t0 = time.perf_counter(); train_step(i); ts.append(time.perf_counter() - t0)
    ts.sort(); return ts[len(ts)//2]
base = t_steps()
# recorder A: C ring buffer on ALL python code (global LINE)
M.register_callback(TOOL, E.LINE, ringrec.line); M.set_events(TOOL, E.LINE)
t_all = t_steps(); M.set_events(TOOL, 0)
# recorder B: scoped to user file via PY_START enabling local LINE, DISABLE elsewhere
def py_start(code, off):
    if code.co_filename == USER:
        M.set_local_events(TOOL, code, E.LINE)
    return M.DISABLE
M.register_callback(TOOL, E.PY_START, py_start); M.set_events(TOOL, E.PY_START)
t_user = t_steps(); M.set_events(TOOL, 0)
# recorder C: Python ring buffer on all code
RING = 4096; buf = [None]*RING; pos = [0]; pc = time.perf_counter_ns
def py_ring(code, ln):
    i = pos[0]; buf[i & 4095] = (code, ln, pc()); pos[0] = i + 1
M.register_callback(TOOL, E.LINE, py_ring); M.set_events(TOOL, E.LINE)
t_allpy = t_steps(); M.set_events(TOOL, 0)
print(f"median step: base={base*1e3:.2f} ms | C-ring ALL code={t_all*1e3:.2f} ms (+{(t_all/base-1)*100:.1f}%) | C-ring user-scoped={t_user*1e3:.2f} ms (+{(t_user/base-1)*100:.1f}%) | Py-ring ALL code={t_allpy*1e3:.2f} ms (+{(t_allpy/base-1)*100:.1f}%)")
if MODE == "compile":
    from torch._dynamo.utils import counters
    print("dynamo counters:", {k: dict(v) for k, v in counters.items() if k in ("stats", "recompiles", "graph_break", "frames")})
