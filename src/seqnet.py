import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn, sys, time, os
from feats import O_POS, O_RO, O_RP, O_RS, O_LN, O_SC, rel_bin
import sim
from config import WORK as W
dev = 'cuda'
STEPS = int(sys.argv[1]); FULL = int(sys.argv[2]); TAG = sys.argv[3]
T = int(os.environ.get('T', 128)); DM = int(os.environ.get('DM', 256)); NL = int(os.environ.get('NL', 4))
EPI = int(os.environ.get('EPI', 0)); EPW = float(os.environ.get('EPW', 1.0)); NPL = int(os.environ.get('NPL', 192))
LR = float(os.environ.get('LR', 5e-4)); EVERY = int(os.environ.get('EVERY', 2000)); BS = int(os.environ.get('BS', 1024))
HB = 1 << 18
BL = [(O_POS, O_RO), (O_RO, O_RP), (O_RP, O_RS), (O_RS, O_LN), (O_LN, O_SC)]; PER = 40
def gfeat(F, G, L):
    F = F.astype(np.float32); out = []
    for a, b in BL:
        x = F[:, a:b]; out.append(np.sqrt(x / np.maximum(x.sum(1, keepdims=True), 1)))
    sc = F[:, O_SC:]; nm = np.maximum(sc[:, 5:6], 1)
    out.append(np.concatenate([L[:, None] / 300, sc[:, 1:3], sc[:, 3:5] / nm, sc[:, 6:8]], 1))
    G = G.astype(np.float32)
    for b in range(6):
        blk = G[:, b * PER:(b + 1) * PER]; out.append(blk / np.maximum(blk[:, 0:4].sum(1, keepdims=True), 1))
    out.append(G[:, 240:244] / 361.0)
    return np.concatenate(out, 1).astype(np.float16)
def seq_tokens(z, t3, t5):
    off = z['off']; col = z['col']; crd = z['crd'].astype(np.int64); pc = z['pcol']; N = len(off) - 1
    L = np.minimum(np.diff(off), T)
    idx = off[:-1, None] + np.arange(T)[None, :]; valid = np.arange(T)[None, :] < L[:, None]
    idx = np.where(valid, idx, 0)
    c = crd[idx]; cl = col[idx]; own = (cl == pc[:, None]).astype(np.int64)
    prev = np.concatenate([np.full((N, 1), -1), c[:, :-1]], 1)
    rb = rel_bin(prev, c)
    a3 = np.where(t3[idx] >= 0, t3[idx] % HB + 1, 0); a5 = np.where(t5[idx] >= 0, t5[idx] % HB + 1, 0)
    tok = np.stack([np.where(valid, c, 362), np.where(valid, own, 2), np.where(valid, a3, 0), np.where(valid, a5, 0), np.where(valid, rb, 171)], -1)
    return tok.astype(np.int32), L.astype(np.int32)
def load(name):
    z = np.load(f'{W}/{name}_moves.npz', allow_pickle=True)
    F = np.load(f'{W}/{name}_F.npy', mmap_mode='r'); G = np.load(f'{W}/{name}_G.npy', mmap_mode='r'); Lg = np.diff(z['off']).astype(np.float32)
    X = np.concatenate([gfeat(np.asarray(F[a:a + 100000]), np.asarray(G[a:a + 100000]), Lg[a:a + 100000]) for a in range(0, len(Lg), 100000)])
    t3 = np.load(f'{W}/{name}_t3.npy'); t5 = np.load(f'{W}/{name}_t5.npy')
    toks = []; Ls = []
    for a in range(0, len(Lg), 100000):
        zz = {'off': z['off'][a:min(len(Lg), a + 100000) + 1], 'col': z['col'], 'crd': z['crd'], 'pcol': z['pcol'][a:a + 100000]}
        tk, L = seq_tokens(zz, t3, t5); toks.append(tk); Ls.append(L)
    return X, np.concatenate(toks), np.concatenate(Ls), z
t0 = time.time()
Xtr, TKtr, Ltr, ztr = load('train'); player = ztr['player']
print('loaded', Xtr.shape, TKtr.shape, time.time() - t0, flush=True)
trmask = np.ones(len(player), bool) if FULL else ~np.isin(player, sim.val_players)
tp = np.unique(player[trmask]); pmap = -np.ones(player.max() + 1, np.int64); pmap[tp] = np.arange(len(tp)); lab = pmap[player]
idx_tr = np.where(trmask)[0]
mu = Xtr[idx_tr[::10]].astype(np.float32).mean(0); sd = Xtr[idx_tr[::10]].astype(np.float32).std(0) + 1e-3
Xg = torch.tensor(Xtr, device=dev); TKg = torch.tensor(TKtr, device=dev); Lgg = torch.tensor(Ltr, device=dev)
mug = torch.tensor(mu, device=dev); sdg = torch.tensor(sd, device=dev)
D = Xtr.shape[1]; E = 256
class Enc(nn.Module):
    def __init__(s):
        super().__init__()
        s.e_c = nn.Embedding(363, DM); s.e_o = nn.Embedding(3, DM); s.e_p = nn.Embedding(T, DM)
        s.e_3 = nn.Embedding(HB + 1, DM, padding_idx=0); s.e_5 = nn.Embedding(HB + 1, DM, padding_idx=0); s.e_r = nn.Embedding(172, DM)
        s.cls = nn.Parameter(torch.zeros(1, 1, DM))
        layer = nn.TransformerEncoderLayer(DM, 8, DM * 2, 0.1, batch_first=True, norm_first=True, activation='gelu')
        s.tf = nn.TransformerEncoder(layer, NL)
        s.mlp = nn.Sequential(nn.Dropout(0.1), nn.Linear(D, 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 512), nn.GELU())
        s.head = nn.Sequential(nn.Linear(DM * 2 + 512, 1024), nn.GELU(), nn.Dropout(0.3), nn.Linear(1024, E))
    def forward(s, x, tk, L):
        B = tk.shape[0]
        h = s.e_c(tk[..., 0]) + s.e_o(tk[..., 1]) + s.e_p.weight[None] + s.e_3(tk[..., 2]) + s.e_5(tk[..., 3]) + s.e_r(tk[..., 4])
        h = torch.cat([s.cls.expand(B, 1, DM), h], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=tk.device), torch.arange(T, device=tk.device)[None] >= L[:, None]], 1)
        h = s.tf(h, src_key_padding_mask=pad)
        ownm = ((tk[..., 1] == 1) & ~pad[:, 1:]).float().unsqueeze(-1)
        own_mean = (h[:, 1:] * ownm).sum(1) / ownm.sum(1).clamp(min=1)
        g = s.mlp((x.float() - mug) / sdg)
        return Fn.normalize(s.head(torch.cat([h[:, 0], own_mean, g], 1)), dim=1)
class Arc(nn.Module):
    def __init__(s, n, sc=30.0, m=0.25):
        super().__init__(); s.W = nn.Parameter(torch.randn(n, E) * 0.01); s.s = sc; s.m = m
    def forward(s, e, y):
        cos = e @ Fn.normalize(s.W, dim=1).T
        tgt = torch.cos(torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6)) + s.m)
        return Fn.cross_entropy(s.s * torch.where(Fn.one_hot(y, cos.shape[1]).bool(), tgt, cos), y)
enc = Enc().to(dev); arc = Arc(len(tp)).to(dev)
opt = torch.optim.AdamW(list(enc.parameters()) + list(arc.parameters()), lr=LR, weight_decay=0.05)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=max(STEPS, 10), pct_start=0.05)
labg = torch.tensor(lab, device=dev); idx_trg = torch.tensor(idx_tr, device=dev)
def fwd(b):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        return enc(Xg[b], TKg[b], Lgg[b]).float()
def embed_arr(X, TK, L):
    enc.eval(); out = []
    with torch.no_grad():
        for a in range(0, len(X), 4096):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out.append(enc(torch.as_tensor(X[a:a + 4096], device=dev), torch.as_tensor(TK[a:a + 4096], device=dev), torch.as_tensor(L[a:a + 4096], device=dev)).float().cpu().numpy())
    enc.train(); return np.concatenate(out)
def evaluate(seeds=(0, 1, 2)):
    res = {}
    for sdd in seeds:
        tasks = sim.make_tasks(sdd)
        for name, (cg, Q) in tasks.items():
            if name == 'T1' and sdd > 0: continue
            allg = np.unique(np.concatenate(list(cg) + [g for _, g in Q]))
            Em = embed_arr(Xtr[allg], TKtr[allg], Ltr[allg]); pos = {g: i for i, g in enumerate(allg)}
            C = np.array([Em[[pos[g] for g in gg]].mean(0) for gg in cg]); C /= np.linalg.norm(C, axis=1, keepdims=True)
            V = np.array([Em[[pos[g] for g in gg]].mean(0) for _, gg in Q]); V /= np.linalg.norm(V, axis=1, keepdims=True)
            res.setdefault(name, []).append(sim.score(V @ C.T, Q)[0])
    return {k: round(float(np.mean(v)), 4) for k, v in res.items()}
pg = {}
for i in idx_tr: pg.setdefault(lab[i], []).append(i)
pls = np.array([p for p, v in pg.items() if len(v) >= 16]); pg = {p: np.array(v) for p, v in pg.items()}
rng_e = np.random.default_rng(0)
def episode_loss():
    P = rng_e.choice(pls, NPL, replace=False); k = rng_e.choice([1, 2, 3, 5]); sup = []; qry = []
    for p in P:
        g = rng_e.choice(pg[p], 10 + k, replace=False); sup.append(g[:10]); qry.append(g[10:])
    es = fwd(torch.tensor(np.concatenate(sup), device=dev)).view(NPL, 10, -1); eq = fwd(torch.tensor(np.concatenate(qry), device=dev)).view(NPL, k, -1)
    pr = Fn.normalize(es.mean(1), dim=1); qv = Fn.normalize(eq.mean(1), dim=1)
    return Fn.cross_entropy(20.0 * qv @ pr.T, torch.arange(NPL, device=dev))
t0 = time.time()
for st in range(1, STEPS + 1):
    b = idx_trg[torch.randint(len(idx_trg), (BS,), device=dev)]
    loss = arc(fwd(b), labg[b])
    if EPI and st > STEPS - EPI: loss = loss + EPW * episode_loss()
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0); opt.step(); sch.step()
    if st % EVERY == 0:
        msg = f'step {st} loss {loss.item():.3f} {time.time() - t0:.0f}s'
        if not FULL: msg += f' {evaluate()}'
        print(msg, flush=True)
if STEPS: torch.save({'enc': enc.state_dict(), 'mu': mu, 'sd': sd}, f'{W}/seqnet_{TAG}.pt')
out = {}
for n in ['candidates_public', 'candidates_private', 'candidates2_public', 'candidates2_private', 'test_public', 'test_private', 'test2_public', 'test2_private']:
    X, TK, L, z = load(n); out[n] = embed_arr(X, TK, L)
np.savez(f'{W}/idemb_{TAG}.npz', **out); print('saved', flush=True)
