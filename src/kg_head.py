# usage: kg_head.py SPLIT(public|private) MODE(val|full) STEPS HID SEED TAG
import numpy as np, torch, torch.nn as nn, sys, os, time
from config import WORK as W, KG as F
dev = 'cuda'
SPLIT, MODE, STEPS, HID, SEED, TAG = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
TMAX = 300; torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
def load(name, xdev=dev):
    m = np.load(f'{F}/{name}_meta.npz'); poff = m['poff']; L = m['L']; SC = m['SC']
    z = np.load(f'{W}/{name}_moves.npz', allow_pickle=True); off = z['off']; col = z['col']; pcol = z['pcol']
    side = np.zeros(len(SC), np.float32); tt = np.zeros(len(SC), np.float32)
    for g in range(len(L)):
        s, e = poff[g], poff[g + 1]; side[s:e] = col[off[g]:off[g] + (e - s)] != pcol[g]; tt[s:e] = np.arange(e - s) / 300
    sc = np.c_[np.maximum(SC[:, 0], -12) / 4, SC[:, 1:3], SC[:, 3], side, tt].astype(np.float32)
    parts = [torch.from_numpy(np.load(f'{F}/{name}_vm.npy', mmap_mode='r')[:]).to(xdev)]
    VPD = int(os.environ.get('VPD', '0'))
    if VPD:
        R = torch.from_numpy(np.linalg.qr(np.random.default_rng(0).standard_normal((384, 384)))[0][:, :VPD].astype(np.float32)).to(dev) * np.sqrt(384 / VPD)
        vpm = np.load(f'{F}/{name}_vp.npy', mmap_mode='r'); pr = []
        for a in range(0, len(vpm), 2000000): pr.append((torch.from_numpy(vpm[a:a + 2000000]).to(dev).float() @ R).half().to(xdev))
        parts.append(torch.cat(pr))
    X = torch.cat(parts + [torch.from_numpy(sc).to(xdev).half()], 1)
    return dict(X=X, P=torch.tensor(poff[:-1], device=dev), L=torch.tensor(L, device=dev), z=z)
sets = {}
for t, (cn, tn) in {'T1': ('candidates_' + SPLIT, 'test_' + SPLIT), 'T2': ('candidates2_' + SPLIT, 'test2_' + SPLIT)}.items():
    c = load(cn); te = load(tn); pid = c['z']['pid']; up, inv = np.unique(pid, return_inverse=True)
    sets[t] = dict(cn=cn, tn=tn, c=c, te=te, up=up, y=inv, q=te['z']['q'], qid=te['z']['qid'], tc=te['z']['pcol'], cc=c['z']['pcol'])
FD = sets['T2']['c']['X'].shape[1]
AUX = [a for a in os.environ.get('AUX', '').split(',') if a]; aux = None
if AUX:
    Xs, Ps, Ls, ys = [], [], [], []; base = 0
    for a in AUX:
        d = load(a, 'cpu'); Xs.append(d['X']); Ps.append(d['P'] + base); Ls.append(d['L']); base += len(d['X'])
        ys.append(d['z']['player'])
    yall = np.concatenate(ys); uy, yinv = np.unique(yall, return_inverse=True)
    XA = torch.empty((base, Xs[0].shape[1]), dtype=torch.float16, device=dev); _o = 0
    for _x in Xs: XA[_o:_o + len(_x)] = _x.to(XA.device); _o += len(_x)
    aux = dict(X=XA, P=torch.cat(Ps), L=torch.cat(Ls), y=yinv); del Xs
    _o = np.argsort(yinv, kind='stable'); _u, _st, _ct = np.unique(yinv[_o], return_index=True, return_counts=True)
    EPL = [_o[a:a + c] for a, c in zip(_st, _ct) if c >= 15]; print('episodic players', len(EPL), flush=True)
    print('aux games', len(yinv), 'players', len(uy), flush=True)
mu = sets['T2']['c']['X'][::50].float().mean(0).to(dev); sd = (sets['T2']['c']['X'][::50].float().std(0) + 1e-3).to(dev)
SIDES = os.environ.get('SIDES', 'both')
class Enc(nn.Module):
    def __init__(s, H):
        super().__init__()
        s.mv = nn.Sequential(nn.Linear(FD, H), nn.GELU(), nn.Dropout(0.1), nn.Linear(H, H), nn.GELU())
        s.att = nn.Linear(H, 2); s.out = nn.Sequential(nn.Linear(4 * H, 2 * H), nn.GELU(), nn.Linear(2 * H, 256))
    def forward(s, x, tm):
        h = s.mv((x.float() - mu) / sd); side = x[..., FD - 2].float(); outs = []
        for j, sm in enumerate(((1 - side) * tm, side * tm) if SIDES == 'both' else ((1 - side) * tm, (1 - side) * tm)):
            w = sm.unsqueeze(-1); n = w.sum(1).clamp(min=1); outs.append((h * w).sum(1) / n)
            a = s.att(h)[..., j:j + 1].float().masked_fill(w == 0, -1e4); a = torch.softmax(a, 1); outs.append((h * a).sum(1))
        return nn.functional.normalize(s.out(torch.cat(outs, -1)).float(), dim=-1)
def gather(d, gi, train):
    i = torch.as_tensor(gi, device=dev); Lg = d['L'][i]; t = torch.arange(TMAX, device=dev)
    st = (torch.rand(Lg.shape, device=dev) * (Lg - TMAX).clamp(min=0).float()).long() if train else torch.zeros_like(Lg)
    pos = d['P'][i][:, None] + st[:, None] + t; tm = ((st[:, None] + t) < Lg[:, None]).float()
    pc = pos.clamp(max=len(d['X']) - 1)
    return (d['X'][pc.cpu()].to(dev, non_blocking=True) if d['X'].device.type == 'cpu' else d['X'][pc]), tm
def embed(enc, d, gis):
    enc.eval(); out = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for a in range(0, len(gis), 256):
            x, tm = gather(d, gis[a:a + 256], False); out.append(enc(x, tm).float())
    enc.train(); return torch.cat(out)
for t, S in sets.items():
    y = S['y']; n = len(y); hold = np.zeros(n, bool)
    if MODE == 'val':
        rs = np.random.default_rng(1234)
        k = 20 if t == 'T1' else 3
        for c in range(len(S['up'])):
            r = np.where(y == c)[0]; hold[rs.choice(r, k, replace=False)] = True
    S['hold'] = hold
enc = Enc(HID).to(dev)
NC = {t: len(S['up']) for t, S in sets.items()}
Wc = nn.ParameterDict({t: nn.Parameter(torch.randn(NC[t], 256, device=dev) * 0.01) for t in sets})
if aux is not None: NC['AUX'] = int(aux['y'].max()) + 1; Wc['AUX'] = nn.Parameter(torch.randn(NC['AUX'], 256, device=dev) * 0.01)
opt = torch.optim.AdamW(list(enc.parameters()) + list(Wc.parameters()), lr=1e-3, weight_decay=0.05)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=STEPS, pct_start=0.05)
tr_idx = {t: np.where(~S['hold'])[0] for t, S in sets.items()}; t0 = time.time()
TPL = None; TPLSRC = 'c' if MODE == 'val' else 'te'
if os.environ.get('PSEUDO') == '1':
    _f = np.load(f'{F}/tpl_{SPLIT}.npz'); TPL = (_f['games'], _f['cls']); print('transductive pseudo games', len(TPL[0]), flush=True)
for st in range(1, STEPS + 1):
    loss = 0
    for t, S in sets.items():
        gi = rng.choice(tr_idx[t], 192 if t == 'T1' else 64); x, tm = gather(S['c'], gi, True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            e = enc(x, tm)
        lg = 30 * e @ nn.functional.normalize(Wc[t], dim=-1).T; yy = torch.as_tensor(S['y'][gi], device=dev)
        lg = lg - 30 * 0.2 * nn.functional.one_hot(yy, NC[t])
        loss = loss + nn.functional.cross_entropy(lg, yy, label_smoothing=0.1)
        if t == 'T2' and TPL is not None:
            g2 = rng.integers(0, len(TPL[0]), int(os.environ.get('TPLB', '32'))); x, tm = gather(S[TPLSRC], TPL[0][g2], True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                e = enc(x, tm)
            yy = torch.as_tensor(TPL[1][g2], device=dev); lg = 30 * e @ nn.functional.normalize(Wc[t], dim=-1).T - 6 * nn.functional.one_hot(yy, NC[t])
            loss = loss + float(os.environ.get('TPLW', '1.0')) * nn.functional.cross_entropy(lg, yy, label_smoothing=0.1)
    if aux is not None:
        gi = rng.integers(0, len(aux['y']), 192); x, tm = gather(aux, gi, True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            e = enc(x, tm)
        yy = torch.as_tensor(aux['y'][gi], device=dev); lg = 30 * e @ nn.functional.normalize(Wc['AUX'], dim=-1).T - 6 * nn.functional.one_hot(yy, NC['AUX'])
        loss = loss + float(os.environ.get('AUXW', '0.5')) * nn.functional.cross_entropy(lg, yy, label_smoothing=0.1)
        EPIW = float(os.environ.get('EPIW', '0'))
        if EPIW > 0:
            NP_ = int(os.environ.get('EPN', '48')); pl_ = rng.choice(len(EPL), NP_, replace=False); sup = []; qry = []; qk = []
            for j in pl_:
                kq = int(rng.choice([1, 2, 3, 5])); ch = rng.choice(EPL[j], 10 + kq, replace=False); sup.append(ch[:10]); qry.append(ch[10:]); qk.append(kq)
            gs_ = np.concatenate(sup + qry); x, tm = gather(aux, gs_, True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                e = enc(x, tm)
            es = e[:10 * NP_].view(NP_, 10, -1).mean(1); eq = e[10 * NP_:]
            qid_ = torch.as_tensor(np.repeat(np.arange(NP_), qk), device=dev)
            qm_ = torch.zeros(NP_, e.shape[1], device=dev).index_add_(0, qid_, eq)
            lgp = 20 * nn.functional.normalize(qm_, dim=-1) @ nn.functional.normalize(es, dim=-1).T
            loss = loss + EPIW * nn.functional.cross_entropy(lgp, torch.arange(NP_, device=dev))
    opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    if st % 1000 == 0: print(f'step {st} loss {loss.item():.3f} {time.time() - t0:.0f}s', flush=True)
def scores(S, Ec, Eq_list, qcols):
    y = torch.as_tensor(S['y'], device=dev); n = int(y.max()) + 1
    C = nn.functional.normalize(torch.zeros(n, 256, device=dev).index_add_(0, y, Ec), dim=-1)
    out = []
    for Eq in Eq_list: out.append((C @ nn.functional.normalize(Eq.mean(0), dim=0)).cpu().numpy())
    return np.array(out)
res = {}
for t, S in sets.items():
    if MODE == 'val':
        tri = np.where(~S['hold'])[0]; ho = np.where(S['hold'])[0]
        Ec = embed(enc, S['c'], tri); Eh = embed(enc, S['c'], ho); yh = S['y'][ho]
        Ks = [5, 10, 15, 20] if t == 'T1' else [1, 2, 3]
        sub = dict(c=None, y=S['y'][tri]); r2 = np.random.default_rng(1)
        qs = []; yq = []; qidx = []
        for c in range(NC[t]):
            hh = np.where(yh == c)[0]
            for k in Ks:
                ch = r2.choice(hh, min(k, len(hh)), replace=False); qidx.append(ho[ch])
                qs.append(Eh[torch.as_tensor(ch, device=dev)]); yq.append(c)
        Sc = scores(sub, Ec, qs, None); rk = (Sc > Sc[np.arange(len(yq)), yq][:, None]).sum(1)
        sc = np.where(rk < 5, np.exp(-rk), 0).mean(); print(f'{t} VAL top5-exp {sc:.4f} top1 {(rk == 0).mean():.4f}', flush=True); res[t] = sc
        np.savez(f'{F}/c1val_{SPLIT}_{t}_{TAG}.npz', S=Sc, yq=np.array(yq), tri=tri, qidx=np.array([list(x) + [-1] * (20 - len(x)) for x in qidx]), Ec=Ec.cpu().numpy(), Eh=Eh.cpu().numpy(), ho=ho)
    else:
        Ec = embed(enc, S['c'], np.arange(len(S['y']))); Et = embed(enc, S['te'], np.arange(len(S['q'])))
        Sc = scores(S, Ec, [Et[torch.as_tensor(np.where(S['q'] == i)[0], device=dev)] for i in range(S['q'].max() + 1)], None)
        np.savez(f'{F}/c1S_{SPLIT}_{t}_{TAG}.npz', S=Sc, up=S['up'], qid=S['qid'], Ec=Ec.cpu().numpy(), Et=Et.cpu().numpy())
        print(t, 'saved', Sc.shape, flush=True)
