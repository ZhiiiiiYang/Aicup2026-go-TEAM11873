# usage: blend.py [OUT_CSV] [--dump NAME]
import numpy as np, pandas as pd, argparse
from config import DATA, WORK as W, KG as K
ap = argparse.ArgumentParser()
ap.add_argument('out', nargs='?')
ap.add_argument('--t1-spec', default='tf1,tf2,tf3:0.5;cf1,cf2,cf3:0.3;sf1,sf2,sf3,sf4,sf5,sf6:0.2')
ap.add_argument('--t1-kg', default=','.join(f'{p}{i}' for p in 'gov' for i in range(10)))
ap.add_argument('--t1-kgw', type=float, default=0.7)
ap.add_argument('--t2-groups', default='tf1,tf2,tf3;cf1,cf2,cf3;sf1,sf2,sf3,sf4,sf5,sf6')
ap.add_argument('--t2-kg', default=','.join([f'{p}{i}' for p in 'gov' for i in range(10)] + [f'q{i}' for i in range(5)] + [f'u{i}' for i in range(8)]))
ap.add_argument('--t2-kgw', type=float, default=0.6)
ap.add_argument('--tau', type=float, default=0.05)
ap.add_argument('--wr', type=float, default=11.4)
ap.add_argument('--its', type=int, default=2)
ap.add_argument('--dump', default='')
a = ap.parse_args()
CA = 0.7
def l2(x): return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
def z(S): return (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)
def sets(cset, tset):
    c = np.load(f'{W}/{cset}_moves.npz', allow_pickle=True); t = np.load(f'{W}/{tset}_moves.npz', allow_pickle=True)
    up, inv = np.unique(c['pid'], return_inverse=True)
    return up, inv, c['pcol'], t['q'], t['qid'], t['pcol']

def task1(sp):
    cset, tset = f'candidates_{sp}', f'test_{sp}'
    up, inv, cc, q, qid, tc = sets(cset, tset)
    S = np.zeros((len(qid), len(up)))
    for g in a.t1_spec.split(';'):
        tags, w = g.split(':')[0].split(','), float(g.split(':')[1])
        Es = [np.load(f'{W}/idemb_{tg}.npz') for tg in tags]
        Ec = np.concatenate([E[cset] for E in Es], 1) / np.sqrt(len(Es)); Et = np.concatenate([E[tset] for E in Es], 1) / np.sqrt(len(Es))
        C = l2(np.array([Ec[inv == i].mean(0) for i in range(len(up))]))
        for i in range(len(qid)):
            S[i] += w * (C @ l2(Et[q == i].mean(0)))
    KS = [np.load(f'{K}/c1S_{sp}_T1_{t}.npz', allow_pickle=True) for t in a.t1_kg.split(',')]
    assert all((k['up'] == up).all() and (k['qid'] == qid).all() for k in KS)
    S = (1 - a.t1_kgw) * z(S) + a.t1_kgw * z(np.mean([z(k['S']) for k in KS], 0))
    return [[qid[i]] + list(up[r]) for i, r in enumerate(np.argsort(-S, 1)[:, :5])]

def task2(sp):
    up, inv, ccol, q, qid, tc = sets(f'candidates2_{sp}', f'test2_{sp}')
    NQ = q.max() + 1; Qn = np.bincount(q, minlength=NQ).astype(float)
    def refine(Ec, Et):
        Ec = l2(Ec); Et = l2(Et)
        Cs = np.zeros((len(up), Ec.shape[1])); np.add.at(Cs, inv, Ec); Cb = [np.zeros_like(Cs), np.zeros_like(Cs)]
        for col in (0, 1): m = ccol == col; np.add.at(Cb[col], inv[m], Ec[m])
        G = [Et[q == i] for i in range(NQ)]; GC = [tc[q == i] for i in range(NQ)]
        Qm = l2(np.array([g.mean(0) for g in G]))
        def score(Cs_, Cb_):
            A = l2(Cs_); B = [l2(Cb_[0] + 1e-9), l2(Cb_[1] + 1e-9)]
            return np.array([np.mean([CA * (A @ e) + (1 - CA) * (B[int(col)] @ e) for e, col in zip(g, gc)], 0) for g, gc in zip(G, GC)])
        S = score(Cs, Cb)
        for _ in range(a.its):
            P = np.exp((S - S.max(1, keepdims=True)) / a.tau); P /= P.sum(1, keepdims=True); Wt = (P * (a.wr * Qn)[:, None]).T
            Cb2 = []
            for col in (0, 1):
                Qc = np.array([l2(g[gc == col].mean(0)) if (gc == col).any() else np.zeros(g.shape[1]) for g, gc in zip(G, GC)])
                nc = np.array([(gc == col).sum() for gc in GC], float); Cb2.append(Cb[col] + ((P * (a.wr * nc)[:, None]).T @ Qc))
            S = score(Cs + Wt @ Qm, Cb2)
        return z(S)
    kg = []
    for tg in a.t2_kg.split(','):
        f = np.load(f'{K}/c1S_{sp}_T2_{tg}.npz', allow_pickle=True); assert (f['up'] == up).all() and (f['qid'] == qid).all()
        kg.append(refine(f['Ec'], f['Et']))
    bs = []
    for tags in a.t2_groups.split(';'):
        Es = [np.load(f'{W}/idemb_{x}.npz') for x in tags.split(',')]
        Ec = l2(np.concatenate([l2(E[f'candidates2_{sp}']) for E in Es], 1)); Et = l2(np.concatenate([l2(E[f'test2_{sp}']) for E in Es], 1))
        bs.append(refine(Ec, Et))
    S = (1 - a.t2_kgw) * z(np.mean(bs, 0)) + a.t2_kgw * z(np.mean(kg, 0))
    if a.dump: np.savez(f'{K}/{a.dump}_{sp}.npz', S=S, up=up, q=q)
    return [[qid[i]] + list(up[r]) for i, r in enumerate(np.argsort(-S, 1)[:, :5])]

rows = task1('public') + task1('private') + task2('public') + task2('private')
df = pd.DataFrame(rows, columns=['question_id', 'top_1', 'top_2', 'top_3', 'top_4', 'top_5'])
s = pd.read_csv(f'{DATA}/tests/sample_submission_player_v2.csv')
assert len(df) == len(s) and df.question_id.is_unique and set(df.question_id) == set(s.question_id)
assert (df.iloc[:, 1:].nunique(axis=1) == 5).all()
if a.out: df.to_csv(a.out, index=False); print('saved', a.out, df.shape)
