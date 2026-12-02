import numpy as np
from config import WORK as W
z = np.load(f'{W}/train_moves.npz'); player = z['player']; pcol = z['pcol']; rank = z['rank']
up = np.unique(player); vrng = np.random.default_rng(123)
val_players = np.sort(vrng.choice(up, len(up) // 5, replace=False))
def make_tasks(seed=0):
    rng = np.random.default_rng(seed)
    tasks = {}
    # T1: candidates with 100 black games, queries 5/10/15/20 black (disjoint)
    cands = [p for p in val_players if ((player == p) & (pcol == 0)).sum() >= 120]
    rng.shuffle(cands); cands = cands[:400]
    cg = []; qs = []
    for ci, p in enumerate(cands):
        g = np.where((player == p) & (pcol == 0))[0]; rng.shuffle(g)
        cg.append(g[:100]); rest = g[100:]
        qs.append((ci, rest))
    Q = []
    for j, k in enumerate(np.repeat([5, 10, 15, 20], 100)):
        ci = rng.integers(len(cands)); rest = qs[ci][1]; Q.append((ci, rng.choice(rest, min(k, len(rest)), replace=False)))
    tasks['T1'] = (cg, Q)
    # T2: 600 candidates with 10 games (any color), 400 queries of 1/2/3/5 games
    cands2 = [p for p in val_players if (player == p).sum() >= 20]
    rng.shuffle(cands2); cands2 = cands2[:600]
    cg2 = []; rest2 = []
    for p in cands2:
        g = np.where(player == p)[0]; rng.shuffle(g); cg2.append(g[:10]); rest2.append(g[10:])
    Q2 = []
    for k in np.repeat([1, 2, 3, 5], 100):
        ci = rng.integers(len(cands2)); Q2.append((ci, rng.choice(rest2[ci], k, replace=False)))
    tasks['T2'] = (cg2, Q2)
    return tasks
def score(S, Q):
    # S: [nq, ncand] similarity; Q list of (true_ci, games)
    sc = []
    for i, (ci, _) in enumerate(Q):
        r = (S[i] > S[i, ci]).sum()
        sc.append(np.exp(-r) if r < 5 else 0.0)
    return np.mean(sc), np.mean([ (S[i] > S[i, ci]).sum() == 0 for i, (ci, _) in enumerate(Q)])
