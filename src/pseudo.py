# usage: pseudo.py DUMP [THR]  ->  WORK/kg/tpl_{split}.npz
import numpy as np, sys
from config import KG
PRE = sys.argv[1]; thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.7
for sp in ['public', 'private']:
    d = np.load(f'{KG}/{PRE}_{sp}.npz', allow_pickle=True); S = d['S']; q = d['q']
    Z = (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True); P = np.exp((Z - Z.max(1, keepdims=True)) / 0.1); P /= P.sum(1, keepdims=True)
    conf = P.max(1); pred = P.argmax(1); games = []; cls = []
    for i in np.where(conf >= thr)[0]:
        for j in np.where(q == i)[0]: games.append(j); cls.append(pred[i])
    np.savez(f'{KG}/tpl_{sp}.npz', games=np.array(games), cls=np.array(cls)); print(sp, 'queries', (conf >= thr).sum(), 'games', len(games))
