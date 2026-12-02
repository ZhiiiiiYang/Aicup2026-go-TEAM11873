import numpy as np
from config import ROOT, WORK
z = np.load(f'{WORK}/train_moves.npz'); A = np.load(f'{ROOT}/aux_gids.npz'); off = z['off']
for name in ['kgq', 'ext1', 'ext2']:
    g = A[name]; o2 = np.concatenate([[0], np.cumsum(np.diff(off)[g])])
    ix = np.concatenate([np.arange(off[i], off[i + 1]) for i in g])
    d = dict(off=o2, col=z['col'][ix], crd=z['crd'][ix], pcol=z['pcol'][g], gid=g, player=z['player'][g])
    if name != 'kgq': d['hd'] = z['hd'][g]
    np.savez(f'{WORK}/{name}_moves.npz', **d); print(name, len(g), flush=True)
