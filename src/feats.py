import numpy as np, sys
from config import WORK as W

def rel_bin(a, b):
    # displacement from coord a to coord b, clip +-6 -> 169 bins, 169 far, 170 pass/none
    ax, ay = a // 19, a % 19; bx, by = b // 19, b % 19
    dx = bx - ax; dy = by - ay
    far = (np.abs(dx) > 6) | (np.abs(dy) > 6)
    out = (dx + 6) * 13 + (dy + 6)
    out = np.where(far, 169, out)
    out = np.where((a >= 361) | (b >= 361) | (a < 0), 170, out)
    return out

def line_of(c):
    x, y = c // 19, c % 19
    return np.minimum(np.minimum(x, y), np.minimum(18 - x, 18 - y)).clip(0, 6)

O_POS, O_RO, O_RP, O_RS, O_LN, O_SC = 0, 361, 361 + 171, 361 + 342, 361 + 513, 361 + 513 + 56
NF = O_SC + 8

def build(z, g0, g1):
    off = z['off']; col = z['col']; crd = z['crd'].astype(np.int32); pcol = z['pcol']; hd = z['hd']
    s, e = off[g0], off[g1]
    n = g1 - g0
    L = np.diff(off[g0:g1 + 1])
    g = np.repeat(np.arange(n), L)
    k = np.arange(e - s) - np.repeat(off[g0:g1] - s, L)
    c = crd[s:e]; cl = col[s:e]
    isp = cl == pcol[g0:g1][g]
    prev = np.concatenate([[-1], c[:-1]]); prev = np.where(k >= 1, prev, -1)
    prev2 = np.concatenate([[-1, -1], c[:-2]]); prev2 = np.where(k >= 2, prev2, -1)
    F = np.zeros((n, NF), np.float32)
    def add(mask, idx):
        np.add.at(F, (g[mask], idx[mask]), 1)
    ispass = c >= 361
    add(isp & (k < 60) & ~ispass, O_POS + np.where(ispass, 0, c))
    add(isp, O_RO + rel_bin(prev, c))
    add(~isp, O_RP + rel_bin(prev, c))
    add(isp, O_RS + rel_bin(prev2, c))
    ph = np.digitize(k, [30, 80, 150])
    ln = line_of(np.where(ispass, 0, c))
    add(~ispass, O_LN + ((isp.astype(int) * 4 + ph) * 7 + ln))
    F[:, O_SC + 0] = L
    F[:, O_SC + 1] = hd[g0:g1]
    F[:, O_SC + 2] = pcol[g0:g1]
    F[:, O_SC + 3] = np.bincount(g[isp & ispass], minlength=n)
    F[:, O_SC + 4] = np.bincount(g[~isp & ispass], minlength=n)
    F[:, O_SC + 5] = np.bincount(g[isp], minlength=n)
    last = off[g0 + 1:g1 + 1] - 1 - s
    F[:, O_SC + 6] = isp[last] if len(last) else 0
    F[:, O_SC + 7] = (L % 2)
    return F

if __name__ == '__main__':
    name = sys.argv[1]
    z = dict(np.load(f'{W}/{name}_moves.npz', allow_pickle=True))
    N = len(z['off']) - 1
    out = np.zeros((N, NF), np.uint8)
    step = 50000
    for a in range(0, N, step):
        b = min(N, a + step)
        out[a:b] = np.minimum(build(z, a, b), 255).astype(np.uint8)
        print(a, flush=True)
    # store scalars that may exceed 255 separately
    np.save(f'{W}/{name}_F.npy', out)
    np.save(f'{W}/{name}_L.npy', np.diff(z['off']).astype(np.int16))
