import numpy as np, numba as nb, sys, time
from goeng import NB, libs_of
from config import WORK as W
HB = 1 << 20

OFF3 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
OFF5 = OFF3 + [(-2, 0), (2, 0), (0, -2), (0, 2), (-2, -1), (-2, 1), (2, -1), (2, 1), (-1, -2), (1, -2), (-1, 2), (1, 2)]
def syms(offs):
    T = []
    for t in range(8):
        m = []
        for (dx, dy) in offs:
            a, b = dx, dy
            if t & 1: a, b = b, a
            if t & 2: a = -a
            if t & 4: b = -b
            m.append(offs.index((a, b)))
        T.append(m)
    return np.array(T, np.int32)
S3 = syms(OFF3); S5 = syms(OFF5)
O3 = np.array(OFF3, np.int32); O5 = np.array(OFF5, np.int32)

@nb.njit(cache=True)
def canon(vals, S, base):
    best = -1
    for t in range(8):
        h = 0
        for j in range(len(vals)):
            h = h * base + vals[S[t, j]]
        if best < 0 or h < best: best = h
    return best

@nb.njit(cache=True)
def run(off, col, crd, NB, O3, O5, S3, S5, t3, t5):
    board = np.zeros(361, np.int8)
    mark = np.zeros(361, np.int64); lmark = np.zeros(361, np.int64)
    stk = np.zeros(400, np.int32); grp = np.zeros(400, np.int32); stamp = 1
    v3 = np.zeros(8, np.int64); v5 = np.zeros(20, np.int64)
    for g in range(len(off) - 1):
        board[:] = 0
        for i in range(off[g], off[g + 1]):
            c = crd[i]; k = i - off[g]
            if c >= 361 or board[c] != 0:
                t3[i] = -1; t5[i] = -1; continue
            me = 1 if col[i] == 0 else 2; op = 3 - me
            x0 = c // 19; y0 = c % 19
            # 3x3 with liberties: 0 empty,1 off,2-4 own libs1/2/3+,5-7 opp
            for j in range(8):
                x = x0 + O3[j, 0]; y = y0 + O3[j, 1]
                if x < 0 or x > 18 or y < 0 or y > 18: v3[j] = 1
                else:
                    p = x * 19 + y; v = board[p]
                    if v == 0: v3[j] = 0
                    else:
                        stamp += 1
                        lb, sz = libs_of(board, p, mark, lmark, stamp, stk, grp, NB)
                        lb = min(lb, 3)
                        v3[j] = (1 + lb) if v == me else (4 + lb)
            for j in range(20):
                x = x0 + O5[j, 0]; y = y0 + O5[j, 1]
                if x < 0 or x > 18 or y < 0 or y > 18: v5[j] = 3
                else:
                    v = board[x * 19 + y]
                    v5[j] = 0 if v == 0 else (1 if v == me else 2)
            ph = 0 if k < 40 else (1 if k < 120 else 2)
            h3 = canon(v3, S3, 8)
            h5 = canon(v5, S5, 4)
            # edge distance bucket
            ed = min(min(x0, 18 - x0), min(y0, 18 - y0)); ed = min(ed, 4)
            t3[i] = ((h3 * 5 + ed) * 3 + ph) * 2654435761 % 1048576
            t5[i] = ((h5 * 5 + ed) * 3 + ph) * 40503 % 1048576
            # play move
            board[c] = me
            for j in range(4):
                r = NB[c, j]
                if r < 0: break
                if board[r] == op:
                    stamp += 1
                    lb, sz = libs_of(board, r, mark, lmark, stamp, stk, grp, NB)
                    if lb == 0:
                        for t in range(sz): board[grp[t]] = 0
            stamp += 1
            lb, sz = libs_of(board, c, mark, lmark, stamp, stk, grp, NB)
            if lb == 0:
                for t in range(sz): board[grp[t]] = 0

if __name__ == '__main__':
    name = sys.argv[1]
    z = np.load(f'{W}/{name}_moves.npz', allow_pickle=True)
    off = z['off']; col = z['col']; crd = z['crd'].astype(np.int32)
    t3 = np.zeros(len(crd), np.int32); t5 = np.zeros(len(crd), np.int32)
    t = time.time(); N = len(off) - 1; step = 50000
    for a in range(0, N, step):
        b = min(N, a + step); s, e = off[a], off[b]
        run(off[a:b + 1] - s, col[s:e], crd[s:e], NB, O3, O5, S3, S5, t3[s:e], t5[s:e])
        if a % 200000 == 0: print(a, time.time() - t, flush=True)
    np.save(f'{W}/{name}_t3.npy', t3); np.save(f'{W}/{name}_t5.npy', t5)
