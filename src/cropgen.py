import numpy as np, numba as nb, sys, os, time
from config import WORK as W
T = int(os.environ.get('T', 128)); R = 5; K = 2 * R + 1
NBR = np.zeros((361, 4), np.int32) - 1
for p in range(361):
    x, y = divmod(p, 19); j = 0
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        if 0 <= x + dx < 19 and 0 <= y + dy < 19: NBR[p, j] = (x + dx) * 19 + y + dy; j += 1

@nb.njit(cache=True)
def libs(board, p, NBR, mark, lmark, stamp, stk, grp):
    c = board[p]; n = 1; stk[0] = p; mark[p] = stamp; size = 0; lb = 0
    while n > 0:
        n -= 1; q = stk[n]; grp[size] = q; size += 1
        for j in range(4):
            r = NBR[q, j]
            if r < 0: break
            v = board[r]
            if v == c:
                if mark[r] != stamp: mark[r] = stamp; stk[n] = r; n += 1
            elif v == 0:
                if lmark[r] != stamp: lmark[r] = stamp; lb += 1
    return lb, size

@nb.njit(parallel=True, cache=True)
def gen(off, col, crd, NBR, out):
    N = len(off) - 1
    for g in nb.prange(N):
        board = np.zeros(361, np.int8); mark = np.zeros(361, np.int64); lmark = np.zeros(361, np.int64)
        libc = np.zeros(361, np.int8); libst = np.zeros(361, np.int64)
        stk = np.zeros(400, np.int32); grp = np.zeros(400, np.int32); stamp = 1
        s = off[g]; e = off[g + 1]
        for i in range(s, e):
            t = i - s
            c = crd[i]; me = 1 if col[i] == 0 else 2; op = 3 - me
            if t < out.shape[1]:
                if c >= 361:
                    for a in range(out.shape[2]): out[g, t, a] = 1
                else:
                    x0 = c // 19; y0 = c % 19; stamp += 1; cur = stamp
                    for dx in range(-5, 6):
                        for dy in range(-5, 6):
                            x = x0 + dx; y = y0 + dy; a = (dx + 5) * 11 + (dy + 5)
                            if x < 0 or x > 18 or y < 0 or y > 18: out[g, t, a] = 1
                            else:
                                p = x * 19 + y; v = board[p]
                                if v == 0: out[g, t, a] = 0
                                else:
                                    if libst[p] != cur:
                                        stamp += 1
                                        lb, sz = libs(board, p, NBR, mark, lmark, stamp, stk, grp)
                                        lb = min(lb, 3)
                                        for q in range(sz): libc[grp[q]] = lb; libst[grp[q]] = cur
                                    out[g, t, a] = (1 + libc[p]) if v == me else (4 + libc[p])
            if c >= 361 or board[c] != 0: continue
            board[c] = me
            for j in range(4):
                r = NBR[c, j]
                if r < 0: break
                if board[r] == op:
                    stamp += 1
                    lb, sz = libs(board, r, NBR, mark, lmark, stamp, stk, grp)
                    if lb == 0:
                        for q in range(sz): board[grp[q]] = 0
            stamp += 1
            lb, sz = libs(board, c, NBR, mark, lmark, stamp, stk, grp)
            if lb == 0:
                for q in range(sz): board[grp[q]] = 0

if __name__ == '__main__':
    name = sys.argv[1]
    z = np.load(f'{W}/{name}_moves.npz', allow_pickle=True)
    off = z['off']; col = z['col']; crd = z['crd'].astype(np.int32); N = len(off) - 1
    out = np.lib.format.open_memmap(f'{W}/{name}_crop{T}.npy', mode='w+', dtype=np.uint8, shape=(int(N), T, K * K))
    t0 = time.time(); step = 50000
    for a in range(0, N, step):
        b = min(N, a + step); buf = np.zeros((b - a, T, K * K), np.uint8)
        gen(off[a:b + 1] - off[a], col[off[a]:off[b]], crd[off[a]:off[b]], NBR, buf); out[a:b] = buf
        if a % 200000 == 0: print(a, time.time() - t0, flush=True)
    out.flush(); print('done', name, time.time() - t0, flush=True)
