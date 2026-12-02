import numpy as np, numba as nb, sys
from config import WORK as W
NB = np.zeros((361, 4), np.int32) - 1
for p in range(361):
    x, y = divmod(p, 19); j = 0
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        if 0 <= x + dx < 19 and 0 <= y + dy < 19: NB[p, j] = (x + dx) * 19 + y + dy; j += 1
N8 = np.zeros((361, 8), np.int32) - 1
for p in range(361):
    x, y = divmod(p, 19); j = 0
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if (dx or dy) and 0 <= x + dx < 19 and 0 <= y + dy < 19: N8[p, j] = (x + dx) * 19 + y + dy; j += 1

PER = 40; NFE = PER * 2 * 3 + 10

@nb.njit(cache=True)
def group_libs(board, p, mark, stamp, stack, NB):
    # returns (libs, size); fills stack[0:size] with group stones
    c = board[p]; n = 0; size = 0; libs = 0
    stack[0] = p; n = 1; mark[p] = stamp; size = 0
    libmark_stamp = stamp
    while n > 0:
        n -= 1; q = stack[n]
        stack2_pos = size
        size += 1
        for j in range(4):
            r = NB[q, j]
            if r < 0: break
            if board[r] == c and mark[r] != stamp:
                mark[r] = stamp; stack[n] = r; n += 1
    return size

@nb.njit(cache=True)
def libs_of(board, p, mark, lmark, stamp, stk, grp, NB):
    c = board[p]; n = 1; stk[0] = p; mark[p] = stamp; size = 0; libs = 0
    while n > 0:
        n -= 1; q = stk[n]; grp[size] = q; size += 1
        for j in range(4):
            r = NB[q, j]
            if r < 0: break
            v = board[r]
            if v == c:
                if mark[r] != stamp:
                    mark[r] = stamp; stk[n] = r; n += 1
            elif v == 0:
                if lmark[r] != stamp:
                    lmark[r] = stamp; libs += 1
    return libs, size

@nb.njit(cache=True)
def run_games(off, col, crd, pcol, NB, N8, out):
    board = np.zeros(361, np.int8)
    mark = np.zeros(361, np.int64); lmark = np.zeros(361, np.int64)
    stk = np.zeros(400, np.int32); grp = np.zeros(400, np.int32)
    stamp = 1
    for g in range(len(off) - 1):
        board[:] = 0
        s = off[g]; e = off[g + 1]
        caps = np.zeros(2, np.int32)
        for i in range(s, e):
            k = i - s
            c = crd[i]
            me = 1 if col[i] == 0 else 2
            op = 3 - me
            side = 0 if col[i] == pcol[g] else 1
            ph = 0 if k < 60 else (1 if k < 150 else 2)
            base = (side * 3 + ph) * PER
            if c >= 361 or board[c] != 0:
                continue
            # threat: own groups adjacent to opponent's last move in atari (before my move)
            threat = 0
            if i > s and crd[i - 1] < 361:
                lp = crd[i - 1]
                for j in range(4):
                    r = NB[lp, j]
                    if r < 0: break
                    if board[r] == me:
                        stamp += 1
                        lb, sz = libs_of(board, r, mark, lmark, stamp, stk, grp, NB)
                        if lb == 1: threat = r + 1
            # neighbor counts and nearest stone
            own8 = 0; opp8 = 0
            for j in range(8):
                r = N8[c, j]
                if r < 0: break
                if board[r] == me: own8 += 1
                elif board[r] == op: opp8 += 1
            near = 4
            if own8 + opp8 > 0: near = 1
            else:
                x0 = c // 19; y0 = c % 19
                for d in range(2, 4):
                    found = False
                    for x in range(max(0, x0 - d), min(19, x0 + d + 1)):
                        for y in range(max(0, y0 - d), min(19, y0 + d + 1)):
                            if board[x * 19 + y] != 0: found = True
                    if found:
                        near = d; break
            board[c] = me
            # captures
            cap = 0; atari_given = 0
            for j in range(4):
                r = NB[c, j]
                if r < 0: break
                if board[r] == op:
                    stamp += 1
                    lb, sz = libs_of(board, r, mark, lmark, stamp, stk, grp, NB)
                    if lb == 0:
                        for t in range(sz): board[grp[t]] = 0
                        cap += sz
            for j in range(4):
                r = NB[c, j]
                if r < 0: break
                if board[r] == op:
                    stamp += 1
                    lb, sz = libs_of(board, r, mark, lmark, stamp, stk, grp, NB)
                    if lb == 1: atari_given += 1
            stamp += 1
            mylib, mysz = libs_of(board, c, mark, lmark, stamp, stk, grp, NB)
            if mylib == 0:  # suicide (shouldn't happen)
                for t in range(mysz): board[grp[t]] = 0
            caps[side] += cap
            # features
            out[g, base + (0 if cap == 0 else (1 if cap == 1 else (2 if cap <= 3 else 3)))] += 1
            out[g, base + 4 + min(max(mylib, 1), 4) - 1] += 1
            out[g, base + 8 + min(atari_given, 2)] += 1
            if threat == 0:
                out[g, base + 11] += 1
            else:
                tp = threat - 1
                if board[tp] != me:
                    out[g, base + 13] += 1
                else:
                    stamp += 1
                    lb, sz = libs_of(board, tp, mark, lmark, stamp, stk, grp, NB)
                    out[g, base + (12 if lb >= 2 else 13)] += 1
            out[g, base + 14 + own8] += 1
            out[g, base + 23 + opp8] += 1
            out[g, base + 32 + near - 1] += 1
            out[g, base + 36 + (0 if mysz == 1 else (1 if mysz <= 3 else (2 if mysz <= 7 else 3)))] += 1
        # end-of-game: stones and simple area
        pc = 1 if pcol[g] == 0 else 2
        ps = 0; os_ = 0; pa = 0; oa = 0
        for p in range(361):
            v = board[p]
            if v == pc: ps += 1
            elif v != 0: os_ += 1
            else:
                a = 0; b = 0
                for j in range(4):
                    r = NB[p, j]
                    if r < 0: break
                    if board[r] == pc: a += 1
                    elif board[r] != 0: b += 1
                if a > 0 and b == 0: pa += 1
                elif b > 0 and a == 0: oa += 1
        B = PER * 6
        out[g, B + 0] = ps; out[g, B + 1] = os_; out[g, B + 2] = pa; out[g, B + 3] = oa
        out[g, B + 4] = caps[0]; out[g, B + 5] = caps[1]

if __name__ == '__main__':
    name = sys.argv[1]
    z = np.load(f'{W}/{name}_moves.npz', allow_pickle=True)
    off = z['off']; col = z['col']; crd = z['crd'].astype(np.int32); pcol = z['pcol']
    N = len(off) - 1
    out = np.zeros((N, NFE), np.int16)
    import time; t = time.time()
    step = 20000
    for a in range(0, N, step):
        b = min(N, a + step)
        o = np.zeros((b - a, NFE), np.int32)
        run_games(off[a:b + 1] - off[a], col[off[a]:off[b]], crd[off[a]:off[b]], pcol[a:b], NB, N8, o)
        out[a:b] = o
        if a % 100000 == 0: print(a, time.time() - t, flush=True)
    np.save(f'{W}/{name}_G.npy', out)
