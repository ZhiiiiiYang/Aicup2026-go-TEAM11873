# usage: kg_extract.py NAME [NGAMES]  ->  WORK/kg/NAME_{vm,vp}.npy, NAME_meta.npz
import sys, os, json, numpy as np, torch, datetime, time, multiprocessing as mp
from config import WORK, KG, KATAGO_PY, KATAGO_CKPT
sys.path.insert(0, KATAGO_PY)
from katago.game.gamestate import GameState
from katago.game.features import Features
from katago.game.board import Board
from katago.game.sgfmetadata import SGFMetadata
MAXT = 400
name = sys.argv[1]; outp = f'{KG}/{name}'
z = np.load(f'{WORK}/{name}_moves.npz', allow_pickle=True); off = z['off']; col = z['col']; crd = z['crd']
hd = z['hd'] if 'hd' in z.files else np.zeros(len(off) - 1, np.int16)
NG = len(off) - 1 if len(sys.argv) < 3 else int(sys.argv[2])
L = np.minimum(np.diff(off)[:NG], MAXT); poff = np.concatenate([[0], np.cumsum(L)]).astype(np.int64); NPOS = int(poff[-1])
CFG = None
def winit():
    torch.set_num_threads(1)
_LC = {}
_orig_iter = Features.iterLadders
def _cached_iter(self, board, f):
    k = (board.zobrist, board.pla)
    r = _LC.get(k)
    if r is None:
        r = []; _orig_iter(self, board, lambda loc, pos, wm: r.append((loc, pos, list(wm)))); _LC[k] = r
    for loc, pos, wm in r: f(loc, pos, wm)
Features.iterLadders = _cached_iter
def feat_game(g):
    _LC.clear()
    meta = SGFMetadata(inverseBRank=9, inverseWRank=9, bIsHuman=True, wIsHuman=True, gameRatednessIsUnknown=True, tcIsUnknown=False, tcIsByoYomi=True, mainTimeSeconds=1200, periodTimeSeconds=30, byoYomiPeriods=5, gameDate=datetime.date(2020, 3, 1), source=SGFMetadata.SOURCE_KGS)
    rules = dict(GameState.RULES_JAPANESE); rules['whiteKomi'] = 0.5 if hd[g] > 0 else 6.5
    gs = GameState(19, rules); feats = Features(CFG, 19)
    T = int(L[g]); B = np.zeros((T, 22, 361), np.uint8); G = np.zeros((T, 19), np.float32); M = np.zeros((T, 192), np.float32); idx = np.zeros(T, np.int16)
    for t in range(T):
        c = int(crd[off[g] + t]); pla = Board.BLACK if col[off[g] + t] == 0 else Board.WHITE
        gs.board.pla = pla
        b, gl = gs.get_input_features(feats)
        B[t] = b.reshape(22, 361) > 0.5 if b.shape[1] == 22 else b[0].transpose(2, 0, 1).reshape(22, 361) > 0.5
        G[t] = gl[0]; M[t, 0] = 0 if pla == Board.BLACK else 1
        if c < 361:
            x, y = c // 19, c % 19; idx[t] = y * 19 + x
            try: gs.play(pla, gs.board.loc(x, y))
            except Exception: pass
        else:
            idx[t] = 361; gs.play(pla, Board.PASS_LOC)
    return g, np.packbits(B, axis=None), G, M[:, 0].astype(np.int8), idx
if __name__ == '__main__':
    from katago.train.load_model import load_model
    from katago.train.model_pytorch import ExtraOutputs
    dev = 'cuda'
    model, _, _ = load_model(KATAGO_CKPT, use_swa=False, device=dev, pos_len=19, verbose=False)
    model.eval(); CFG = json.loads(json.dumps(model.config))
    _meta = SGFMetadata(inverseBRank=9, inverseWRank=9, bIsHuman=True, wIsHuman=True, gameRatednessIsUnknown=True, tcIsUnknown=False, tcIsByoYomi=True, mainTimeSeconds=1200, periodTimeSeconds=30, byoYomiPeriods=5, gameDate=datetime.date(2020, 3, 1), source=SGFMetadata.SOURCE_KGS)
    MROWS = np.array([_meta.get_metadata_row(nextPlayer=Board.BLACK, boardArea=361), _meta.get_metadata_row(nextPlayer=Board.WHITE, boardArea=361)], np.float32)
    from numpy.lib.format import open_memmap
    VM = open_memmap(outp + '_vm.npy', 'w+', np.float16, (NPOS, 384)); VP = open_memmap(outp + '_vp.npy', 'w+', np.float16, (NPOS, 384))
    SC = np.zeros((NPOS, 4), np.float32)
    nw = int(os.environ.get('NW', '24')); BS = 1024
    buf = []; nb = 0; t0 = time.time(); done = 0
    def flush(buf):
        B = np.concatenate([np.unpackbits(b[1])[:len(b[4]) * 22 * 361].reshape(-1, 22, 361) for b in buf]); G = np.concatenate([b[2] for b in buf]); M = MROWS[np.concatenate([b[3] for b in buf]).astype(np.int64)]; I = np.concatenate([b[4] for b in buf]).astype(np.int64)
        pos = np.concatenate([poff[b[0]] + np.arange(len(b[4])) for b in buf])
        for a in range(0, len(B), BS):
            bi = torch.from_numpy(B[a:a + BS]).to(dev).float().view(-1, 22, 19, 19); gi = torch.from_numpy(G[a:a + BS]).to(dev); mi = torch.from_numpy(M[a:a + BS]).to(dev)
            eo = ExtraOutputs(['trunkfinal'])
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(bi, gi, input_meta=mi, extra_outputs=eo)
                po = model.postprocess_output(out)[0]
                pl = po[0][:, 0].float(); val = po[1].float()
                tr = eo.returned['trunkfinal'].float().view(len(bi), 384, 361)
            ii = torch.from_numpy(I[a:a + BS]).to(dev)
            lp = torch.log_softmax(pl, 1); p = lp.exp()
            vm = tr.gather(2, ii.clamp(max=360).view(-1, 1, 1).expand(-1, 384, 1)).squeeze(2)
            vp = tr.mean(2); vm = torch.where((ii == 361).view(-1, 1), vp, vm)
            sc = torch.stack([lp.gather(1, ii.view(-1, 1)).squeeze(1), -(p * lp).sum(1), p.max(1).values, torch.softmax(val, 1)[:, 0]], 1)
            pp = pos[a:a + BS]
            p0, p1 = pp[0], pp[-1] + 1; assert p1 - p0 == len(pp)
            VM[p0:p1] = vm.cpu().half().numpy(); VP[p0:p1] = vp.cpu().half().numpy(); SC[p0:p1] = sc.cpu().numpy()
    import threading, queue
    Qu = queue.Queue(maxsize=6)
    def consumer():
        while True:
            it = Qu.get()
            if it is None: break
            flush(it)
    th = threading.Thread(target=consumer); th.start()
    ctx = mp.get_context('fork')
    with ctx.Pool(nw, initializer=winit) as pool:
        cnt = 0
        for r in pool.imap(feat_game, range(NG), chunksize=4):
            buf.append(r); cnt += len(r[4])
            if cnt >= 8192:
                Qu.put(buf); done += cnt; buf = []; cnt = 0
                nb += 1
                if nb % 20 == 0: print(f'{done}/{NPOS} {done / (time.time() - t0):.0f} pos/s', flush=True)
        if buf: Qu.put(buf); done += cnt
        Qu.put(None); th.join()
    VM.flush(); VP.flush(); np.savez(outp + '_meta.npz', SC=SC, poff=poff, L=L)
    print('DONE', done, NPOS, time.time() - t0, flush=True)
