import csv, re, numpy as np, pandas as pd
from config import DATA, WORK
csv.field_size_limit(10**9)
RANKS = ['D','C','B','A','1D','2D','3D','4D','5D','6D']
MV = re.compile(r';([BW])\[([a-s]{2})?\]')
HD = re.compile(r'HD\[(\d+)\]')
AB = re.compile(r'AB((?:\[[a-s]{2}\])+)')

def enc(s):
    m = MV.findall(s)
    col = np.fromiter((c == 'W' for c, _ in m), dtype=np.int8, count=len(m))
    crd = np.fromiter(((ord(p[0]) - 97) * 19 + (ord(p[1]) - 97) if p else 361 for _, p in m), dtype=np.int16, count=len(m))
    h = HD.search(s); hd = int(h.group(1)) if h else 0
    ab = AB.search(s); nab = ab.group(1).count('[') if ab else 0
    return col, crd, hd, nab

def run(sgfs):
    import multiprocessing as mp
    with mp.get_context('fork').Pool(16) as p:
        res = p.map(enc, sgfs, chunksize=2000)
    lens = np.array([len(r[1]) for r in res], dtype=np.int64)
    off = np.zeros(len(res) + 1, dtype=np.int64); off[1:] = np.cumsum(lens)
    col = np.concatenate([r[0] for r in res]); crd = np.concatenate([r[1] for r in res])
    hd = np.array([r[2] for r in res], dtype=np.int16); nab = np.array([r[3] for r in res], dtype=np.int16)
    return off, col, crd, hd, nab

if __name__ == '__main__':
    meta = []; sgfs = []
    for ri, r in enumerate(RANKS):
        for row in csv.DictReader(open(f'{DATA}/training/train_{r}.csv')):
            meta.append((row['player_id'], ri, row['color'] == 'W')); sgfs.append(row['sgf_content'])
    off, col, crd, hd, nab = run(sgfs); del sgfs
    pid = pd.Series([m[0] for m in meta]).astype('category')
    np.savez(f'{WORK}/train_moves.npz', off=off, col=col, crd=crd, hd=hd, nab=nab,
             rank=np.array([m[1] for m in meta], np.int8), pcol=np.array([m[2] for m in meta], np.int8),
             player=pid.cat.codes.values.astype(np.int32))
    print('train', len(meta), flush=True)
    for f in ['candidates_public', 'candidates_private', 'candidates2_public', 'candidates2_private']:
        d = pd.read_csv(f'{DATA}/tests/player_identification_{f}.csv', dtype=str)
        off, col, crd, hd, nab = run(list(d.sgf_content))
        np.savez(f'{WORK}/{f}_moves.npz', off=off, col=col, crd=crd, hd=hd, pcol=(d.color == 'W').values.astype(np.int8),
                 pid=d.player_id.values.astype(str), gid=d.game_id.values.astype(str))
        print(f, len(d), flush=True)
    for f in ['test_public', 'test_private', 'test2_public', 'test2_private']:
        d = pd.read_csv(f'{DATA}/tests/player_identification_{f}.csv', dtype=str, keep_default_na=False)
        s = []; q = []; pc = []
        for qi, r in d.iterrows():
            for i in range(1, int(r.num_games) + 1): s.append(r[f'sgf_{i}']); q.append(qi); pc.append(r[f'color_{i}'] == 'W')
        off, col, crd, hd, nab = run(s)
        np.savez(f'{WORK}/{f}_moves.npz', off=off, col=col, crd=crd, hd=hd, q=np.array(q, np.int32), pcol=np.array(pc, np.int8), qid=d.question_id.values.astype(str))
        print(f, len(s), flush=True)
