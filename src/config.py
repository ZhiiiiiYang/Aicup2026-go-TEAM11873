import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get('DATA_DIR', os.path.join(ROOT, 'data'))
WORK = os.environ.get('WORK_DIR', os.path.join(ROOT, 'work'))
KG = os.path.join(WORK, 'kg')
KATAGO_PY = os.environ.get('KATAGO_PY', os.path.join(ROOT, 'KataGo', 'python'))
KATAGO_CKPT = os.environ.get('KATAGO_CKPT', os.path.join(ROOT, 'models', 'b18c384nbt-humanv0.ckpt'))
os.makedirs(KG, exist_ok=True)
