# AI CUP 2026 圍棋競賽一：從圍棋棋譜集辨識玩家

## 環境

- Ubuntu 24.04、Python 3.14、CUDA 13.2、1× NVIDIA H100 80GB、記憶體 251GB
- 安裝：

```bash
pip install -r requirements.txt
git clone --branch v1.18.2 --depth 1 https://github.com/lightvector/KataGo.git
mkdir -p models   # 下載 KataGo v1.15.0 release 的 b18c384nbt-humanv0.ckpt 放到 models/
python KataGo/python/migrate_defaultdict_to_dict.py -checkpoint models/b18c384nbt-humanv0.ckpt
```

## 資料

```
data/training/train_{D,C,B,A,1D,2D,3D,4D,5D,6D}.csv           # 官方訓練資料
data/tests/player_identification_{candidates,candidates2,test,test2}_{public,private}.csv
data/tests/sample_submission_player_v2.csv
```

路徑可用環境變數 `DATA_DIR`、`WORK_DIR`、`KATAGO_PY`、`KATAGO_CKPT` 覆寫（見 `src/config.py`）。

## 執行

```bash
bash run.sh   # 輸出 submission.csv
```

## 模組

| 檔案 | 輸入 | 輸出（`work/`） |
|---|---|---|
| `parse.py` | 官方 csv | `{set}_moves.npz`（著手序列、顏色、讓子、玩家/題目索引） |
| `feats.py`, `goeng.py` | `{set}_moves.npz` | `{set}_F.npy`, `{set}_G.npy`（棋局統計特徵） |
| `pattern.py` | 同上 | `{set}_t3.npy`, `{set}_t5.npy`（3×3/5×5 局部型雜湊） |
| `cropgen.py` | 同上 | `{set}_crop128.npy`（前 128 手 11×11 局部盤面） |
| `make_aux.py` | `train_moves.npz`, `aux_gids.npz` | `kgq/ext1/ext2_moves.npz`（輔助訓練對局） |
| `kg_extract.py` | `{set}_moves.npz`, KataGo | `kg/{set}_vm.npy, _vp.npy, _meta.npz`（凍結 KataGo 逐手特徵） |
| `seqnet.py` | 上述特徵 | `seqnet_{tag}.pt`, `idemb_{tag}.npz`（Transformer 對局嵌入） |
| `seqnet3.py` | 上述特徵 + crop | `seqnet3_{tag}.pt`, `idemb_{tag}.npz`（加局部 CNN；`TRANS=1` 將候選者加入分類） |
| `kg_head.py` | `kg/*` | `kg/c1S_{split}_{T1,T2}_{tag}.npz`（候選/題目嵌入與相似度） |
| `blend.py` | `idemb_*`, `kg/c1S_*` | 提交檔；`--dump` 輸出任務二分數 |
| `pseudo.py` | `--dump` 分數 | `kg/tpl_{split}.npz`（高信心偽標籤） |

## 重現

- 最終提交用到的所有模型和參數都寫在 `run.sh` 裡，照著跑就能重現整個流程。
- 重新訓練的模型會和我們的有些微差異（部分模型沒有固定亂數種子，GPU 計算也有小誤差），所以分數會很接近，但不會完全一樣。
- 最後一步 `blend.py` 只是把各模型的結果合併，沒有任何隨機性。只要拿到同一批模型輸出，產生的提交檔就會一模一樣。
- `aux_gids.npz` 存的是我們從訓練資料中挑出來做輔助訓練的棋譜編號，`make_aux.py` 會照這份清單把棋譜取出來。
