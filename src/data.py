import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "moment_detr/features"
ANN = ROOT / "moment_detr/data"

def load_jsonl(split):
    with open(ANN / f"highlight_{split}_release.jsonl") as f:
        return [json.loads(l) for l in f]

def load_video_feats(vids, t_max=75, normalize=True):
    """Trả về X (N, t_max, 512) float32 và mask (N, t_max) bool.
    Video ngắn hơn được pad 0, mask=False ở phần pad."""
    X = np.zeros((len(vids), t_max, 512), dtype=np.float32)
    mask = np.zeros((len(vids), t_max), dtype=bool)
    for i, v in enumerate(vids):
        x = np.load(FEAT / "clip_features" / f"{v}.npz")["features"].astype(np.float32)
        if normalize:
            x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
        t = min(len(x), t_max)
        X[i, :t] = x[:t]
        mask[i, :t] = True
    return X, mask

def load_text_pooled(qids, normalize=True):
    Q = np.stack([np.load(FEAT / "clip_text_features" / f"qid{q}.npz")["pooler_output"]
                  for q in qids]).astype(np.float32)
    if normalize:
        Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-8
    return Q