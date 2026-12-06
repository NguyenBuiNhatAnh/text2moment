import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval import build_gallery
from src.metrics import r1_at_iou

ROOT = Path(__file__).resolve().parents[1]


def smooth(s, w):
    if w <= 1:
        return s
    sp = np.pad(s, w // 2, mode="edge")
    return np.convolve(sp, np.ones(w) / w, mode="valid")


def segments(mask):
    segs, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            segs.append((i, j)); i = j + 1
        else:
            i += 1
    return segs


def localize(s, dur, w, lam, fb=2):
    s2 = smooth(s, w)
    segs = segments(s2 >= s2.mean() + lam * s2.std())
    if not segs:
        a = int(s2.argmax()); segs = [(max(0, a - fb), min(len(s2) - 1, a + fb))]
    out = [[2.0 * a, float(min(2 * (b + 1), dur)), float(s2[a:b + 1].mean())] for a, b in segs]
    return sorted(out, key=lambda x: -x[2])


def fixed_window(s, dur, L):
    a = int(s.argmax()); st = max(0, a - L // 2)
    return [[2.0 * st, float(min(2 * (st + L), dur)), 1.0]]


ann, vids, vid2i, X, M, Q, gt_idx = build_gallery("val")
dev = set(json.load(open(ROOT / "results/split.json"))["dev"])
is_dev = np.array([d["vid"] in dev for d in ann])
G = [d["relevant_windows"] for d in ann]
dur = [d["duration"] for d in ann]
sims = []
for n in range(len(ann)):
    i = gt_idx[n]; T = int(M[i].sum())
    sims.append(X[i, :T] @ Q[n])


def sel(P, mask):
    return [p for p, m in zip(P, mask) if m]


def score(P, mask):
    return r1_at_iou(sel(P, mask), sel(G, mask))


def pick(cands):
    """cands: {name: P}. Chọn trên dev theo (R1@0.5, R1@0.7)."""
    dv = {n: score(P, is_dev) for n, P in cands.items()}
    best = max(dv, key=lambda n: (dv[n]["R1@0.5"], dv[n]["R1@0.7"]))
    return best, dv


# 1. Zero-shot: lưới (w, lam), chọn trên dev
zs = {f"w={w},lam={l}": [localize(s, d, w, l) for s, d in zip(sims, dur)]
      for w in (1, 3, 5) for l in (0, 0.25, 0.5, 0.75, 1.0)}
zs_best, zs_dev = pick(zs)
print("== zero-shot, DEV ==")
for n, r in zs_dev.items():
    print(f"{n:<16}{r}")
print("chọn trên dev:", zs_best)

# 2. Cửa sổ cố định: độ dài L (clip) chọn trên dev
fw = {f"L={L}": [fixed_window(s, d, L) for s, d in zip(sims, dur)] for L in (3, 5, 10, 15, 20)}
fw_best, fw_dev = pick(fw)
print("\n== cửa sổ cố định, DEV ==")
for n, r in fw_dev.items():
    print(f"{n:<8}{r}")
print("chọn trên dev:", fw_best)

# 3. Cả video và Moment-DETR
whole = [[[0.0, float(d), 1.0]] for d in dur]
md = {d["qid"]: d["pred_relevant_windows"] for d in map(json.loads, open(ROOT / "results/val_oracle_preds.jsonl"))}
mdP = [md[d["qid"]] for d in ann]

rows = {"Cả video làm một đoạn": whole,
        f"Cửa sổ cố định ({fw_best})": fw[fw_best],
        f"CLIP zero-shot ({zs_best})": zs[zs_best],
        "Moment-DETR (checkpoint)": mdP}
res = {n: score(P, ~is_dev) for n, P in rows.items()}
print("\n== TEST (video đúng, oracle) ==")
for n, r in res.items():
    print(f"{n:<42}{r}")
json.dump({"test": res, "zs_dev": zs_dev, "fw_dev": fw_dev}, open(ROOT / "results/loc_baselines.json", "w"), indent=2)

# 4. Ghi dự đoán zero-shot (toàn val) để chấm mAP bằng eval.py
with open(ROOT / "results/val_zeroshot_preds.jsonl", "w") as f:
    for d, P, s in zip(ann, zs[zs_best], sims):
        f.write(json.dumps(dict(qid=d["qid"], query=d["query"], vid=d["vid"],
                                pred_relevant_windows=P,
                                pred_saliency_scores=[round(float(e), 4) for e in smooth(s, int(zs_best.split(",")[0][2:]))])) + "\n")
print("saved results/val_zeroshot_preds.jsonl")
