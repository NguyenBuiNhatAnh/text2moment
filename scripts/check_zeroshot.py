import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval import build_gallery
from src.zeroshot import smooth, localize
from src.metrics import best_iou, top1_span

ROOT = Path(__file__).resolve().parents[1]
W, LAM = 3, 0.25
ann, vids, vid2i, X, M, Q, gt_idx = build_gallery("val")
dev = set(json.load(open(ROOT / "results/split.json"))["dev"])
test = np.array([d["vid"] not in dev for d in ann])
G = [d["relevant_windows"] for d in ann]
dur = [d["duration"] for d in ann]
md = {d["qid"]: d["pred_relevant_windows"] for d in map(json.loads, open(ROOT / "results/val_oracle_preds.jsonl"))}

zs, mdp, fallback = [], [], 0
for n, d in enumerate(ann):
    i = gt_idx[n]; T = int(M[i].sum()); s = X[i, :T] @ Q[n]
    s2 = smooth(s, W)
    fallback += int(not (s2 >= s2.mean() + LAM * s2.std()).any())
    zs.append(localize(s, dur[n], W, LAM)); mdp.append(md[d["qid"]])

iz = np.array([best_iou(top1_span(p), g) for p, g in zip(zs, G)])
im = np.array([best_iou(top1_span(p), g) for p, g in zip(mdp, G)])
idx = np.where(test)[0]

# 1. Bootstrap: chênh R1 zero-shot - Moment-DETR trên test
rng = np.random.RandomState(0)
for thr in (0.5, 0.7):
    dd = []
    for _ in range(2000):
        b = rng.choice(idx, len(idx))
        dd.append(((iz[b] >= thr).mean() - (im[b] >= thr).mean()) * 100)
    lo, hi = np.percentile(dd, [2.5, 97.5])
    print(f"ΔR1@{thr} (zero-shot - Moment-DETR): {np.mean(dd):+.2f}, 95% CI [{lo:.2f}, {hi:.2f}]")

# 2. Số query dùng nhánh dự phòng (không clip nào vượt ngưỡng)
print(f"\nnhánh dự phòng: {fallback}/{len(ann)} query")

# 3. Độ dài đoạn dự đoán so với GT (test)
pl = [top1_span(zs[k])[1] - top1_span(zs[k])[0] for k in idx]
ml = [top1_span(mdp[k])[1] - top1_span(mdp[k])[0] for k in idx]
gl_all = np.array([np.mean([e - s for s, e in g]) for g in G])
print(f"độ dài trung vị (s): GT {np.median(gl_all[idx]):.0f} | zero-shot {np.median(pl):.0f} | Moment-DETR {np.median(ml):.0f}")

# 4. Theo độ dài đoạn đích (test): short <=10s, middle 10-30s, long >30s
groups = {"short (<=10s)": gl_all <= 10, "middle (10-30s)": (gl_all > 10) & (gl_all <= 30), "long (>30s)": gl_all > 30}
print("\nR1@0.5 theo độ dài đoạn đích (test):")
for name, m in groups.items():
    k = np.where(test & m)[0]
    print(f"  {name:<16} n={len(k):>4} | zero-shot {100*(iz[k]>=0.5).mean():5.1f} | Moment-DETR {100*(im[k]>=0.5).mean():5.1f}")
