import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval import build_gallery, qc_scores, ranks
from src.zeroshot import smooth, localize
from src.metrics import best_iou, top1_span

ROOT = Path(__file__).resolve().parents[1]
W, LAM = 3, 0.25
ORDER = {"after", "then", "before", "while", "once", "until"}
ann, vids, vid2i, X, M, Q, gt_idx = build_gallery("val")
dev = set(json.load(open(ROOT / "results/split.json"))["dev"])
test_idx = [n for n, d in enumerate(ann) if d["vid"] not in dev]

S = qc_scores(Q, X, M, "topk", k=5)
rk, pred = ranks(S, gt_idx), S.argmax(1)


def run(n, v):
    T = int(M[v].sum())
    sim = X[v, :T] @ Q[n]
    return sim, localize(sim, 2 * T, W, LAM)


cat, iou = {}, {}
for n in test_idx:
    if pred[n] != gt_idx[n]:
        cat[n] = "wrong_video"
        continue
    _, sp = run(n, pred[n])
    iou[n] = best_iou(top1_span(sp), ann[n]["relevant_windows"])
    cat[n] = "correct" if iou[n] >= 0.5 else "wrong_span"

# ---- bảng lỗi ----
N = len(test_idx)
cnt = {c: sum(v == c for v in cat.values()) for c in ["correct", "wrong_span", "wrong_video"]}
wv = [n for n in test_idx if cat[n] == "wrong_video"]
br = {"n_test": N,
      "outcome_%": {c: round(100 * k / N, 2) for c, k in cnt.items()},
      "wrong_video: GT video within top-5/top-10 (%)": [round(100 * np.mean([rk[n] < k for n in wv]), 2) for k in (5, 10)]}
for name, f in [("has_order", lambda q: bool(ORDER & set(q.lower().split()))),
                ("no_order", lambda q: not (ORDER & set(q.lower().split())))]:
    g = [n for n in test_idx if f(ann[n]["query"])]
    br[name] = {"n": len(g), "video_acc@1_%": round(100 * np.mean([pred[n] == gt_idx[n] for n in g]), 2),
                "E2E_R1@0.5_%": round(100 * np.mean([cat[n] == "correct" for n in g]), 2)}
print(json.dumps(br, indent=2))
json.dump(br, open(ROOT / "results/error_breakdown.json", "w"), indent=2)

# ---- hình: lấy mẫu ngẫu nhiên, không chọn ví dụ đẹp ----
rng = np.random.RandomState(0)
picks = []
for c in ["correct", "wrong_span", "wrong_video"]:
    pool = [n for n in test_idx if cat[n] == c]
    picks += [(c, int(n)) for n in rng.choice(pool, 2, replace=False)]


def draw(ax, n, v, spans, gt, title):
    sim = X[v, :int(M[v].sum())] @ Q[n]
    x = 2 * np.arange(len(sim)) + 1
    ax.plot(x, sim, color="lightgray", lw=1)
    ax.plot(x, smooth(sim, W), color="tab:blue", lw=1.5)
    for a, b in gt or []:
        ax.axvspan(a, b, ymin=0.5, ymax=1, color="tab:green", alpha=0.4)
    a, b, _ = spans[0]
    ax.axvspan(a, b, ymin=0, ymax=0.5, color="tab:red", alpha=0.35)
    ax.set_xlim(0, 2 * len(sim)); ax.set_yticks([]); ax.set_title(title, fontsize=8, loc="left")


label = {"correct": "ĐÚNG", "wrong_span": "ĐÚNG VIDEO, SAI ĐOẠN", "wrong_video": "SAI VIDEO"}
fig, axes = plt.subplots(len(picks), 2, figsize=(13, 2.3 * len(picks)))
for r, (c, n) in enumerate(picks):
    q = ann[n]["query"]
    q = q if len(q) < 95 else q[:92] + "..."
    v = pred[n]
    sim, sp = run(n, v)
    gt = ann[n]["relevant_windows"] if c != "wrong_video" else None
    t = f"[{label[c]}] {q}" + (f"  (IoU {iou[n]:.2f})" if n in iou else "")
    draw(axes[r, 0], n, v, sp, gt, t)
    if c == "wrong_video":
        g = gt_idx[n]
        _, sg = run(n, g)
        draw(axes[r, 1], n, g, sg, ann[n]["relevant_windows"], f"video ĐÚNG (hạng {rk[n] + 1}), đoạn zero-shot nếu có video đúng")
    else:
        axes[r, 1].axis("off")
axes[-1, 0].set_xlabel("giây (xanh lá: đoạn đúng, đỏ: đoạn dự đoán, xanh dương: similarity đã làm mượt)")
fig.tight_layout()
fig.savefig(ROOT / "results/qualitative.png", dpi=130)
print("saved results/qualitative.png")
