import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval import build_gallery, qc_scores
from src.zeroshot import localize
from src.metrics import e2e_r1
from src.localization import load_model, predict

ROOT = Path(__file__).resolve().parents[1]
W, LAM, KMAX = 3, 0.25, 10
ALPHAS = [round(a, 1) for a in np.arange(0, 1.01, 0.1)]

ann, vids, vid2i, X, M, Q, gt_idx = build_gallery("val")
dev = set(json.load(open(ROOT / "results/split.json"))["dev"])
is_dev = np.array([d["vid"] in dev for d in ann])
G = [d["relevant_windows"] for d in ann]
gt_vids = [d["vid"] for d in ann]

S = qc_scores(Q, X, M, "topk", k=5)
cand = np.argsort(-S, axis=1)[:, :KMAX]                  # (nq, KMAX), hạng 1 ở cột 0
vs = np.take_along_axis(S, cand, 1)                      # điểm video

# --- đoạn + điểm đoạn từ zero-shot ---
zs_span, zs_sc = [], np.zeros(cand.shape)
for n in range(len(ann)):
    row = []
    for j, v in enumerate(cand[n]):
        T = int(M[v].sum())
        sp = localize(X[v, :T] @ Q[n], 2 * T, W, LAM)
        row.append(sp); zs_sc[n, j] = sp[0][2]
    zs_span.append(row)

# --- đoạn + điểm đoạn từ Moment-DETR ---
model, device = load_model()
pairs = [(vids[v], ann[n]["qid"]) for n in range(len(ann)) for v in cand[n]]
out = predict(model, device, pairs)
md_span = [[out[n * KMAX + j]["windows"] for j in range(KMAX)] for n in range(len(ann))]
p = np.array([[md_span[n][j][0][2] for j in range(KMAX)] for n in range(len(ann))])
p = np.clip(p, 1e-4, 1 - 1e-4)
md_sc = np.log(p / (1 - p))                              # logit

def z(a):
    return (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-6)

def evaluate(span, sc, K, alpha, mask):
    pick = (alpha * z(vs[:, :K]) + (1 - alpha) * z(sc[:, :K])).argmax(1)
    idx = np.where(mask)[0]
    pv = [vids[cand[n, pick[n]]] for n in idx]
    P = [span[n][pick[n]] for n in idx]
    r = e2e_r1(pv, P, [gt_vids[n] for n in idx], [G[n] for n in idx])
    r["video_acc@1"] = round(100 * float(np.mean([pv[i] == gt_vids[idx[i]] for i in range(len(idx))])), 2)
    return r

res = {}
for src, span, sc in [("zero-shot", zs_span, zs_sc), ("Moment-DETR", md_span, md_sc)]:
    for K in (5, 10):
        dv = {a: evaluate(span, sc, K, a, is_dev) for a in ALPHAS}
        best = max(ALPHAS, key=lambda a: (dv[a]["E2E-R1@0.5"], dv[a]["E2E-R1@0.7"]))
        print(f"\n[{src}, K={K}] DEV E2E-R1@0.5 theo alpha:",
              " ".join(f"{a}:{dv[a]['E2E-R1@0.5']}" for a in ALPHAS), f"-> chọn alpha={best}")
        res[f"{src} K={K}"] = {"alpha": best,
                               "test": evaluate(span, sc, K, best, ~is_dev),
                               "test_no_rerank(alpha=1)": evaluate(span, sc, K, 1.0, ~is_dev)}

print(f"\nTEST ({int((~is_dev).sum())} query)")
for k, v in res.items():
    print(f"{k:<18} alpha={v['alpha']}  {v['test']}")
    print(f"{'':<18} no rerank   {v['test_no_rerank(alpha=1)']}")
json.dump(res, open(ROOT / "results/e2e_rerank.json", "w"), indent=2)
