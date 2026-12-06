import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval import build_gallery, meanp_scores, qc_scores, ranks, recall_at_k

ROOT = Path(__file__).resolve().parents[1]
ann, vids, vid2i, X, M, Q, gt_idx = build_gallery("val")
dev = set(json.load(open(ROOT / "results/split.json"))["dev"])
test = np.array([d["vid"] not in dev for d in ann])

S = {"meanP": meanp_scores(Q, X, M),
     "max": qc_scores(Q, X, M, "max"),
     "topk=5": qc_scores(Q, X, M, "topk", k=5),
     "lse=0.01": qc_scores(Q, X, M, "lse", tau=0.01)}
res = {n: recall_at_k(s, gt_idx, sel=test) for n, s in S.items()}
for n, r in res.items():
    print(f"{n:<10}", r)

# bootstrap: chênh R@1 giữa topk=5 và meanP trên test (resample query)
r_m, r_q = ranks(S["meanP"], gt_idx)[test], ranks(S["topk=5"], gt_idx)[test]
rng = np.random.RandomState(0)
d = []
for _ in range(2000):
    i = rng.randint(0, len(r_m), len(r_m))
    d.append(((r_q[i] < 1).mean() - (r_m[i] < 1).mean()) * 100)
lo, hi = np.percentile(d, [2.5, 97.5])
print(f"\nΔR@1 (topk=5 - meanP) trên test: {np.mean(d):.2f} điểm, 95% CI [{lo:.2f}, {hi:.2f}]")
res["delta_R@1_topk5_vs_meanP"] = {"mean": round(float(np.mean(d)), 2), "ci95": [round(float(lo), 2), round(float(hi), 2)]}
json.dump(res, open(ROOT / "results/retrieval_table1_test.json", "w"), indent=2)
