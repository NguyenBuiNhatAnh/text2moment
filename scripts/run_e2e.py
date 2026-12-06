import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval import build_gallery, meanp_scores, qc_scores
from src.zeroshot import localize
from src.metrics import e2e_r1
from src.localization import load_model, predict

ROOT = Path(__file__).resolve().parents[1]
W, LAM = 3, 0.25                      # chọn trên dev ở run_zeroshot_loc.py
ann, vids, vid2i, X, M, Q, gt_idx = build_gallery("val")
dev = set(json.load(open(ROOT / "results/split.json"))["dev"])
sel = np.where(np.array([d["vid"] not in dev for d in ann]))[0]
G = [d["relevant_windows"] for d in ann]
gt_vids = [d["vid"] for d in ann]

top1 = {"meanP": meanp_scores(Q, X, M).argmax(1),
        "topk5": qc_scores(Q, X, M, "topk", k=5).argmax(1),
        "oracle": gt_idx}

model, device = load_model()
md_oracle = {d["qid"]: d["pred_relevant_windows"]
             for d in map(json.loads, open(ROOT / "results/val_oracle_preds.jsonl"))}

def loc_zs(name):
    out = []
    for n in range(len(ann)):
        v = top1[name][n]; T = int(M[v].sum())
        out.append(localize(X[v, :T] @ Q[n], 2 * T, W, LAM))   # độ dài theo video ĐƯỢC CHỌN
    return out

def loc_md(name):
    if name == "oracle":
        return [md_oracle[d["qid"]] for d in ann]
    pairs = [(vids[top1[name][n]], ann[n]["qid"]) for n in range(len(ann))]
    return [p["windows"] for p in predict(model, device, pairs)]

res = {}
for r in ["meanP", "topk5", "oracle"]:
    pv = [vids[i] for i in top1[r]]
    acc = 100 * np.mean([pv[i] == gt_vids[i] for i in sel])
    for l, fn in [("zero-shot", loc_zs), ("Moment-DETR", loc_md)]:
        P = fn(r)
        res[f"{r} + {l}"] = {"video_acc@1": round(float(acc), 2),
                             **e2e_r1([pv[i] for i in sel], [P[i] for i in sel],
                                      [gt_vids[i] for i in sel], [G[i] for i in sel])}
print(f"\nTEST ({len(sel)} query)")
for k, v in res.items():
    print(f"{k:<26}{v}")
json.dump(res, open(ROOT / "results/e2e_k1.json", "w"), indent=2)
