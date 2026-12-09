import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval import build_gallery, meanp_scores, qc_scores
from src.zeroshot import localize
from src.metrics import top1_span, best_iou
from src.localization import load_model, predict

ROOT = Path(__file__).resolve().parents[1]
W, LAM = 3, 0.25                      # chọn trên dev ở run_zeroshot_loc.py
B, SEED, THR = 10000, 42, (0.5, 0.7)

ann, vids, vid2i, X, M, Q, gt_idx = build_gallery("val")
dev = set(json.load(open(ROOT / "results/split.json"))["dev"])
sel = np.where(np.array([d["vid"] not in dev for d in ann]))[0]
G = [d["relevant_windows"] for d in ann]
gt_vids = [d["vid"] for d in ann]
top1 = {"meanP": meanp_scores(Q, X, M).argmax(1),
        "topk5": qc_scores(Q, X, M, "topk", k=5).argmax(1),
        "oracle": np.asarray(gt_idx)}
model, device = load_model()
md_oracle = {d["qid"]: d["pred_relevant_windows"]
             for d in map(json.loads, open(ROOT / "results/val_oracle_preds.jsonl"))}


def windows(r, loc):
    if loc == "zero-shot":
        out = []
        for n in sel:
            v = top1[r][n]; T = int(M[v].sum())
            out.append(localize(X[v, :T] @ Q[n], 2 * T, W, LAM))
        return out
    if r == "oracle":
        return [md_oracle[ann[n]["qid"]] for n in sel]
    pairs = [(vids[top1[r][n]], ann[n]["qid"]) for n in sel]
    return [p["windows"] for p in predict(model, device, pairs)]


def make_flags(r, P):
    f = np.zeros((len(sel), len(THR)), dtype=np.int8)
    for k, n in enumerate(sel):
        if vids[top1[r][n]] != gt_vids[n]:
            continue
        i = best_iou(top1_span(P[k]), G[n])
        f[k] = [i >= t for t in THR]
    return f


flags = {f"{r} + {loc}": make_flags(r, windows(r, loc))
         for r in ("meanP", "topk5", "oracle") for loc in ("zero-shot", "Moment-DETR")}

# Kiểm tra khớp với run_e2e.py
saved = json.load(open(ROOT / "results/e2e_k1.json"))
print(f"\nTEST {len(sel)} query: điểm ước lượng (so với e2e_k1.json)")
for k, f in flags.items():
    pt = 100 * f.mean(0)
    s = [saved[k]["E2E-R1@0.5"], saved[k]["E2E-R1@0.7"]]
    warn = "" if np.allclose(pt, s, atol=0.01) else "   <-- KHÁC e2e_k1.json"
    print(f"{k:<24}{pt[0]:6.2f}{pt[1]:7.2f}{warn}")

# Cluster bootstrap theo video (chia dev/test cũng theo video)
sv = [gt_vids[n] for n in sel]
uv = {v: i for i, v in enumerate(dict.fromkeys(sv))}
vi = np.array([uv[v] for v in sv]); nv = len(uv)
cnt = np.bincount(vi, minlength=nv).astype(float)
rng = np.random.default_rng(SEED)
idx = rng.integers(0, nv, size=(B, nv))
den = cnt[idx].sum(1)


def boot(f):
    pv = np.zeros((nv, f.shape[1])); np.add.at(pv, vi, f)
    return 100 * pv[idx].sum(1) / den[:, None]


bs = {k: boot(f) for k, f in flags.items()}
res = {"B": B, "seed": SEED, "n_query": int(len(sel)), "n_video": nv, "abs": {}, "diff": {}}
print(f"\nCI 95% tuyệt đối (bootstrap {B} lần, {nv} video)")
for k, f in flags.items():
    pt = 100 * f.mean(0); lo, hi = np.percentile(bs[k], [2.5, 97.5], axis=0)
    res["abs"][k] = {f"E2E-R1@{t}": [round(float(pt[j]), 2), round(float(lo[j]), 2), round(float(hi[j]), 2)]
                     for j, t in enumerate(THR)}
    print(f"{k:<24}" + "  ".join(f"@{t}: {pt[j]:.2f} [{lo[j]:.2f}, {hi[j]:.2f}]" for j, t in enumerate(THR)))

pairs = [("oracle + zero-shot", "oracle + Moment-DETR"),
         ("topk5 + zero-shot", "topk5 + Moment-DETR"),
         ("meanP + zero-shot", "meanP + Moment-DETR"),
         ("topk5 + zero-shot", "meanP + zero-shot"),
         ("topk5 + Moment-DETR", "meanP + Moment-DETR")]
print("\nHiệu (A - B), CI 95% ghép cặp")
for a, b in pairs:
    pt = 100 * (flags[a].mean(0) - flags[b].mean(0))
    lo, hi = np.percentile(bs[a] - bs[b], [2.5, 97.5], axis=0)
    res["diff"][f"{a} - {b}"] = {f"@{t}": [round(float(pt[j]), 2), round(float(lo[j]), 2), round(float(hi[j]), 2)]
                                 for j, t in enumerate(THR)}
    print(f"{a} - {b}")
    print("    " + "  ".join(f"@{t}: {pt[j]:+.2f} [{lo[j]:+.2f}, {hi[j]:+.2f}]" for j, t in enumerate(THR)))

# Hiệu ứng chọn mẫu: R1 oracle chỉ trên các query mà top-k chọn đúng video
ok = np.array([vids[top1["topk5"][n]] == gt_vids[n] for n in sel])
print(f"\nQuery top-k chọn đúng video: {ok.sum()}/{len(sel)}")
for loc in ("zero-shot", "Moment-DETR"):
    cond = 100 * flags[f"topk5 + {loc}"][ok].mean(0)
    orc = 100 * flags[f"oracle + {loc}"][ok].mean(0)
    allq = 100 * flags[f"oracle + {loc}"].mean(0)
    print(f"{loc:<12} top-k|đúng video: {cond[0]:.2f}/{cond[1]:.2f}   oracle trên cùng tập: {orc[0]:.2f}/{orc[1]:.2f}   oracle mọi query: {allq[0]:.2f}/{allq[1]:.2f}")

json.dump(res, open(ROOT / "results/e2e_bootstrap.json", "w"), indent=2)
np.savez(ROOT / "results/e2e_flags.npz", qid=np.array([ann[n]["qid"] for n in sel]),
         **{k.replace(" + ", "__").replace("-", ""): f for k, f in flags.items()})
print("saved results/e2e_bootstrap.json, results/e2e_flags.npz")
