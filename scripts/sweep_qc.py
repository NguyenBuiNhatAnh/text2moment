import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval import build_gallery, meanp_scores, recall_at_k

ROOT = Path(__file__).resolve().parents[1]
ann, vids, vid2i, X, M, Q, gt_idx = build_gallery("val")
dev = set(json.load(open(ROOT / "results/split.json"))["dev"])
is_dev = np.array([d["vid"] in dev for d in ann])

# lưới tham số (cố định trước khi chạy)
cfgs = {"max": ("max", None)}
cfgs.update({f"topk={k}": ("topk", k) for k in (2, 3, 5, 8, 10, 15, 20)})
cfgs.update({f"lse={t}": ("lse", t) for t in (0.01, 0.02, 0.05, 0.1)})

Xt, Mt = torch.from_numpy(X), torch.from_numpy(M)
nT = Mt.sum(1).float()
S = {n: np.zeros((len(Q), len(Xt)), np.float32) for n in cfgs}
for i in range(0, len(Q), 100):
    q = torch.from_numpy(Q[i:i + 100])
    s = torch.einsum("qd,vtd->qvt", q, Xt).masked_fill(~Mt[None], -1e4)
    top = s.topk(20, -1).values                      # (b, n_video, 20), giảm dần
    for n, (mode, p) in cfgs.items():
        if mode == "max":
            o = top[..., 0]
        elif mode == "topk":
            o = top[..., :p].mean(-1)
        else:
            o = p * (torch.logsumexp(s / p, -1) - torch.log(nT)[None])
        S[n][i:i + 100] = o.numpy()
    print(f"\r{min(i + 100, len(Q))}/{len(Q)}", end="", flush=True)
print()

S["meanP"] = meanp_scores(Q, X, M)
dev_res = {n: recall_at_k(s, gt_idx, sel=is_dev) for n, s in S.items()}
print(f"{'config':<10} {'R@1':>6} {'R@5':>6} {'R@10':>6} {'MedR':>5}   (DEV)")
for n, r in dev_res.items():
    print(f"{n:<10} {r['R@1']:6.2f} {r['R@5']:6.2f} {r['R@10']:6.2f} {r['MedR']:5d}")

cand = [n for n in dev_res if n != "meanP"]
best = max(cand, key=lambda n: (dev_res[n]["R@1"], dev_res[n]["R@5"]))
print("\nchọn trên dev:", best)

out = {"selected": best, "dev": dev_res,
       "test": {"meanP": recall_at_k(S["meanP"], gt_idx, sel=~is_dev),
                best: recall_at_k(S[best], gt_idx, sel=~is_dev)}}
print(json.dumps(out["test"], indent=2))
json.dump(out, open(ROOT / "results/retrieval_qc.json", "w"), indent=2)
