import copy, json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval import build_gallery, qc_scores, recall_at_k
from src.diffpool import AttnPool

ROOT = Path(__file__).resolve().parents[1]
dev_ = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS, BS, LR, WD, PATIENCE, CLIP_DROP = 40, 256, 3e-4, 1e-2, 10, 0.15
SEEDS = [0, 1, 2]

# --- dữ liệu ---
ann_tr, _, _, Xtr, Mtr, Qtr, gt_tr = build_gallery("train")
ann_v, vids_v, _, Xv, Mv, Qv, gt_v = build_gallery("val")
dev_vids = set(json.load(open(ROOT / "results/split.json"))["dev"])
is_dev = np.array([d["vid"] in dev_vids for d in ann_v])

Xtr_g, Mtr_g = torch.from_numpy(Xtr).half().to(dev_), torch.from_numpy(Mtr).to(dev_)
Xv_g, Mv_g = torch.from_numpy(Xv).half().to(dev_), torch.from_numpy(Mv).to(dev_)
Qtr_g, Qv_g = torch.from_numpy(Qtr).to(dev_), torch.from_numpy(Qv).to(dev_)
gt_tr_g = torch.from_numpy(gt_tr).to(dev_)
del Xtr, Xv
print("train:", len(ann_tr), "query |", Xtr_g.shape[0], "video | gallery val:", Xv_g.shape[0])

S_topk = qc_scores(Qv, np.asarray(Xv_g.float().cpu()), Mv, "topk", k=5)   # để trộn điểm


@torch.no_grad()
def val_scores(model):
    model.eval()
    V = torch.cat([model(Xv_g[i:i + 256].float(), Mv_g[i:i + 256]) for i in range(0, len(Xv_g), 256)])
    return (Qv_g @ V.T).cpu().numpy()


def z(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-6)


def train_one(diff, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = AttnPool(diff=diff).to(dev_)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    r0 = recall_at_k(val_scores(model), gt_v, sel=is_dev)
    print(f"  epoch 0 (phải bằng meanP, dev R@1 18.94): {r0}")
    best, best_state, bad = (r0["R@1"], r0["R@5"]), copy.deepcopy(model.state_dict()), 0
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(Qtr_g), device=dev_)
        for i in range(0, len(perm), BS):
            idx = perm[i:i + BS]
            vi = gt_tr_g[idx]
            C, mk = Xtr_g[vi].float(), Mtr_g[vi].clone()
            keep = torch.rand(mk.shape, device=dev_) > CLIP_DROP          # clip dropout
            mk2 = mk & keep
            mk = torch.where(mk2.any(1, keepdim=True), mk2, mk)
            v = model(C, mk)
            logits = model.logit_scale.exp().clamp(max=100) * (Qtr_g[idx] @ v.T)
            same = (vi[:, None] == vi[None, :]) & ~torch.eye(len(vi), dtype=torch.bool, device=dev_)
            logits = logits.masked_fill(same, -1e4)                       # 2 query cùng video không là negative
            tgt = torch.arange(len(vi), device=dev_)
            loss = (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt)) / 2
            opt.zero_grad(); loss.backward(); opt.step()
        r = recall_at_k(val_scores(model), gt_v, sel=is_dev)
        if (r["R@1"], r["R@5"]) > best:
            best, best_state, bad = (r["R@1"], r["R@5"]), copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if ep % 5 == 0:
            print(f"  epoch {ep:>2} loss {loss.item():.3f} dev {r}")
        if bad >= PATIENCE:
            print(f"  dừng sớm ở epoch {ep}"); break
    model.load_state_dict(best_state)
    S = val_scores(model)
    out = {"dev": recall_at_k(S, gt_v, sel=is_dev), "test": recall_at_k(S, gt_v, sel=~is_dev)}
    if diff:
        out["lambda"] = round(float(torch.sigmoid(model.lam_raw)), 3)
    # trộn điểm với top-k: beta chọn trên dev
    betas = [round(b, 1) for b in np.arange(0, 1.01, 0.1)]
    fz = {b: recall_at_k(b * z(S_topk) + (1 - b) * z(S), gt_v, sel=is_dev) for b in betas}
    bb = max(betas, key=lambda b: (fz[b]["R@1"], fz[b]["R@5"]))
    out["fusion_beta"] = bb
    out["fusion_test"] = recall_at_k(bb * z(S_topk) + (1 - bb) * z(S), gt_v, sel=~is_dev)
    return out


res = {}
for name, diff in [("attn (chỉ a1)", False), ("diff (a1 - lam*a2)", True)]:
    res[name] = []
    for sd in SEEDS:
        print(f"\n[{name}] seed {sd}")
        res[name].append(train_one(diff, sd))

print("\n=== TEST (774 query), trung bình ± độ lệch chuẩn trên 3 seed ===")
for name, runs in res.items():
    for key, label in [("test", name), ("fusion_test", name + " + trộn top-k")]:
        row = "  ".join(f"{k} {np.mean([r[key][k] for r in runs]):.2f}±{np.std([r[key][k] for r in runs]):.2f}"
                        for k in ("R@1", "R@5", "R@10"))
        print(f"{label:<34}{row}")
    print("   beta chọn trên dev:", [r["fusion_beta"] for r in runs],
          "| lambda:", [r.get("lambda") for r in runs])
json.dump(res, open(ROOT / "results/retrieval_pool.json", "w"), indent=2)
