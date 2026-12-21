
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.retrieval import build_gallery, qc_scores, recall_at_k
from src.diffpool import AttnPool


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EPOCHS = 40
BS = 256
LR = 3e-4
WD = 1e-2
PATIENCE = 10
CLIP_DROP = 0.15
SEEDS = [0, 1, 2]

BETAS = [round(b, 1) for b in np.arange(0, 1.01, 0.1)]

RESULT_DIR = ROOT / "results"
CKPT_DIR = RESULT_DIR / "checkpoints"
PRED_DIR = RESULT_DIR / "predictions"

CKPT_DIR.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)

CONFIG = {
    "epochs": EPOCHS,
    "batch_size": BS,
    "learning_rate": LR,
    "weight_decay": WD,
    "patience": PATIENCE,
    "clip_dropout": CLIP_DROP,
    "seeds": SEEDS,
    "betas": BETAS,
    "device": DEVICE,
    "selection_metric": ["R@1", "R@5"],
    "selection_split": "DEV",
    "bootstrap_ready": True,
}

with open(RESULT_DIR / "retrieval_pool_config.json", "w") as f:
    json.dump(CONFIG, f, indent=2)


# ============================================================
# 2. DATA
# ============================================================

ann_tr, _, _, Xtr, Mtr, Qtr, gt_tr = build_gallery("train")
ann_v, vids_v, _, Xv, Mv, Qv, gt_v = build_gallery("val")

with open(RESULT_DIR / "split.json") as f:
    dev_vids = set(json.load(f)["dev"])

is_dev = np.array(
    [d["vid"] in dev_vids for d in ann_v],
    dtype=bool
)

# Mỗi query được gắn với video gốc của nó.
# Dùng video ID này để bootstrap theo video cluster.
query_vids = np.asarray([d["vid"] for d in ann_v])

Xtr_g = torch.from_numpy(Xtr).half().to(DEVICE)
Mtr_g = torch.from_numpy(Mtr).to(DEVICE)

Xv_g = torch.from_numpy(Xv).half().to(DEVICE)
Mv_g = torch.from_numpy(Mv).to(DEVICE)

Qtr_g = torch.from_numpy(Qtr).to(DEVICE)
Qv_g = torch.from_numpy(Qv).to(DEVICE)

gt_tr_g = torch.from_numpy(gt_tr).to(DEVICE)

del Xtr, Xv

print(
    "train:", len(ann_tr), "query |",
    Xtr_g.shape[0], "video | gallery val:", Xv_g.shape[0]
)

# TopK baseline scores dùng cho score fusion.
S_topk = qc_scores(
    Qv,
    np.asarray(Xv_g.float().cpu()),
    Mv,
    "topk",
    k=5
)


# ============================================================
# 3. EVALUATION UTILITIES
# ============================================================

@torch.no_grad()
def val_scores(model):
    model.eval()

    V = torch.cat([
        model(
            Xv_g[i:i + 256].float(),
            Mv_g[i:i + 256]
        )
        for i in range(0, len(Xv_g), 256)
    ])

    return (Qv_g @ V.T).cpu().numpy()


def z(S):
    return (
        (S - S.mean(1, keepdims=True))
        / (S.std(1, keepdims=True) + 1e-6)
    )


# ============================================================
# 4. TRAIN ONE MODEL
# ============================================================

def train_one(diff, seed, model_name):

    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = AttnPool(diff=diff).to(DEVICE)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WD
    )

    # --------------------------------------------------------
    # Epoch 0
    # --------------------------------------------------------

    r0 = recall_at_k(
        val_scores(model),
        gt_v,
        sel=is_dev
    )

    print(
        f"  epoch 0 (phải bằng meanP, dev R@1 18.94): {r0}"
    )

    best = (r0["R@1"], r0["R@5"])
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    bad = 0

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    for ep in range(1, EPOCHS + 1):

        model.train()

        perm = torch.randperm(
            len(Qtr_g),
            device=DEVICE
        )

        for i in range(0, len(perm), BS):

            idx = perm[i:i + BS]

            vi = gt_tr_g[idx]

            C = Xtr_g[vi].float()
            mk = Mtr_g[vi].clone()

            # Clip dropout
            keep = (
                torch.rand(mk.shape, device=DEVICE)
                > CLIP_DROP
            )

            mk2 = mk & keep

            # Không để một video bị dropout toàn bộ clip.
            mk = torch.where(
                mk2.any(1, keepdim=True),
                mk2,
                mk
            )

            v = model(C, mk)

            logits = (
                model.logit_scale.exp().clamp(max=100)
                * (Qtr_g[idx] @ v.T)
            )

            # Query cùng video không được xem là negative.
            same = (
                (vi[:, None] == vi[None, :])
                & ~torch.eye(
                    len(vi),
                    dtype=torch.bool,
                    device=DEVICE
                )
            )

            logits = logits.masked_fill(same, -1e4)

            tgt = torch.arange(
                len(vi),
                device=DEVICE
            )

            loss = (
                F.cross_entropy(logits, tgt)
                + F.cross_entropy(logits.T, tgt)
            ) / 2

            opt.zero_grad()
            loss.backward()
            opt.step()

        # ----------------------------------------------------
        # DEV evaluation
        # ----------------------------------------------------

        r = recall_at_k(
            val_scores(model),
            gt_v,
            sel=is_dev
        )

        current = (r["R@1"], r["R@5"])

        if current > best:

            best = current
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = ep
            bad = 0

        else:
            bad += 1

        if ep % 5 == 0:
            print(
                f"  epoch {ep:>2} "
                f"loss {loss.item():.3f} "
                f"dev {r}"
            )

        if bad >= PATIENCE:
            print(f"  dừng sớm ở epoch {ep}")
            break

    # --------------------------------------------------------
    # Restore best model
    # --------------------------------------------------------

    model.load_state_dict(best_state)

    # --------------------------------------------------------
    # Save checkpoint
    # --------------------------------------------------------

    safe_name = (
        "diff" if diff else "attn"
    )

    ckpt_path = (
        CKPT_DIR
        / f"retrieval_pool_{safe_name}_seed{seed}.pt"
    )

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_name": model_name,
        "diff": diff,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_dev_R1_R5": best,
        "config": CONFIG,
    }

    torch.save(checkpoint, ckpt_path)

    print("  saved checkpoint:", ckpt_path)

    # --------------------------------------------------------
    # Final scores
    # --------------------------------------------------------

    S = val_scores(model)

    dev_result = recall_at_k(
        S,
        gt_v,
        sel=is_dev
    )

    test_result = recall_at_k(
        S,
        gt_v,
        sel=~is_dev
    )

    # --------------------------------------------------------
    # Differential attention lambda
    # --------------------------------------------------------

    lam = None

    if diff:
        lam = float(torch.sigmoid(model.lam_raw).item())

    # --------------------------------------------------------
    # Score fusion
    # --------------------------------------------------------

    fz = {
        b: recall_at_k(
            b * z(S_topk) + (1 - b) * z(S),
            gt_v,
            sel=is_dev
        )
        for b in BETAS
    }

    bb = max(
        BETAS,
        key=lambda b: (
            fz[b]["R@1"],
            fz[b]["R@5"]
        )
    )

    S_fused = (
        bb * z(S_topk)
        + (1 - bb) * z(S)
    )

    fusion_test = recall_at_k(
        S_fused,
        gt_v,
        sel=~is_dev
    )

    # --------------------------------------------------------
    # Save prediction arrays for bootstrap
    # --------------------------------------------------------

    pred_path = (
        PRED_DIR
        / f"retrieval_pool_{safe_name}_seed{seed}.npz"
    )

    np.savez_compressed(
        pred_path,

        # Model score matrix: all validation queries x gallery videos
        scores=S.astype(np.float32),

        # TopK baseline score matrix
        topk_scores=S_topk.astype(np.float32),

        # Fused score matrix
        fused_scores=S_fused.astype(np.float32),

        # Ground truth video index for each query
        gt=np.asarray(gt_v),

        # Query's original video ID for cluster bootstrap
        query_vids=query_vids,

        # DEV/TEST indicator
        is_dev=is_dev,

        # Gallery video IDs
        gallery_vids=np.asarray(vids_v),

        # Selected beta
        fusion_beta=np.asarray(bb),

        # Selected best epoch
        best_epoch=np.asarray(best_epoch),
    )

    print("  saved predictions:", pred_path)

    # --------------------------------------------------------
    # Return results
    # --------------------------------------------------------

    out = {
        "model": model_name,
        "seed": seed,
        "best_epoch": best_epoch,

        "dev": dev_result,
        "test": test_result,

        "fusion_beta": bb,
        "fusion_test": fusion_test,

        "lambda": lam,

        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        "predictions": str(pred_path.relative_to(ROOT)),
    }

    return out


# ============================================================
# 5. RUN EXPERIMENTS
# ============================================================

res = {}

for name, diff in [
    ("attn (chỉ a1)", False),
    ("diff (a1 - lam*a2)", True)
]:

    res[name] = []

    for sd in SEEDS:

        print(f"\n[{name}] seed {sd}")

        run = train_one(
            diff=diff,
            seed=sd,
            model_name=name
        )

        res[name].append(run)


# ============================================================
# 6. SUMMARY
# ============================================================

print(
    "\n=== TEST (774 query), "
    "trung bình ± độ lệch chuẩn trên 3 seed ==="
)

for name, runs in res.items():

    for key, label in [
        ("test", name),
        ("fusion_test", name + " + trộn top-k")
    ]:

        row = "  ".join(
            f"{k} "
            f"{np.mean([r[key][k] for r in runs]):.2f}"
            f"±{np.std([r[key][k] for r in runs]):.2f}"
            for k in ("R@1", "R@5", "R@10")
        )

        print(f"{label:<34}{row}")

    print(
        "   beta chọn trên dev:",
        [r["fusion_beta"] for r in runs],
        "| lambda:",
        [r["lambda"] for r in runs],
        "| best epoch:",
        [r["best_epoch"] for r in runs]
    )


# ============================================================
# 7. SAVE FINAL RESULTS
# ============================================================

result_path = RESULT_DIR / "retrieval_pool.json"

with open(result_path, "w") as f:
    json.dump(res, f, indent=2)

print("\nSaved results:", result_path)
print("Saved config:", RESULT_DIR / "retrieval_pool_config.json")
print("Saved checkpoints:", CKPT_DIR)
print("Saved predictions:", PRED_DIR)
