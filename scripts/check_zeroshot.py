
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.retrieval import build_gallery
from src.zeroshot import smooth, localize
from src.metrics import best_iou, top1_span

ROOT = Path(__file__).resolve().parents[1]

# Fixed Zero-shot configuration selected on DEV
W, LAM = 3, 0.25

# Bootstrap configuration: consistent with Stage 1
N_BOOT = 10_000
SEED = 0

# --------------------------------------------------
# 1. Load data and split
# --------------------------------------------------

ann, vids, vid2i, X, M, Q, gt_idx = build_gallery("val")

dev = set(json.load(
    open(ROOT / "results/split.json")
)["dev"])

is_test = np.array([d["vid"] not in dev for d in ann])

G = [d["relevant_windows"] for d in ann]
dur = [d["duration"] for d in ann]

md = {
    d["qid"]: d["pred_relevant_windows"]
    for d in map(
        json.loads,
        open(ROOT / "results/val_oracle_preds.jsonl")
    )
}

# --------------------------------------------------
# 2. Generate predictions and calculate IoU
# --------------------------------------------------

zs, mdp = [], []
fallback = 0

for n, d in enumerate(ann):
    i = gt_idx[n]
    T = int(M[i].sum())

    s = X[i, :T] @ Q[n]
    s2 = smooth(s, W)

    fallback += int(
        not (s2 >= s2.mean() + LAM * s2.std()).any()
    )

    zs.append(localize(s, dur[n], W, LAM))

    if d["qid"] not in md:
        raise KeyError(
            f"Missing Moment-DETR prediction for qid={d['qid']}"
        )

    mdp.append(md[d["qid"]])

iz = np.array([
    best_iou(top1_span(p), g)
    for p, g in zip(zs, G)
])

im = np.array([
    best_iou(top1_span(p), g)
    for p, g in zip(mdp, G)
])

# --------------------------------------------------
# 3. TEST indices and video clusters
# --------------------------------------------------

idx = np.where(is_test)[0]

# Group TEST query indices by video ID
test_vids = sorted(set(ann[i]["vid"] for i in idx))

vid_to_indices = {
    vid: np.array([
        i for i in idx if ann[i]["vid"] == vid
    ], dtype=int)
    for vid in test_vids
}

print("TEST queries:", len(idx))
print("TEST videos:", len(test_vids))

# --------------------------------------------------
# 4. Point estimates
# --------------------------------------------------

point = {}

for thr in (0.5, 0.7):
    z = (iz[idx] >= thr).mean() * 100
    m = (im[idx] >= thr).mean() * 100

    point[f"R1@{thr}"] = {
        "zero_shot": float(z),
        "moment_detr": float(m),
        "delta": float(z - m)
    }

    print(
        f"R1@{thr}: "
        f"Zero-shot={z:.2f}, "
        f"Moment-DETR={m:.2f}, "
        f"Delta={z-m:+.2f}"
    )

# --------------------------------------------------
# 5. Cluster bootstrap by video
# --------------------------------------------------

rng = np.random.RandomState(SEED)

boot = {
    0.5: np.empty(N_BOOT),
    0.7: np.empty(N_BOOT)
}

for b in range(N_BOOT):

    # Sample TEST videos with replacement
    sampled_vids = rng.choice(
        test_vids,
        size=len(test_vids),
        replace=True
    )

    # Keep all queries belonging to each sampled video.
    # Repeated videos contribute repeated query clusters.
    sampled_idx = np.concatenate([
        vid_to_indices[vid]
        for vid in sampled_vids
    ])

    for thr in (0.5, 0.7):
        z = (iz[sampled_idx] >= thr).mean()
        m = (im[sampled_idx] >= thr).mean()

        boot[thr][b] = (z - m) * 100

# --------------------------------------------------
# 6. Report paired difference and 95% CI
# --------------------------------------------------

bootstrap_results = {}

print("\n== Paired cluster bootstrap ==")

for thr in (0.5, 0.7):

    lo, hi = np.percentile(
        boot[thr],
        [2.5, 97.5]
    )

    delta = point[f"R1@{thr}"]["delta"]

    bootstrap_results[str(thr)] = {
        "delta": float(delta),
        "ci95_lower": float(lo),
        "ci95_upper": float(hi),
        "n_boot": N_BOOT
    }

    print(
        f"Delta R1@{thr} "
        f"(Zero-shot - Moment-DETR): "
        f"{delta:+.2f}, "
        f"95% CI [{lo:.2f}, {hi:.2f}]"
    )

# --------------------------------------------------
# 7. Fallback statistics
# --------------------------------------------------

fallback_test = sum(
    int(
        not (
            smooth(
                X[gt_idx[n], :int(M[gt_idx[n]].sum())] @ Q[n],
                W
            )
            >= (
                smooth(
                    X[gt_idx[n], :int(M[gt_idx[n]].sum())] @ Q[n],
                    W
                ).mean()
                + LAM * smooth(
                    X[gt_idx[n], :int(M[gt_idx[n]].sum())] @ Q[n],
                    W
                ).std()
            )
        ).any()
    )
    for n in idx
)

print(
    f"\nFallback: {fallback_test}/{len(idx)} "
    f"TEST queries "
    f"({100 * fallback_test / len(idx):.2f}%)"
)

print(
    f"Fallback: {fallback}/{len(ann)} "
    f"validation queries "
    f"({100 * fallback / len(ann):.2f}%)"
)

# --------------------------------------------------
# 8. Prediction and GT duration statistics
# --------------------------------------------------

pl = np.array([
    top1_span(zs[k])[1] - top1_span(zs[k])[0]
    for k in idx
])

ml = np.array([
    top1_span(mdp[k])[1] - top1_span(mdp[k])[0]
    for k in idx
])

gl_all = np.array([
    np.mean([e - s for s, e in g])
    for g in G
])

print(
    "\nMedian duration (seconds): "
    f"GT {np.median(gl_all[idx]):.0f} | "
    f"Zero-shot {np.median(pl):.0f} | "
    f"Moment-DETR {np.median(ml):.0f}"
)

# --------------------------------------------------
# 9. Save bootstrap results
# --------------------------------------------------

output = {
    "protocol": "paired_cluster_bootstrap_by_video",
    "n_boot": N_BOOT,
    "seed": SEED,
    "n_test_queries": int(len(idx)),
    "n_test_videos": int(len(test_vids)),
    "zero_shot_config": {
        "w": W,
        "lambda": LAM
    },
    "point_estimates": point,
    "bootstrap": bootstrap_results,
    "fallback": {
        "test": int(fallback_test),
        "test_total": int(len(idx)),
        "val": int(fallback),
        "val_total": int(len(ann))
    },
    "median_duration_seconds": {
        "gt": float(np.median(gl_all[idx])),
        "zero_shot": float(np.median(pl)),
        "moment_detr": float(np.median(ml))
    }
}

out = ROOT / "results/loc_bootstrap.json"
out.parent.mkdir(parents=True, exist_ok=True)

with open(out, "w") as f:
    json.dump(output, f, indent=2)

print("\nSaved:", out)
