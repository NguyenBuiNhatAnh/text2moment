
import json
import sys
from pathlib import Path
from itertools import combinations

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.retrieval import (
    build_gallery,
    meanp_scores,
    qc_scores,
    ranks,
)

# ============================================================
# 1. CONFIG
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

N_BOOT = 10000
BOOT_SEED = 0
SEEDS = [0, 1, 2]

RESULT_DIR = ROOT / "results"
PRED_DIR = RESULT_DIR / "predictions"

rng = np.random.default_rng(BOOT_SEED)


# ============================================================
# 2. LOAD DATA AND TEST SPLIT
# ============================================================

ann, vids, vid2i, X, M, Q, gt_idx = build_gallery("val")

with open(RESULT_DIR / "split.json") as f:
    dev_vids = set(json.load(f)["dev"])

is_test = np.array(
    [d["vid"] not in dev_vids for d in ann],
    dtype=bool
)

query_vids = np.asarray([d["vid"] for d in ann])

gt_test = np.asarray(gt_idx)[is_test]
query_vids_test = query_vids[is_test]

print("Total queries:", len(ann))
print("TEST queries:", int(is_test.sum()))
print("TEST videos:", len(set(query_vids_test)))


# ============================================================
# 3. HELPER: RANKS AND METRICS
# ============================================================

def get_test_ranks(scores):
    """
    ranks() trả về rank zero-based theo code retrieval hiện tại.
    R@K: rank < K.
    MedR: median của rank + 1 (one-based).
    """
    r = ranks(scores, gt_idx)
    return np.asarray(r)[is_test].astype(np.int64)


def metrics_from_ranks(r):
    return {
        "R@1": float(np.mean(r < 1) * 100),
        "R@5": float(np.mean(r < 5) * 100),
        "R@10": float(np.mean(r < 10) * 100),
        "MedR": float(np.median(r + 1)),
    }


# ============================================================
# 4. BASELINE METHODS
# ============================================================

print("\nComputing baseline scores...")

S_baseline = {
    "MeanP": meanp_scores(Q, X, M),

    "Max": qc_scores(
        Q, X, M, "max"
    ),

    "TopK=5": qc_scores(
        Q, X, M, "topk", k=5
    ),

    "LSE=0.01": qc_scores(
        Q, X, M, "lse", tau=0.01
    ),
}

# Mỗi method chứa một list rank vector.
# Baseline chỉ có một rank vector.
rank_data = {}

for name, scores in S_baseline.items():
    rank_data[name] = [
        get_test_ranks(scores)
    ]


# ============================================================
# 5. LOAD ATTENTION AND DIFFERENTIAL ATTENTION
# ============================================================

print("\nLoading trained pooling models' predictions...")

for model_name, file_prefix in [
    ("Attention", "attn"),
    ("Diff Attention", "diff"),
]:

    rank_data[model_name] = []

    for seed in SEEDS:

        pred_path = (
            PRED_DIR
            / f"retrieval_pool_{file_prefix}_seed{seed}.npz"
        )

        if not pred_path.exists():
            raise FileNotFoundError(
                f"Missing prediction file: {pred_path}\n"
                "Hãy chạy lại code training có lưu predictions trước."
            )

        with np.load(pred_path, allow_pickle=False) as data:

            # Kiểm tra dữ liệu có cùng thứ tự query hay không.
            saved_gt = np.asarray(data["gt"])
            saved_query_vids = np.asarray(data["query_vids"])
            saved_is_dev = np.asarray(data["is_dev"])

            if not np.array_equal(saved_gt, np.asarray(gt_idx)):
                raise ValueError(
                    f"Ground truth mismatch: {pred_path}"
                )

            if not np.array_equal(saved_query_vids, query_vids):
                raise ValueError(
                    f"Query video IDs mismatch: {pred_path}"
                )

            if not np.array_equal(saved_is_dev, ~is_test):
                raise ValueError(
                    f"DEV/TEST split mismatch: {pred_path}"
                )

            scores = np.asarray(data["scores"])

            r = get_test_ranks(scores)

            rank_data[model_name].append(r)

    print(
        model_name,
        "| seeds:", len(rank_data[model_name])
    )


# ============================================================
# 6. CHECK RANK DATA
# ============================================================

n_test = len(gt_test)

for name, rank_list in rank_data.items():

    for r in rank_list:

        if len(r) != n_test:
            raise ValueError(
                f"Wrong number of TEST queries in {name}"
            )

print("\nMethods:", list(rank_data.keys()))


# ============================================================
# 7. POINT ESTIMATES
# ============================================================

def average_seed_metrics(rank_list):

    seed_metrics = [
        metrics_from_ranks(r)
        for r in rank_list
    ]

    return {
        metric: float(
            np.mean([x[metric] for x in seed_metrics])
        )
        for metric in ("R@1", "R@5", "R@10", "MedR")
    }


point = {
    name: average_seed_metrics(rank_list)
    for name, rank_list in rank_data.items()
}


# ============================================================
# 8. CLUSTER BOOTSTRAP SETUP
# ============================================================

# Lấy mẫu video cluster, không lấy mẫu từng query.
unique_videos = np.unique(query_vids_test)

cluster_indices = {
    vid: np.where(query_vids_test == vid)[0]
    for vid in unique_videos
}

n_clusters = len(unique_videos)

print(
    "\nBootstrap:",
    N_BOOT,
    "iterations |",
    n_clusters,
    "video clusters"
)


def bootstrap_indices():

    sampled_videos = rng.choice(
        unique_videos,
        size=n_clusters,
        replace=True
    )

    # Nếu một video được chọn nhiều lần,
    # query của video đó cũng được lặp lại tương ứng.
    return np.concatenate([
        cluster_indices[vid]
        for vid in sampled_videos
    ])


# ============================================================
# 9. PAIRED CLUSTER BOOTSTRAP
# ============================================================

method_names = list(rank_data.keys())

# boot_metrics[method][iteration, metric]
metric_names = ["R@1", "R@5", "R@10", "MedR"]

boot_metrics = {
    name: np.zeros(
        (N_BOOT, len(metric_names)),
        dtype=np.float64
    )
    for name in method_names
}

# Lưu R@1 cho paired differences.
boot_r1 = {
    name: np.zeros(N_BOOT, dtype=np.float64)
    for name in method_names
}

for b in range(N_BOOT):

    idx = bootstrap_indices()

    for name, rank_list in rank_data.items():

        # Mỗi seed được đánh giá trên cùng bootstrap sample.
        seed_values = []

        for r in rank_list:

            rb = r[idx]

            seed_values.append([
                np.mean(rb < 1) * 100,
                np.mean(rb < 5) * 100,
                np.mean(rb < 10) * 100,
                np.median(rb + 1),
            ])

        # Trung bình metric qua các seeds.
        values = np.mean(seed_values, axis=0)

        boot_metrics[name][b] = values
        boot_r1[name][b] = values[0]

    if (b + 1) % 1000 == 0:
        print(
            f"  bootstrap {b + 1}/{N_BOOT}"
        )


# ============================================================
# 10. 95% CI FOR EACH METHOD
# ============================================================

table1 = {}

for name in method_names:

    table1[name] = {}

    for j, metric in enumerate(metric_names):

        samples = boot_metrics[name][:, j]

        lo, hi = np.percentile(
            samples,
            [2.5, 97.5]
        )

        table1[name][metric] = {
            "mean": round(point[name][metric], 2),
            "ci95": [
                round(float(lo), 2),
                round(float(hi), 2)
            ]
        }


# ============================================================
# 11. PAIRED DIFFERENCES IN R@1
# ============================================================

pairwise = {}

for name_a, name_b in combinations(method_names, 2):

    # Positive delta means A is better than B.
    delta_point = (
        point[name_a]["R@1"]
        - point[name_b]["R@1"]
    )

    delta_boot = (
        boot_r1[name_a]
        - boot_r1[name_b]
    )

    lo, hi = np.percentile(
        delta_boot,
        [2.5, 97.5]
    )

    key = f"{name_a} - {name_b}"

    pairwise[key] = {
        "delta_R@1": round(float(delta_point), 2),

        "ci95": [
            round(float(lo), 2),
            round(float(hi), 2)
        ],

        "ci_excludes_zero": bool(
            lo > 0 or hi < 0
        )
    }


# ============================================================
# 12. PRINT TABLE 1
# ============================================================

print("\n" + "=" * 95)
print("TABLE 1. VIDEO RETRIEVAL PERFORMANCE ON TEST")
print("=" * 95)

print(
    f"{'Method':<22}"
    f"{'R@1':>19}"
    f"{'R@5':>19}"
    f"{'R@10':>19}"
    f"{'MedR':>19}"
)

print("-" * 98)

for name in method_names:

    row = f"{name:<22}"

    for metric in metric_names:

        result = table1[name][metric]

        mean = result["mean"]
        lo, hi = result["ci95"]

        row += (
            f"{mean:.2f} [{lo:.2f}, {hi:.2f}]"
            .rjust(19)
        )

    print(row)


# ============================================================
# 13. PRINT PAIRED R@1 DIFFERENCES
# ============================================================

print("\n" + "=" * 95)
print("PAIRED CLUSTER BOOTSTRAP: R@1 DIFFERENCES")
print("=" * 95)

print(
    f"{'Comparison':<35}"
    f"{'Delta R@1':>12}"
    f"{'95% CI':>28}"
    f"{'Excludes 0':>14}"
)

print("-" * 95)

for name, result in pairwise.items():

    lo, hi = result["ci95"]

    print(
        f"{name:<35}"
        f"{result['delta_R@1']:>12.2f}"
        f"{f'[{lo:.2f}, {hi:.2f}]':>28}"
        f"{str(result['ci_excludes_zero']):>14}"
    )


# ============================================================
# 14. SAVE RESULTS
# ============================================================

output = {
    "config": {
        "n_bootstrap": N_BOOT,
        "bootstrap_seed": BOOT_SEED,
        "bootstrap_unit": "video_cluster",
        "paired": True,
        "training_seeds": SEEDS,
        "test_queries": int(n_test),
        "test_video_clusters": int(n_clusters),
        "metrics": metric_names,
    },

    "table1": table1,

    "paired_R1_differences": pairwise,
}

out_path = RESULT_DIR / "retrieval_table1_bootstrap.json"

with open(out_path, "w") as f:
    json.dump(output, f, indent=2)

print("\nSaved:", out_path)
