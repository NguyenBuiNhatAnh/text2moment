import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.retrieval import build_gallery, qc_scores
from src.zeroshot import localize
from src.metrics import e2e_r1, top1_span, best_iou
from src.localization import load_model, predict

ROOT = Path(__file__).resolve().parents[1]

# ---------------- Config ----------------
W, LAM, KMAX = 3, 0.25, 10
ALPHAS = [round(a, 1) for a in np.arange(0, 1.01, 0.1)]

N_BOOT = 10_000
BOOT_SEED = 42
THRESHOLDS = (0.5, 0.7)

# ---------------- Load data ----------------
ann, vids, vid2i, X, M, Q, gt_idx = build_gallery("val")

with open(ROOT / "results/split.json") as f:
    dev = set(json.load(f)["dev"])

is_dev = np.array([d["vid"] in dev for d in ann])
is_test = ~is_dev

G = [d["relevant_windows"] for d in ann]
gt_vids = [d["vid"] for d in ann]

test_idx = np.where(is_test)[0]
dev_idx = np.where(is_dev)[0]

# ---------------- Retrieval candidates ----------------
S = qc_scores(Q, X, M, "topk", k=5)

# Candidate video indices, sorted by retrieval score.
cand = np.argsort(-S, axis=1)[:, :KMAX]
vs = np.take_along_axis(S, cand, axis=1)

# ---------------- Zero-shot localization ----------------
zs_span = []
zs_sc = np.zeros(cand.shape, dtype=np.float32)

for n in range(len(ann)):
    row = []

    for j, v in enumerate(cand[n]):
        T = int(M[v].sum())

        # Giữ nguyên giả định 2 giây/frame của script gốc.
        sp = localize(X[v, :T] @ Q[n], 2 * T, W, LAM)

        row.append(sp)
        zs_sc[n, j] = sp[0][2]

    zs_span.append(row)

# ---------------- Moment-DETR localization ----------------
model, device = load_model()

pairs = [
    (vids[v], ann[n]["qid"])
    for n in range(len(ann))
    for v in cand[n]
]

out = predict(model, device, pairs)

md_span = [
    [out[n * KMAX + j]["windows"] for j in range(KMAX)]
    for n in range(len(ann))
]

md_p = np.array([
    [md_span[n][j][0][2] for j in range(KMAX)]
    for n in range(len(ann))
])

md_p = np.clip(md_p, 1e-4, 1 - 1e-4)
md_sc = np.log(md_p / (1 - md_p))


# ---------------- Reranking utilities ----------------
def z(a):
    """Z-score across candidate videos, independently for each query."""
    return (a - a.mean(axis=1, keepdims=True)) / (
        a.std(axis=1, keepdims=True) + 1e-6
    )


def select_predictions(span, sc, K, alpha, indices):
    """
    Select one candidate video and its top predicted temporal window
    for each query in indices.
    """
    fused = (
        alpha * z(vs[:, :K])
        + (1 - alpha) * z(sc[:, :K])
    )

    pick = fused.argmax(axis=1)

    pred_vids = [
        vids[cand[n, pick[n]]]
        for n in indices
    ]

    pred_spans = [
        span[n][pick[n]]
        for n in indices
    ]

    return pred_vids, pred_spans


def evaluate(span, sc, K, alpha, indices):
    """Evaluate one configuration on the specified query indices."""
    pred_vids, pred_spans = select_predictions(
        span, sc, K, alpha, indices
    )

    gt_v = [gt_vids[n] for n in indices]
    gt_w = [G[n] for n in indices]

    result = e2e_r1(pred_vids, pred_spans, gt_v, gt_w)

    result["video_acc@1"] = round(
        100 * np.mean([
            pred_vids[i] == gt_v[i]
            for i in range(len(indices))
        ]),
        2
    )

    return result


# ---------------- Tune alpha on DEV ----------------
res = {}
configs = {}

for src, span, sc in [
    ("zero-shot", zs_span, zs_sc),
    ("Moment-DETR", md_span, md_sc),
]:
    for K in (5, 10):

        dev_results = {
            a: evaluate(span, sc, K, a, dev_idx)
            for a in ALPHAS
        }

        # Chọn alpha theo E2E-R1@0.5, sau đó E2E-R1@0.7.
        best_alpha = max(
            ALPHAS,
            key=lambda a: (
                dev_results[a]["E2E-R1@0.5"],
                dev_results[a]["E2E-R1@0.7"],
            )
        )

        print(
            f"\n[{src}, K={K}] DEV E2E-R1@0.5:",
            " ".join(
                f"{a}:{dev_results[a]['E2E-R1@0.5']}"
                for a in ALPHAS
            ),
            f"-> alpha={best_alpha}"
        )

        # TEST evaluation with alpha selected on DEV.
        key = f"{src} K={K}"

        res[key] = {
            "alpha": best_alpha,
            "test": evaluate(span, sc, K, best_alpha, test_idx),
            "test_no_rerank(alpha=1)": evaluate(
                span, sc, K, 1.0, test_idx
            ),
        }

        # Lưu prediction flags để bootstrap, không cần inference lại.
        configs[f"{src} K={K} rerank"] = (
            span, sc, K, best_alpha
        )

        configs[f"{src} K={K} no_rerank"] = (
            span, sc, K, 1.0
        )


# ---------------- Create TEST flags ----------------
# Mỗi hàng tương ứng một query TEST.
# Các cột: video_acc@1, E2E-R1@0.5, E2E-R1@0.7.
flags = {}

for name, (span, sc, K, alpha) in configs.items():

    pred_vids, pred_spans = select_predictions(
        span, sc, K, alpha, test_idx
    )

    f = np.zeros((len(test_idx), 3), dtype=np.uint8)

    for i, n in enumerate(test_idx):
        correct_video = pred_vids[i] == gt_vids[n]

        f[i, 0] = int(correct_video)

        if correct_video:
            pred_window = top1_span(pred_spans[i])
            iou = best_iou(pred_window, G[n])

            f[i, 1] = int(iou >= 0.5)
            f[i, 2] = int(iou >= 0.7)

    flags[name] = f


# ---------------- Cluster bootstrap by GT video ----------------
# Resample video clusters, keeping all queries belonging to each video.
test_gt_vids = [gt_vids[n] for n in test_idx]

unique_videos = list(dict.fromkeys(test_gt_vids))
video_to_cluster = {
    vid: i for i, vid in enumerate(unique_videos)
}

cluster_idx = np.array([
    video_to_cluster[vid]
    for vid in test_gt_vids
])

n_videos = len(unique_videos)
n_queries = len(test_idx)

cluster_counts = np.bincount(
    cluster_idx,
    minlength=n_videos
)

assert len(cluster_idx) == n_queries
assert cluster_counts.sum() == n_queries
assert len(unique_videos) == len(set(test_gt_vids))

# One shared bootstrap sample matrix for all methods.
rng = np.random.RandomState(BOOT_SEED)

sampled_clusters = rng.randint(
    0,
    n_videos,
    size=(N_BOOT, n_videos)
)

# Denominator for each bootstrap replicate.
boot_den = cluster_counts[sampled_clusters].sum(axis=1)

assert np.all(boot_den > 0)


def bootstrap_metrics(f):
    """
    f shape: (n_test_queries, 3)

    Returns bootstrap estimates for:
      video_acc@1
      E2E-R1@0.5
      E2E-R1@0.7
    """
    per_cluster = np.zeros(
        (n_videos, f.shape[1]),
        dtype=np.float64
    )

    np.add.at(per_cluster, cluster_idx, f)

    numerators = per_cluster[sampled_clusters].sum(axis=1)

    return 100.0 * numerators / boot_den[:, None]


def percentile_ci(samples):
    return [
        round(float(x), 2)
        for x in np.percentile(samples, [2.5, 97.5])
    ]


# Point estimates and 95% CIs.
metric_names = [
    "video_acc@1",
    "E2E-R1@0.5",
    "E2E-R1@0.7",
]

bootstrap_samples = {}
bootstrap_results = {}

for name, f in flags.items():
    bs = bootstrap_metrics(f)
    bootstrap_samples[name] = bs

    point = 100.0 * f.mean(axis=0)

    bootstrap_results[name] = {
        metric_names[j]: {
            "point": round(float(point[j]), 2),
            "ci95": percentile_ci(bs[:, j]),
        }
        for j in range(3)
    }


# ---------------- Paired bootstrap differences ----------------
def paired_difference(name_a, name_b):
    """
    Difference = A - B, in percentage points.
    Uses identical bootstrap cluster samples for A and B.
    """
    diff = (
        bootstrap_samples[name_a]
        - bootstrap_samples[name_b]
    )

    point = 100.0 * (
        flags[name_a].mean(axis=0)
        - flags[name_b].mean(axis=0)
    )

    return {
        metric_names[j]: {
            "difference": round(float(point[j]), 2),
            "ci95": percentile_ci(diff[:, j]),
        }
        for j in range(3)
    }


comparisons = {}

# Rerank vs. no-rerank, same localization method and K.
for src in ("zero-shot", "Moment-DETR"):
    for K in (5, 10):
        a = f"{src} K={K} rerank"
        b = f"{src} K={K} no_rerank"

        comparisons[f"{a} minus no-rerank"] = (
            paired_difference(a, b)
        )

# Zero-shot vs. Moment-DETR, same K and each method's selected alpha.
for K in (5, 10):
    a = f"zero-shot K={K} rerank"
    b = f"Moment-DETR K={K} rerank"

    comparisons[
        f"zero-shot K={K} minus Moment-DETR K={K}"
    ] = paired_difference(a, b)

# K=5 vs. K=10, same localization method.
for src in ("zero-shot", "Moment-DETR"):
    a = f"{src} K=5 rerank"
    b = f"{src} K=10 rerank"

    comparisons[
        f"{src} K=5 minus K=10"
    ] = paired_difference(a, b)


# ---------------- Save outputs ----------------
output = {
    "bootstrap": {
        "method": "paired cluster bootstrap by ground-truth video",
        "n_boot": N_BOOT,
        "seed": BOOT_SEED,
        "confidence_level": 0.95,
        "n_test_queries": int(n_queries),
        "n_test_videos": int(n_videos),
        "metrics": metric_names,
        "difference_direction": "first method minus second method",
        "alpha_tuned_on": "DEV",
        "alpha_retuned_on_test": False,
    },
    "selected_configs": res,
    "test_metrics_with_ci95": bootstrap_results,
    "paired_comparisons": comparisons,
}

out_json = ROOT / "results/e2e_rerank_bootstrap.json"
out_json.parent.mkdir(parents=True, exist_ok=True)

with open(out_json, "w") as f:
    json.dump(output, f, indent=2)

out_npz = ROOT / "results/e2e_rerank_flags.npz"
np.savez_compressed(
    out_npz,
    test_indices=test_idx,
    test_gt_video_ids=np.asarray(test_gt_vids),
    **{
        name.replace(" ", "_").replace("-", "_"): value
        for name, value in flags.items()
    }
)


# ---------------- Print summary ----------------
print(
    f"\nTEST: {n_queries} queries, "
    f"{n_videos} GT videos"
)

print("\nTEST metrics with 95% cluster-bootstrap CI:")
for name, metrics in bootstrap_results.items():
    print(f"\n{name}")

    for metric, value in metrics.items():
        lo, hi = value["ci95"]
        print(
            f"  {metric:<15} "
            f"{value['point']:.2f} "
            f"[{lo:.2f}, {hi:.2f}]"
        )

print("\nPaired comparisons (percentage points):")
for name, metrics in comparisons.items():
    print(f"\n{name}")

    for metric, value in metrics.items():
        lo, hi = value["ci95"]
        print(
            f"  {metric:<15} "
            f"{value['difference']:+.2f} "
            f"[{lo:+.2f}, {hi:+.2f}]"
        )

print(f"\nSaved: {out_json}")
print(f"Saved: {out_npz}")