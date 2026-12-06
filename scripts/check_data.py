import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_jsonl, FEAT

ROOT = Path(__file__).resolve().parents[1]
ann = {s: load_jsonl(s) for s in ["train", "val", "test"]}
rep = {}


def w2c(wins):
    """Đổi window (giây) sang chỉ số clip 2 giây."""
    return sorted({i for s, e in wins for i in range(int(s // 2), int(np.ceil(e / 2)))})


# 1. Annotation (train, val: test không có ground truth)
a = dict(clip_mismatch=0, clip_mismatch_with_odd_boundary=0, sal_len_mismatch=0,
         win_out_of_range=0, win_start_ge_end=0, clip_id_out_of_range=0)
examples = []
for s in ["train", "val"]:
    for d in ann[s]:
        wins, ids = d["relevant_windows"], d["relevant_clip_ids"]
        if w2c(wins) != sorted(ids):
            a["clip_mismatch"] += 1
            odd = any(x % 2 != 0 for w in wins for x in w)
            a["clip_mismatch_with_odd_boundary"] += int(odd)
            if len(examples) < 5:
                examples.append(dict(split=s, qid=d["qid"], windows=wins,
                                     clip_ids_head=ids[:6], clip_ids_len=len(ids), w2c_len=len(w2c(wins))))
        a["sal_len_mismatch"] += int(len(d["saliency_scores"]) != len(ids))
        a["win_out_of_range"] += int(any(st < 0 or e > d["duration"] for st, e in wins))
        a["win_start_ge_end"] += int(any(st >= e for st, e in wins))
        a["clip_id_out_of_range"] += int(any(i < 0 or i >= np.ceil(d["duration"] / 2) for i in ids))

all_q = [d["qid"] for s in ann for d in ann[s]]
a["dup_qid"] = len(all_q) - len(set(all_q))
vs = {s: {d["vid"] for d in ann[s]} for s in ann}
a["overlap_train_val"] = len(vs["train"] & vs["val"])
a["overlap_train_test"] = len(vs["train"] & vs["test"])
a["overlap_val_test"] = len(vs["val"] & vs["test"])
rep["annotation"] = a
rep["clip_mismatch_examples"] = examples

# 2. Feature video
v = dict(missing=0, nan_or_inf=0, dim_not_512=0, t_mismatch=0, t_gt_75=0, zero_vec=0)
norm_means = []
for s, items in ann.items():
    for vid, dur in {d["vid"]: d["duration"] for d in items}.items():
        p = FEAT / "clip_features" / f"{vid}.npz"
        if not p.exists():
            v["missing"] += 1
            continue
        x = np.load(p)["features"].astype(np.float32)
        v["nan_or_inf"] += int(not np.isfinite(x).all())
        v["dim_not_512"] += int(x.shape[1] != 512)
        v["t_mismatch"] += int(abs(len(x) - dur / 2) > 1)
        v["t_gt_75"] += int(len(x) > 75)
        n = np.linalg.norm(x, axis=1)
        v["zero_vec"] += int((n < 1e-6).any())
        norm_means.append(float(n.mean()))
v["n_videos_checked"] = len(norm_means)
v["norm_mean_min_max"] = [round(min(norm_means), 2), round(max(norm_means), 2)]
rep["video_feature"] = v

# 3. Feature text
t = dict(missing=0, nan_or_inf=0, bad_shape=0)
for s, items in ann.items():
    for d in items:
        p = FEAT / "clip_text_features" / f"qid{d['qid']}.npz"
        if not p.exists():
            t["missing"] += 1
            continue
        z = np.load(p)
        pool, tok = z["pooler_output"], z["last_hidden_state"]
        t["nan_or_inf"] += int(not (np.isfinite(pool).all() and np.isfinite(tok).all()))
        t["bad_shape"] += int(pool.shape != (512,) or tok.ndim != 2 or tok.shape[1] != 512)
rep["text_feature"] = t

# 4. Chia dev/test
sp = json.load(open(ROOT / "results/split.json"))
dev, test = set(sp["dev"]), set(sp["test"])
n_test_q = sum(d["vid"] in test for d in ann["val"])
rep["split"] = dict(dev_vids=len(dev), test_vids=len(test), overlap=len(dev & test),
                    covers_val=(dev | test) == vs["val"],
                    dev_queries=len(ann["val"]) - n_test_q, test_queries=n_test_q)

print(json.dumps(rep, indent=2, default=str))
json.dump(rep, open(ROOT / "results/data_check.json", "w"), indent=2, default=str)
