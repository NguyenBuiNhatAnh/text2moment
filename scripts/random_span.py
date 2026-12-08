import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_jsonl
from src.metrics import r1_at_iou

ROOT = Path(__file__).resolve().parents[1]
train = load_jsonl("train")
lens = np.array([e - s for d in train for s, e in d["relevant_windows"]])   # độ dài mọi window ở train
val = load_jsonl("val")
dev = set(json.load(open(ROOT / "results/split.json"))["dev"])
test = [d for d in val if d["vid"] not in dev]
G = [d["relevant_windows"] for d in test]

runs = []
for seed in range(20):
    rng = np.random.RandomState(seed)
    P = []
    for d in test:
        L = min(float(rng.choice(lens)), float(d["duration"]))
        st = rng.uniform(0, d["duration"] - L)
        P.append([[st, st + L, 1.0]])
    runs.append(r1_at_iou(P, G))
res = {k: f"{np.mean([r[k] for r in runs]):.2f} ± {np.std([r[k] for r in runs]):.2f}" for k in runs[0]}
print(f"Random span (test, {len(test)} query, 20 seed):", res)
json.dump(res, open(ROOT / "results/random_span.json", "w"), indent=2)
