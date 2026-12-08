import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
dev = set(json.load(open(ROOT / "results/split.json"))["dev"])
gt = [json.loads(l) for l in open(ROOT / "moment_detr/data/highlight_val_release.jsonl")]
keep = {d["qid"] for d in gt if d["vid"] not in dev}

def filt(src, dst):
    n = 0
    with open(dst, "w") as f:
        for l in open(src):
            if json.loads(l)["qid"] in keep:
                f.write(l); n += 1
    print(dst.name, n)

filt(ROOT / "moment_detr/data/highlight_val_release.jsonl", ROOT / "results/val_test_gt.jsonl")
for n in ["val_oracle", "val_zeroshot"]:
    filt(ROOT / f"results/{n}_preds.jsonl", ROOT / f"results/{n}_preds_test.jsonl")
