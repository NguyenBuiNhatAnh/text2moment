import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.localization import load_model, predict, ROOT

val = [json.loads(l) for l in open(ROOT / "moment_detr/data/highlight_val_release.jsonl")]
model, dev = load_model()
print("device:", dev)
preds = predict(model, dev, [(d["vid"], d["qid"]) for d in val])

out = ROOT / "results/val_oracle_preds.jsonl"
out.parent.mkdir(exist_ok=True)
with open(out, "w") as f:
    for d, p in zip(val, preds):
        f.write(json.dumps(dict(qid=d["qid"], query=d["query"], vid=d["vid"],
                                pred_relevant_windows=p["windows"],
                                pred_saliency_scores=p["saliency"])) + "\n")
print("saved", out)
