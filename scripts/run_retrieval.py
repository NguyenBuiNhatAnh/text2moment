import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval import build_gallery, meanp_scores, recall_at_k

ROOT = Path(__file__).resolve().parents[1]
ann, vids, vid2i, X, M, Q, gt_idx = build_gallery("val")
print("gallery:", len(vids), "| query:", len(ann), "| X:", X.shape, "| Q:", Q.shape)

S = meanp_scores(Q, X, M)
print("score matrix:", S.shape)

split = json.load(open(ROOT / "results/split.json"))
dev = set(split["dev"])
is_dev = np.array([d["vid"] in dev for d in ann])

res = {"method": "CLIP meanP (frozen ViT-B/32 features)",
       "gallery": len(vids), "n_query": len(ann),
       "random_R@1": round(100 / len(vids), 3),
       "all": recall_at_k(S, gt_idx),
       "dev": recall_at_k(S, gt_idx, sel=is_dev),
       "test": recall_at_k(S, gt_idx, sel=~is_dev)}
print(json.dumps(res, indent=2))
json.dump(res, open(ROOT / "results/retrieval_meanp.json", "w"), indent=2)
