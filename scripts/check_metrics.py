import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import iou_1d, r1_at_iou, e2e_r1

ROOT = Path(__file__).resolve().parents[1]

# 1. Phép thử IoU thủ công (đáp án tính tay)
assert abs(iou_1d([0, 10], [5, 15]) - 5 / 15) < 1e-9     # giao 5, hợp 15
assert iou_1d([0, 10], [10, 20]) == 0.0                  # chạm biên, không giao
assert iou_1d([0, 10], [0, 10]) == 1.0
assert abs(iou_1d([0, 10], [2, 4]) - 0.2) < 1e-9         # đoạn nhỏ nằm trong đoạn lớn
print("IoU: các phép thử thủ công đều đúng")

# 2. So với dự đoán của tác giả và của bạn
gt = {d["qid"]: d for d in map(json.loads, open(ROOT / "moment_detr/data/highlight_val_release.jsonl"))}

def run(path, name):
    preds = {d["qid"]: d for d in map(json.loads, open(path))}
    qids = [q for q in gt if q in preds]
    P = [preds[q]["pred_relevant_windows"] for q in qids]
    G = [gt[q]["relevant_windows"] for q in qids]
    V = [gt[q]["vid"] for q in qids]
    print(f"{name} ({len(qids)} query) | {r1_at_iou(P, G)}")
    print(f"{name} E2E khi video đúng | {e2e_r1(V, P, V, G)}   <- phải bằng dòng trên")

run(ROOT / "moment_detr/run_on_video/moment_detr_ckpt/inference_hl_val_test_code_preds.jsonl", "tác giả")
run(ROOT / "results/val_oracle_preds.jsonl", "của bạn")
