"""Metric tự viết. Quy ước dữ liệu:
   pred_windows : list [[start, end, score], ...]  (giây, có thể chưa sắp)
   gt_windows   : list [[start, end], ...]         (relevant_windows trong annotation)
"""


def iou_1d(a, b):
    """IoU của hai đoạn [start, end]."""
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def top1_span(pred_windows):
    """Đoạn có score cao nhất."""
    return max(pred_windows, key=lambda w: w[2])[:2]


def best_iou(span, gt_windows):
    """IoU lớn nhất giữa span và từng GT window (query có nhiều đoạn đúng)."""
    return max(iou_1d(span, w[:2]) for w in gt_windows)


def r1_at_iou(all_pred_windows, all_gt_windows, thrs=(0.5, 0.7)):
    """Localization R1: dự đoán top-1 có IoU >= ngưỡng với một GT window."""
    ious = [best_iou(top1_span(p), g) for p, g in zip(all_pred_windows, all_gt_windows)]
    return {f"R1@{t}": round(100 * sum(i >= t for i in ious) / len(ious), 2) for t in thrs}


def e2e_r1(pred_vids, all_pred_windows, gt_vids, all_gt_windows, thrs=(0.5, 0.7)):
    """E2E R1: cả video lẫn đoạn đều đúng. Mẫu số = TẤT CẢ query."""
    ok = {t: 0 for t in thrs}
    for pv, pw, gv, gw in zip(pred_vids, all_pred_windows, gt_vids, all_gt_windows):
        if pv != gv:
            continue                       # sai video thì sai luôn
        i = best_iou(top1_span(pw), gw)
        for t in thrs:
            ok[t] += i >= t
    n = len(gt_vids)
    return {f"E2E-R1@{t}": round(100 * ok[t] / n, 2) for t in thrs}
