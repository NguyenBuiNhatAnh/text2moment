import numpy as np
import torch
from .data import load_jsonl, load_video_feats, load_text_pooled


def build_gallery(split="val"):
    """Trả về: ann, vids, vid2i, X (N,75,512), M (N,75), Q (nq,512), gt_idx (nq,)"""
    ann = load_jsonl(split)
    vids = sorted({d["vid"] for d in ann})
    vid2i = {v: i for i, v in enumerate(vids)}
    X, M = load_video_feats(vids)
    Q = load_text_pooled([d["qid"] for d in ann])
    gt_idx = np.array([vid2i[d["vid"]] for d in ann])
    return ann, vids, vid2i, X, M, Q, gt_idx


def meanp_video_vectors(X, M):
    """CLIP4Clip-style meanP: trung bình clip (bỏ clip pad) rồi L2-normalize."""
    V = (X * M[..., None]).sum(1) / M.sum(1, keepdims=True)
    return V / np.linalg.norm(V, axis=1, keepdims=True)


def meanp_scores(Q, X, M):
    return Q @ meanp_video_vectors(X, M).T          # (n_query, n_video)


def qc_scores(Q, X, M, mode="topk", k=5, tau=0.05, bsz=100):
    """Query-conditioned pooling (cải tiến, dùng sau): chấm video từ similarity từng clip."""
    Xt, Mt = torch.from_numpy(X), torch.from_numpy(M)
    nT = Mt.sum(1).float()
    out = np.zeros((len(Q), len(Xt)), dtype=np.float32)
    for i in range(0, len(Q), bsz):
        q = torch.from_numpy(Q[i:i + bsz])
        s = torch.einsum("qd,vtd->qvt", q, Xt).masked_fill(~Mt[None], -1e4) # (Q, V, T)
        if mode == "max":
            o = s.max(-1).values
        elif mode == "topk":
            o = s.topk(k, -1).values.mean(-1)
        elif mode == "lse":
            o = tau * (torch.logsumexp(s / tau, -1) - torch.log(nT)[None])
        else:
            raise ValueError(mode)
        out[i:i + bsz] = o.numpy()
    return out


def ranks(S, gt_idx):
    """Hạng 0-based của video đúng cho mỗi query (hạng 0 = đứng đầu)."""
    return (S > S[np.arange(len(S)), gt_idx][:, None]).sum(1)


def recall_at_k(S, gt_idx, ks=(1, 5, 10), sel=None):
    r = ranks(S, gt_idx)
    r = r if sel is None else r[sel]
    res = {f"R@{k}": round(float((r < k).mean() * 100), 2) for k in ks}
    res["MedR"] = int(np.median(r)) + 1
    return res
