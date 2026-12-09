import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "moment_detr"
sys.path.insert(0, str(REPO))     # để import moment_detr, utils

from moment_detr.model import build_transformer, build_position_encoding, MomentDETR
from moment_detr.span_utils import span_cxw_to_xx
from utils.tensor_utils import pad_sequences_1d

CKPT = REPO / "run_on_video/moment_detr_ckpt/model_best.ckpt"
FEAT = REPO / "features"


def load_model(device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    a = ckpt["opt"]
    transformer = build_transformer(a)
    pos, txt_pos = build_position_encoding(a)
    model = MomentDETR(
        transformer, pos, txt_pos,
        txt_dim=a.t_feat_dim, vid_dim=a.v_feat_dim, num_queries=a.num_queries,
        input_dropout=a.input_dropout, aux_loss=a.aux_loss,
        contrastive_align_loss=a.contrastive_align_loss,
        contrastive_hdim=a.contrastive_hdim, span_loss_type=a.span_loss_type,
        use_txt_pos=a.use_txt_pos, n_input_proj=a.n_input_proj)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), device


def _video_input(vid):
    x = np.load(FEAT / "clip_features" / f"{vid}.npz")["features"].astype(np.float32)
    v = F.normalize(torch.from_numpy(x), dim=-1, eps=1e-5)
    T = len(v)
    st = torch.arange(0, T, 1.0) / T                       # TEF: (T, 2)
    return torch.cat([v, torch.stack([st, st + 1.0 / T], 1)], dim=1)   # (T, 514)


def _text_input(qid):
    t = np.load(FEAT / "clip_text_features" / f"qid{qid}.npz")["last_hidden_state"]
    return F.normalize(torch.from_numpy(t.astype(np.float32)), dim=-1, eps=1e-5)   # (L, 512)


def postprocess(rows, clip_len=2, max_ts=150):
    """Mirror of PostProcessorDETR(("clip_ts", "round_multiple")) used in moment_detr/inference.py."""
    w = torch.tensor(rows)
    s = torch.clamp(w[:, :2], min=0, max=max_ts)
    s = torch.round(s / clip_len) * clip_len
    out = torch.cat([s, w[:, 2:3]], dim=1).tolist()
    return [e[:2] + [float(f"{e[2]:.4f}")] for e in out]


@torch.no_grad()
def predict(model, device, pairs, bsz=64, clip_len=2):
    """pairs: list[(vid, qid)]. Trả về list dict cùng thứ tự:
       windows = [[st, ed, score], ...] sắp giảm dần theo score (giây)
       saliency = list độ dài T."""
    out = []
    for i in range(0, len(pairs), bsz):
        chunk = pairs[i:i + bsz]
        vf = [_video_input(v) for v, _ in chunk]
        tf = [_text_input(q) for _, q in chunk]
        src_vid, vid_mask = pad_sequences_1d(vf, dtype=torch.float32, device=device, fixed_length=None)
        src_txt, txt_mask = pad_sequences_1d(tf, dtype=torch.float32, device=device, fixed_length=None)
        o = model(src_vid=src_vid, src_vid_mask=vid_mask, src_txt=src_txt, src_txt_mask=txt_mask)

        score = F.softmax(o["pred_logits"], -1)[..., 0].cpu()      # (B, 10)
        spans = o["pred_spans"].cpu()                               # (B, 10, 2) cxw chuẩn hóa
        sal = o["saliency_scores"].float().cpu()                    # (B, Lpad)
        for j, x in enumerate(vf):
            T = len(x)
            sp = span_cxw_to_xx(spans[j]) * (T * clip_len)
            rows = torch.cat([sp, score[j][:, None]], dim=1).tolist()
            rows.sort(key=lambda r: r[2], reverse=True)
            rows = postprocess([[round(e, 4) for e in r] for r in rows], clip_len)
            out.append(dict(windows=rows,
                            saliency=[round(e, 4) for e in sal[j, :T].tolist()]))
        print(f"\r{min(i + bsz, len(pairs))}/{len(pairs)}", end="", flush=True)
    print()
    return out
