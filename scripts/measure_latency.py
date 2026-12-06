import json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval import build_gallery
from src.zeroshot import localize
from src.localization import load_model, _video_input, _text_input   # import này thêm moment_detr vào sys.path
from utils.tensor_utils import pad_sequences_1d
import clip

ROOT = Path(__file__).resolve().parents[1]
dev_ = "cuda" if torch.cuda.is_available() else "cpu"
sync = (lambda: torch.cuda.synchronize()) if dev_ == "cuda" else (lambda: None)

ann, vids, vid2i, X, M, Q, gt_idx = build_gallery("val")
dev = set(json.load(open(ROOT / "results/split.json"))["dev"])
idx = [n for n, d in enumerate(ann) if d["vid"] not in dev][:100]

Xt, Mt = torch.from_numpy(X).to(dev_), torch.from_numpy(M).to(dev_)
clip_model, _ = clip.load("ViT-B/32", device=dev_)
md_model, device = load_model(dev_)

def timeit(fn, n_warm=5):
    for n in idx[:n_warm]:
        fn(n)
    ts = []
    for n in idx:
        sync(); t = time.perf_counter(); fn(n); sync()
        ts.append((time.perf_counter() - t) * 1000)
    return {"median_ms": round(float(np.median(ts)), 2), "p95_ms": round(float(np.percentile(ts, 95)), 2)}

@torch.no_grad()
def f_text(n):
    clip_model.encode_text(clip.tokenize([ann[n]["query"]]).to(dev_))

@torch.no_grad()
def f_retrieval(n):                       # top-k pooling trên cả gallery 1519 video
    q = torch.from_numpy(Q[n]).to(dev_)
    s = torch.einsum("d,vtd->vt", q, Xt).masked_fill(~Mt, -1e4)
    s.topk(5, -1).values.mean(-1).argmax()

v_sel = {n: int(np.argmax(np.zeros(1))) for n in idx}
def f_zeroshot(n):                        # tìm đoạn trên video đúng
    v = gt_idx[n]; T = int(M[v].sum())
    localize(X[v, :T] @ Q[n], 2 * T, 3, 0.25)

pre = {n: (_video_input(ann[n]["vid"]), _text_input(ann[n]["qid"])) for n in idx}
@torch.no_grad()
def f_momentdetr(n):                      # chỉ phần forward, feature đã nạp sẵn trong RAM
    vf, tf = pre[n]
    sv, vm = pad_sequences_1d([vf], dtype=torch.float32, device=device, fixed_length=None)
    st, tm = pad_sequences_1d([tf], dtype=torch.float32, device=device, fixed_length=None)
    md_model(src_vid=sv, src_vid_mask=vm, src_txt=st, src_txt_mask=tm)

res = {"device": torch.cuda.get_device_name(0) if dev_ == "cuda" else "cpu",
       "n_queries": len(idx), "gallery": len(vids),
       "CLIP text encode": timeit(f_text),
       "retrieval top-k (1519 videos)": timeit(f_retrieval),
       "zero-shot localization": timeit(f_zeroshot),
       "Moment-DETR forward": timeit(f_momentdetr)}
for k, v in res.items():
    print(f"{k:<32}{v}")
json.dump(res, open(ROOT / "results/latency.json", "w"), indent=2)
