import numpy as np


def smooth(s, w):
    if w <= 1:
        return s
    sp = np.pad(s, w // 2, mode="edge")
    return np.convolve(sp, np.ones(w) / w, mode="valid")


def segments(mask):
    segs, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            segs.append((i, j)); i = j + 1
        else:
            i += 1
    return segs


def localize(s, dur, w=3, lam=0.25, fb=2):
    """s: similarity từng clip. Trả về list [start, end, score] (giây), sắp giảm dần."""
    s2 = smooth(s, w)
    segs = segments(s2 >= s2.mean() + lam * s2.std())
    if not segs:
        a = int(s2.argmax()); segs = [(max(0, a - fb), min(len(s2) - 1, a + fb))]
    out = [[2.0 * a, float(min(2 * (b + 1), dur)), float(s2[a:b + 1].mean())] for a, b in segs]
    return sorted(out, key=lambda x: -x[2])
