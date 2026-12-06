import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttnPool(nn.Module):
    """Mean pooling làm query, các clip làm key/value.
    diff=False : out = a1 @ V
    diff=True  : out = (a1 - lam * a2) @ V, a2 có q2/k2 riêng (differential attention).
    Video vector = normalize(mean + Wo(out)), Wo khởi tạo 0 => lúc đầu đúng bằng meanP."""

    def __init__(self, d=512, dk=128, diff=True, lam_init=0.3, p_drop=0.1):
        super().__init__()
        self.diff, self.dk = diff, dk
        self.q1, self.k1 = nn.Linear(d, dk), nn.Linear(d, dk)
        if diff:
            self.q2, self.k2 = nn.Linear(d, dk), nn.Linear(d, dk)
            self.lam_raw = nn.Parameter(torch.tensor(math.log(lam_init / (1 - lam_init))))
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)
        self.drop = nn.Dropout(p_drop)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def _att(self, m, C, mask, q, k):
        s = torch.einsum("bd,btd->bt", q(m), k(C)) / math.sqrt(self.dk)
        return F.softmax(s.masked_fill(~mask, -1e4), dim=-1)

    def forward(self, C, mask):
        mf = mask.float().unsqueeze(-1)
        m = (C * mf).sum(1) / mf.sum(1)
        w = self._att(m, C, mask, self.q1, self.k1)
        if self.diff:
            w = w - torch.sigmoid(self.lam_raw) * self._att(m, C, mask, self.q2, self.k2)
        out = torch.einsum("bt,btd->bd", w, self.v(C))
        return F.normalize(m + self.o(self.drop(out)), dim=-1)
