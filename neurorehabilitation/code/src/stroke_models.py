"""Compact research variants. Dimensions follow batch, time, feature."""

import torch
from torch import nn
import torch.nn.functional as F
import math

SEG = [
    "cnn",
    "bilstm",
    "bigru",
    "cnn_bilstm",
    "tcn",
    "ms_tcn",
    "asrf",
    "transformer",
    "hrtr",
    "mmta",
]
SEQ = ["raw2seq", "seg2seq", "ctc", "decoder"]
BOS, EOS = 5, 6


def position(x):
    t = torch.arange(x.size(1), device=x.device).float()[:, None]
    z = t * torch.exp(
        -math.log(10000) * torch.arange(0, x.size(-1), 2, device=x.device) / x.size(-1)
    )
    return x + torch.stack([z.sin(), z.cos()], -1).flatten(-2).to(x.dtype)


def encoder(h):
    return nn.TransformerEncoder(
        nn.TransformerEncoderLayer(
            h, 4, 2 * h, dropout=0.1, batch_first=True, activation="gelu"
        ),
        2,
        enable_nested_tensor=False,
    )


class Temporal(nn.Module):
    def __init__(self, h, dilated):
        super().__init__()
        self.dilated = dilated
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(h, h, 3, padding=d, dilation=d),
                    nn.GELU(),
                    nn.Conv1d(h, h, 1),
                    nn.Dropout(0.1),
                )
                for d in ([1, 2, 4, 8, 16] if dilated else [1, 1])
            ]
        )

    def forward(self, x):
        for op in self.layers:
            z = op(x.transpose(1, 2)).transpose(1, 2)
            x = x + z if self.dilated else z
        return x


class Membership(nn.Module):
    """Shared attention for overlapping contexts. Fuse representations at each sample."""

    def __init__(self, h):
        super().__init__()
        self.att = nn.MultiheadAttention(h, 4, batch_first=True)
        self.merge = nn.Sequential(nn.Linear(h * 3, h), nn.GELU(), nn.Dropout(0.1))
        self.norm = nn.LayerNorm(h)

    def forward(self, x):
        v = [self.att(x, x, x, need_weights=False)[0]]
        for w in [16, 48]:
            w = min(w, x.size(1))
            step = max(1, w // 2)
            ids = list(range(0, x.size(1) - w + 1, step))
            if ids[-1] != x.size(1) - w:
                ids.append(x.size(1) - w)
            idx = (
                torch.tensor(ids, device=x.device)[:, None]
                + torch.arange(w, device=x.device)
            ).flatten()
            a = x.index_select(1, idx).reshape(-1, w, x.size(-1))
            z = self.att(a, a, a, need_weights=False)[0].reshape(
                x.size(0), -1, x.size(-1)
            )
            v.append(
                torch.zeros_like(x).index_add(1, idx, z)
                / torch.bincount(idx, minlength=x.size(1))[None, :, None]
            )
        return self.norm(x + self.merge(torch.cat(v, -1)))


class Network(nn.Module):
    def __init__(self, name, d, h=64):
        super().__init__()
        if name not in SEG + SEQ or h % 4:
            raise ValueError("Unknown network or width not divisible by four")
        self.name = name
        self.proj = nn.Linear(d, h)
        if name in ["cnn", "cnn_bilstm", "ctc", "tcn", "ms_tcn", "asrf"]:
            self.conv = Temporal(h, name in ["tcn", "ms_tcn", "asrf"])
        if name in ["bigru", "bilstm", "cnn_bilstm", "ctc", "raw2seq", "seg2seq"]:
            self.rnn = (nn.LSTM if "lstm" in name else nn.GRU)(
                h, h // 2, batch_first=True, bidirectional=True
            )
        if name in ["transformer", "decoder", "hrtr", "mmta"]:
            self.enc = (
                nn.Sequential(Membership(h), Membership(h))
                if name == "mmta"
                else encoder(h)
            )
        if name == "hrtr":
            self.local = nn.Conv1d(h, h, 5, padding=2)
        if name == "ms_tcn":
            self.second = nn.Sequential(
                nn.Linear(5, h), Temporal(h, True), nn.Linear(h, 5)
            )
        if name == "asrf":
            self.edge = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
        if name in ["raw2seq", "seg2seq", "decoder"]:
            self.emb = nn.Embedding(7, h)
            self.dec = (
                nn.TransformerDecoder(
                    nn.TransformerDecoderLayer(h, 4, 2 * h, batch_first=True), 2
                )
                if name == "decoder"
                else nn.GRU(h, h, batch_first=True)
            )
        self.head = nn.Linear(h, 5 if name in SEG else 6 if name == "ctc" else 7)

    def encode(self, x):
        z = self.proj(x)
        if hasattr(self, "conv"):
            z = self.conv(z)
        if hasattr(self, "rnn"):
            z = self.rnn(z)[0]
        if hasattr(self, "local"):
            z = F.gelu(z + self.local(z.transpose(1, 2)).transpose(1, 2))
        if hasattr(self, "enc"):
            z = self.enc(position(z))
        return z

    def decode(self, z, a):
        inp = self.emb(a)
        if self.name == "decoder":
            mask = torch.triu(
                torch.ones(a.size(1), a.size(1), device=z.device, dtype=torch.bool), 1
            )
            q = self.dec(position(inp), z, tgt_mask=mask)
        else:
            q = self.dec(inp, z.mean(1).unsqueeze(0).contiguous())[0]
            q = q + ((q @ z.transpose(1, 2)) / math.sqrt(z.size(-1))).softmax(-1) @ z
        return self.head(q)

    def forward(self, x, a=None):
        z = self.encode(x)
        if a is not None:
            return self.decode(z, a), None
        y = self.head(z)
        if self.name == "ms_tcn":
            return self.second(y.softmax(-1)), y
        return y, self.edge(z).squeeze(-1) if self.name == "asrf" else None


def segment_loss(name, y, aux, t, weight, kind):
    ce = F.cross_entropy(
        y.flatten(0, 1),
        t.flatten(),
        weight=weight if kind != "ce" else None,
        reduction="none",
    )
    if kind == "focal":
        ce = ce * (1 - y.softmax(-1).gather(-1, t[..., None]).flatten()) ** 2
    loss = ce.mean()
    if name == "ms_tcn":
        loss = loss + F.cross_entropy(aux.transpose(1, 2), t)
    if t.size(1) > 1:
        if name == "asrf":
            target = (t[:, 1:] != t[:, :-1]).float()
            loss = loss + 0.2 * F.binary_cross_entropy_with_logits(
                aux[:, 1:], target, pos_weight=torch.tensor(5.0, device=t.device)
            )
        if kind == "smooth" or name == "ms_tcn":
            loss = (
                loss + 0.1 * y.log_softmax(-1).diff(dim=1).square().clamp_max(16).mean()
            )
    return loss
