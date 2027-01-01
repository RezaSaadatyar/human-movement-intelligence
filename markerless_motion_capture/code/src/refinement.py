"""PyTorch residual trajectory refinement. Windows never cross a recording."""

import random, math, time, os
from dataclasses import dataclass, asdict, replace
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from movi_source import OUT
from kinematics import globalscore

MODELS = ("mlp", "cnn", "tcn", "bigru", "transformer")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass(frozen=True)
class Options:
    window: int = 30
    seed: int = 42
    epochs: int = 30
    batch: int = 32
    lr: float = 0.001
    velocity: float = 0.0
    acceleration: float = 0.0
    patience: int = 6
    scheduler: bool = True
    clip: float = 1.0
    amp: bool = True
    resume: bool = False
    width: int = 64


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.path = nn.Sequential(
            nn.Conv1d(h, h, 3, padding=d, dilation=d),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Conv1d(h, h, 3, padding=d, dilation=d),
        )

    def forward(self, x):
        return F.gelu(x + self.path(x))


class Refiner(nn.Module):
    def __init__(self, name, o):
        super().__init__()
        self.name = name
        h = o.width
        self.embedding = nn.Linear(36, h)
        if name == "mlp":
            self.net = nn.Sequential(
                nn.Linear(o.window, h), nn.GELU(), nn.Linear(h, o.window)
            )
        elif name == "cnn":
            self.net = nn.Sequential(
                nn.Conv1d(h, h, 5, padding=2),
                nn.GELU(),
                nn.Conv1d(h, h, 3, padding=1),
                nn.GELU(),
            )
        elif name == "tcn":
            self.net = nn.Sequential(*(Block(d, h) for d in (1, 2, 4)))
        elif name == "bigru":
            self.net = nn.GRU(h, h // 2, batch_first=True, bidirectional=True)
        elif name == "transformer":
            self.position = nn.Parameter(torch.randn(1, o.window, h) * 0.02)
            self.net = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    h, 4, h * 2, batch_first=True, activation="gelu"
                ),
                2,
            )
        else:
            raise ValueError(name)
        self.head = nn.Linear(h, 24)
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, std=0.001)

    def forward(self, x):
        z = self.embedding(x.flatten(2))
        if self.name == "bigru":
            z = self.net(z)[0]
        elif self.name == "transformer":
            z = self.net(z + self.position)
        else:
            z = self.net(z.transpose(1, 2)).transpose(1, 2)
        return x[..., :2] + self.head(z).view(*x.shape[:3], 2)


def encode(x, r):
    z = x.copy()
    z[..., :2] /= np.array([r.w, r.h])
    z[..., 2] = z[..., 2].clip(0, 1)
    z[~np.isfinite(z).all(-1)] = [-1.0, -1.0, 0.0]
    return z.astype("float32")


def starts(n, w):
    return sorted(set(range(0, max(1, n - w + 1), max(1, w // 2))) | {max(0, n - w)})


class Windows(Dataset):
    def __init__(self, train, w):
        self.rows = []
        for r, x, y in train:
            if r.role != "Train":
                raise ValueError("Only Train actors can supply gradients")
            for i in starts(len(x), w):
                z = encode(x[i : i + w], r)
                a = y[i : i + w] / np.array([r.w, r.h], np.float32)
                valid = np.isfinite(a).all(-1) & np.isfinite(x[i : i + w, :, :2]).all(
                    -1
                )
                if valid.any():
                    pad = w - len(z)
                    if pad:
                        z = np.pad(z, ((0, pad), (0, 0), (0, 0)), mode="edge")
                        a = np.pad(a, ((0, pad), (0, 0), (0, 0)))
                        valid = np.pad(valid, ((0, pad), (0, 0)), constant_values=False)
                    self.rows.append((z, np.nan_to_num(a), valid))
        if not self.rows:
            raise ValueError(
                "No valid training window. Inspect detection and trial lengths."
            )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def objective(p, y, mask, o):
    loss = p.new_zeros(())
    for weight in (1.0, o.velocity, o.acceleration):
        if weight and mask.any():
            loss = loss + weight * F.smooth_l1_loss(p[mask], y[mask], beta=0.01)
        p, y = p.diff(dim=1), y.diff(dim=1)
        mask = mask[:, 1:] & mask[:, :-1]
    return loss


@torch.inference_mode()
def infer(net, r, x, o):
    net.eval()
    z = encode(x, r)
    w = o.window
    idx = starts(len(z), w)
    padded = np.pad(z, ((0, max(w - len(z), 0)), (0, 0), (0, 0)), mode="edge")
    sums = np.zeros_like(padded[..., :2])
    den = np.zeros(len(padded))
    for i in range(0, len(idx), o.batch):
        ids = idx[i : i + o.batch]
        b = np.stack([padded[k : k + w] for k in ids])
        pred = net(torch.from_numpy(b).to(DEVICE)).cpu().numpy()
        if not np.isfinite(pred).all():
            raise FloatingPointError("Nonfinite network output")
        for k, p in zip(ids, pred, strict=True):
            sums[k : k + w] += p
            den[k : k + w] += 1
    out = (sums / den[:, None, None])[: len(x)] * [r.w, r.h]
    out[~np.isfinite(x[:, :, :2]).all(-1)] = np.nan
    return out.astype("float32")


def run_id(engine, name, o):
    return f"{engine}_{name}_w{o.window}_s{o.seed}_v{o.velocity:g}_a{o.acceleration:g}"


def save_atomic(payload, path):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def restore(folder):
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    o = Options(**state["options"])
    net = Refiner(state["model"], o).to(DEVICE)
    net.load_state_dict(state["weights"])
    return net, o


def train(data, engine, name, o):
    trainset = [t for t in data if t[0].role == "Train"]
    val = [t for t in data if t[0].role == "Validation"]
    if (
        not val
        or len(trainset) + len(val) != len(data)
        or {x.actor for x, _, _ in trainset} & {x.actor for x, _, _ in val}
    ):
        raise ValueError("Disjoint Train and Validation required")
    random.seed(o.seed)
    np.random.seed(o.seed)
    torch.manual_seed(o.seed)
    folder = OUT / "04_runs" / run_id(engine, name, o)
    folder.mkdir(parents=True, exist_ok=True)
    net = Refiner(name, o).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=o.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=2, factor=0.5)
    scaler = torch.amp.GradScaler("cuda", enabled=o.amp and DEVICE == "cuda")
    ds = Windows(trainset, o.window)
    log = []
    best = math.inf
    miss = 0
    last = folder / "resume.pt"
    roles = [(r.key, r.role, r.start, r.stop) for r, _, _ in data]
    if o.resume and last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if (
            state["roles"] != roles
            or state["recipe"] != asdict(replace(o, epochs=0, resume=False))
            or not (folder / "best.pt").exists()
        ):
            raise ValueError("Resume configuration or split changed")
        for obj, key in [
            (net, "model"),
            (opt, "opt"),
            (sched, "sched"),
            (scaler, "amp"),
        ]:
            obj.load_state_dict(state[key])
        log, best, miss = state["log"], state["best"], state["miss"]
    for epoch in range(len(log) + 1, o.epochs + 1):
        if o.patience and miss >= o.patience:
            break
        torch.manual_seed(o.seed + epoch)
        net.train()
        total = 0
        for x, y, valid in DataLoader(ds, batch_size=o.batch, shuffle=True):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE, enabled=scaler.is_enabled()):
                pred = net(x.to(DEVICE))
            loss = objective(pred.float(), y.to(DEVICE), valid.to(DEVICE), o)
            if not torch.isfinite(loss):
                raise FloatingPointError("Training loss diverged")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            if o.clip:
                nn.utils.clip_grad_norm_(net.parameters(), o.clip)
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(x)
        score = (
            pd.DataFrame([globalscore(r, infer(net, r, x, o), y) for r, x, y in val])
            .groupby("actor")
            .median_px.mean()
        )
        if score.isna().any():
            raise ValueError("A Validation actor has no matched points")
        value = float(score.mean())
        log.append(
            dict(
                epoch=epoch,
                train_loss=total / len(ds),
                val_median_px=value,
                lr=opt.param_groups[0]["lr"],
            )
        )
        if o.scheduler:
            sched.step(value)
        miss += 1
        if value < best:
            best = value
            miss = 0
            save_atomic(
                dict(
                    weights=net.state_dict(),
                    model=name,
                    options=asdict(o),
                    epoch=epoch,
                    roles=roles,
                ),
                folder / "best.pt",
            )
        pd.DataFrame(log).to_csv(folder / "history.csv", index=False)
        save_atomic(
            dict(
                model=net.state_dict(),
                opt=opt.state_dict(),
                amp=scaler.state_dict(),
                sched=sched.state_dict(),
                log=log,
                best=best,
                miss=miss,
                roles=roles,
                recipe=asdict(replace(o, epochs=0, resume=False)),
            ),
            last,
        )
        print(folder.name, epoch, round(value, 3), "validation px")
    if not log:
        raise ValueError("No completed epoch")
    net, recipe = restore(folder)
    rows = []
    for r, x, y in val:
        tic = time.perf_counter()
        p = infer(net, r, x, recipe)
        rows.append(
            dict(
                **globalscore(r, p, y),
                engine=engine,
                method=name,
                run=folder.name,
                params=sum(p.numel() for p in net.parameters()),
                ms_frame=(time.perf_counter() - tic) * 1000 / len(x),
            )
        )
        np.save(folder / (r.key + ".npy"), p)
    df = pd.DataFrame(rows)
    df.to_csv(folder / "validation.csv", index=False)
    return df
