"""Grouped training, checkpointing and trial inference."""

import time, random, shutil, itertools
import torch, joblib
from torch.nn import functional as F
from stroke_data import *
from stroke_models import SEG, SEQ, Network, BOS, EOS, segment_loss
from stroke_classic import CLASSIC, fit_classic, classic_predict, transitions
from stroke_metrics import score, macro

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def options(**overrides):
    o = dict(
        window=200,
        width=64,
        epochs=25,
        batch=32,
        seed=42,
        lr=0.001,
        patience=5,
        resume=True,
        loss="auto",
        post="raw",
        teacher=1.0,
        beam=1,
        transition=0.0,
        svm_limit=10000,
        centres=60000,
        stride=100,
    )
    if overrides.keys() - o.keys():
        raise ValueError("Unknown setting")
    return dict(o, **overrides)


def ranges(n, w, step):
    last = max(0, n - w)
    return sorted(set(range(0, last + 1, min(step, w))) | {last})


def chunks(n, w):
    return [(i, min(n, i + w)) for i in range(0, n, w)]


def standard(b, t):
    return ((t.x - b["mu"]) / b["sd"]).astype("float32")


def tensor(x):
    return torch.as_tensor(x, device=DEVICE)


def autoreg(net, x, o, tr):
    z = net.encode(x)
    beams = [([BOS], 0.0)]
    for _ in range(x.size(1) + 1):
        choices = []
        for path, s in beams:
            if path[-1] == EOS:
                choices.append((path, s))
                continue
            y = net.decode(z, tensor([path]))[0, -1].float()
            y[BOS] = -torch.inf
            if len(path) > 1:
                y[path[-1]] = -torch.inf
                if o["transition"]:
                    y[:5] += tensor(tr[path[-1]]).float() * o["transition"]
            if len(path) > x.size(1):
                y[:5] = -torch.inf
            lp = y.log_softmax(0)
            for k in lp.topk(min(5, o["beam"])).indices.tolist():
                if torch.isfinite(lp[k]):
                    choices.append((path + [k], s + lp[k].item()))
        beams = sorted(choices, key=lambda x: x[1], reverse=True)[: o["beam"]]
        if all(p[-1] == EOS for p, s in beams):
            break
    return [k for k in beams[0][0] if k < 5]


@torch.no_grad()
def predict(b, t):
    name = b["name"]
    if name in CLASSIC:
        return classic_predict(b, t)
    if name == "seg2seq":
        t = replace(t, x=predict(b["upstream"], t)[2])
    net = b["net"].to(DEVICE).eval()
    o = b["opt"]
    w = o["window"]
    x = standard(b, t)
    n = len(x)
    if name in SEG:
        starts = ranges(n, w, o["stride"])
        p = np.zeros((n, 5))
        cnt = np.zeros(n)
        edge = np.zeros(n)
        for i in range(0, len(starts), o["batch"]):
            ii = starts[i : i + o["batch"]]
            y, a = net(tensor(np.stack([x[j : j + w] for j in ii])))
            for k, v in enumerate(y.softmax(-1).cpu().numpy()):
                j = ii[k]
                p[j : j + w] += v
                cnt[j : j + w] += 1
                if name == "asrf":
                    edge[j : j + w] += a[k].sigmoid().cpu().numpy()
        p /= cnt[:, None]
        if name == "asrf":
            from scipy.signal import find_peaks

            boundaries = [0, *find_peaks(edge / cnt, height=0.5, distance=3)[0], n]
            for i, j in zip(boundaries, boundaries[1:]):
                p[i:j] = p[i:j].mean(0)
        y = p.argmax(1)
        return tokens(y), y, p.astype("float32")
    seq = []
    for i, j in chunks(n, w):
        q = tensor(x[None, i:j])
        if name == "ctc":
            s = [k for k in tokens(net(q)[0][0].argmax(-1).cpu().numpy()) if k != 5]
        else:
            s = autoreg(net, q, o, b["trans"][0])
        if s and seq and s[0] == seq[-1]:
            s = s[1:]
        seq.extend(s)
    return seq, None, None


def assess(b, data, full=True):
    rows = []
    for t in data:
        now = time.perf_counter()
        s, y, _ = predict(b, t)
        elapsed = (time.perf_counter() - now) * 1000
        r = score(t, s, y, full)
        r.update(model=b["name"], ms=elapsed, ms_per_frame=elapsed / len(t.y))
        rows.append(r)
    return pd.DataFrame(rows)


def batch_loss(b, x, y):
    net = b["net"]
    o = b["opt"]
    name = b["name"]
    if name in SEG:
        logits, aux = net(x)
        kind = o["loss"]
        if kind == "auto":
            kind = "focal" if name == "hrtr" else "weighted"
        return segment_loss(name, logits, aux, y, tensor(b["weights"]), kind)
    seq = [tokens(row) for row in y.cpu().numpy()]
    lengths = [len(s) for s in seq]
    if name == "ctc":
        lp = net(x)[0].float().log_softmax(-1).transpose(0, 1)
        return F.ctc_loss(
            lp, tensor(sum(seq, [])), [x.size(1)] * len(seq), lengths, blank=5
        )
    a = np.full((len(seq), max(lengths) + 2), -100, dtype=int)
    for i, s in enumerate(seq):
        a[i, : len(s) + 2] = [BOS, *s, EOS]
    src = tensor(a[:, :-1].copy()).clamp_min(0)
    if o["teacher"] < 1:
        with torch.no_grad():
            pred = net(x, src)[0][:, :-1].argmax(-1)
        src[:, 1:] = torch.where(
            torch.rand_like(pred.float()) > o["teacher"], pred, src[:, 1:]
        )
    return F.cross_entropy(net(x, src)[0].transpose(1, 2), tensor(a[:, 1:]))


def atom(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def fit(name, train, val, o, tag, upstream=None, initial=None):
    if {t.person for t in train} & {t.person for t in val}:
        raise ValueError("Person leakage")
    path = OUT / "runs" / tag
    path.mkdir(exist_ok=True, parents=True)
    if name in CLASSIC:
        b = fit_classic(name, train, o)
        joblib.dump(b, path / "model.joblib")
        return b
    seed = o["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    for trial in train:
        scaler.partial_fit(trial.x)
    d = train[0].x.shape[1]
    counts = np.bincount(np.concatenate([t.y for t in train]), minlength=5)
    weights = 1 / np.sqrt(counts.clip(1))
    weights = (weights / weights.mean()).astype("float32")
    net = Network(name, d, o["width"]).to(DEVICE)
    if initial is not None:
        net.load_state_dict(initial["net"].state_dict())
    b = dict(
        name=name,
        mu=scaler.mean_.astype("float32"),
        sd=scaler.scale_.astype("float32").clip(1e-5),
        weights=weights,
        trans=transitions(train),
        net=net,
        opt=o,
        upstream=upstream,
    )
    if initial is not None:
        b.update(mu=initial["mu"], sd=initial["sd"])
    opt = torch.optim.AdamW(net.parameters(), lr=o["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=2, factor=0.5)
    state = path / "resume.pt"
    history = []
    wait = 0
    best = np.inf
    bestf = -1
    recipe = (
        name,
        d,
        {k: v for k, v in o.items() if k not in ["epochs", "resume"]},
        [[t.trial for t in data] for data in [train, val]],
    )
    if state.exists() and o["resume"]:
        z = torch.load(state, map_location="cpu", weights_only=False)
        if recipe != z["recipe"]:
            raise ValueError(
                "Run configuration changed. Start fresh or use a distinct tag."
            )
        net.load_state_dict(z["net"])
        opt.load_state_dict(z["opt"])
        sched.load_state_dict(z["sched"])
        history, best, bestf, wait = z["progress"]
    windows = {}
    for t in train:
        w = o["window"]
        for i in ranges(len(t.y), w, o["stride"]):
            windows.setdefault(len(t.y[i : i + w]), []).append((t, i))
    for epoch in range(len(history), o["epochs"]):
        if wait >= o["patience"]:
            break
        rng = random.Random(seed + epoch)
        torch.manual_seed(seed + epoch)
        batches = []
        for group in windows.values():
            g = group.copy()
            rng.shuffle(g)
            batches.extend(
                [g[j : j + o["batch"]] for j in range(0, len(g), o["batch"])]
            )
        rng.shuffle(batches)
        net.train()
        total = 0
        num = 0
        for group in batches:
            x = tensor(
                (np.stack([t.x[i : i + w] for t, i in group]) - b["mu"]) / b["sd"]
            )
            y = tensor(np.stack([t.y[i : i + w] for t, i in group]))
            opt.zero_grad(set_to_none=True)
            loss = batch_loss(b, x, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(group)
            num += len(group)
        v = macro(assess(b, val))
        a = v["aer"]
        f = v.get("macro_f1", -1)
        sched.step(a)
        history.append(
            dict(
                epoch=epoch + 1,
                loss=total / num,
                aer=a,
                macro_f1=f if f >= 0 else None,
                lr=opt.param_groups[0]["lr"],
            )
        )
        if a < best:
            best = a
            wait = 0
            atom(net.state_dict(), path / "best.pt")
        else:
            wait += 1
        if f > bestf:
            bestf = f
            atom(net.state_dict(), path / "f1.pt")
        pd.DataFrame(history).to_csv(path / "history.csv", index=False)
        atom(
            dict(
                recipe=recipe,
                progress=(history, best, bestf, wait),
                net=net.state_dict(),
                opt=opt.state_dict(),
                sched=sched.state_dict(),
            ),
            state,
        )
        print(tag, epoch + 1, round(total / num, 4), round(a, 4), flush=True)
    net.load_state_dict(
        torch.load(path / "best.pt", map_location=DEVICE, weights_only=True)
    )
    atom(dict(b, net=net.cpu()), path / "model.pt")
    return b


def read_model(tag, frozen=False):
    p = OUT / ("05_frozen" if frozen else "runs") / tag
    if (p / "model.joblib").exists():
        return joblib.load(p / "model.joblib")
    return torch.load(p / "model.pt", map_location="cpu", weights_only=False)


def crossfit(train, val, o):
    # The held-out training fold supplies neither gradients nor stopping decisions.
    parts = []
    for k, (a, b) in enumerate(split(train)):
        if len({t.person for t in a}) < 2:
            raise ValueError("Use at least three inner train people for Seg2Seq")
        subtrain, monitor = next(split(a))
        model = fit("tcn", subtrain, monitor, o, "04_inner_" + str(k))
        parts.extend(replace(t, x=predict(model, t)[2]) for t in b)
    if sorted(t.trial for t in parts) != sorted(t.trial for t in train):
        raise ValueError("Missing OOF rows")
    return parts


def run_group(prefix, names, o):
    a, v = roles()
    rows = []
    summary = []
    for name in names:
        start = time.perf_counter()
        tag = prefix + "_" + name
        if name == "seg2seq":
            up = read_model("03_tcn")
            b = fit(name, crossfit(a, v, o), v, o, tag, upstream=up)
        else:
            b = fit(name, a, v, o, tag)
        secs = time.perf_counter() - start
        g = assess(b, v)
        rows.append(g)
        n = sum(p.numel() for p in b["net"].parameters()) if "net" in b else np.nan
        if name == "seg2seq":
            n += sum(p.numel() for p in up["net"].parameters())
        summary.append(
            dict(
                model=name,
                tag=tag,
                params=n,
                fit_seconds=secs,
                bytes=next((OUT / "runs" / tag).glob("model.*")).stat().st_size,
                **macro(g)
            )
        )
        base = OUT / "runs" / tag
        g.to_csv(base / "validation.csv", index=False)
        pd.DataFrame([summary[-1]]).to_csv(base / "ranking.csv", index=False)
        (base / "config.json").write_text(json.dumps(o))
        collect(prefix)
    return pd.DataFrame(summary).sort_values("aer")


def collect(prefix):
    names = {"02": CLASSIC, "03": SEG, "04": SEQ}[prefix]
    dirs = [OUT / "runs" / (prefix + "_" + n) for n in names]
    dirs = [d for d in dirs if (d / "ranking.csv").is_file()]
    if not dirs:
        raise ValueError("Train at least one model before collecting")
    for key in ["validation", "ranking"]:
        df = save(
            prefix + "_" + key,
            pd.concat(
                [
                    pd.read_csv(d / (key + ".csv"), dtype={"trial": str, "person": str})
                    for d in dirs
                ]
            ),
        )
    return df.sort_values("aer")
