"""Private trial registry and label-safe conversion for StrokeRehab."""

import os, re, json
from pathlib import Path
from dataclasses import dataclass, replace
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
RAW = Path(os.getenv("STROKE_INPUT", ROOT / "data/raw"))
OUT = Path(os.getenv("STROKE_OUTPUT", ROOT / "output"))
OUT.mkdir(exist_ok=True, parents=True)
LABELS = ["idle", "reach", "reposition", "stabilise", "transport"]
ALIASES = {"rest": "idle", "retract": "reposition", "stabilize": "stabilise"}
REGIONS = [
    "upper_spine",
    "lower_spine",
    "pelvis",
    "left_upperarm",
    "left_forearm",
    "left_hand",
    "right_upperarm",
    "right_forearm",
    "right_hand",
]


def save(name, df):
    df.to_csv(OUT / (name + ".csv"), index=False)
    return df


def spans(y):
    y = np.asarray(y, dtype=int)
    if not len(y):
        return []
    e = np.r_[0, np.flatnonzero(y[1:] != y[:-1]) + 1, len(y)]
    return [(int(i), int(j), int(y[i])) for i, j in zip(e, e[1:])]


def tokens(y):
    return [k for i, j, k in spans(y)]


def clean(s):
    return re.sub("[^a-z0-9]", "", s.lower())


def inspect_source():
    files = sorted((RAW / "trials").rglob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"Place authorised trial CSVs in {RAW}/trials. See README."
        )
    rows = []
    for p in files:
        parts = p.stem.split("_")
        rows.append(
            dict(
                file=p.relative_to(RAW).as_posix(),
                person=parts[0],
                task="_".join(parts[1:-1]),
                trial=p.stem,
                cohort="",
                role="",
                side="",
                fold="",
                fma="",
            )
        )
    a = save("01_manifest_template", pd.DataFrame(rows))
    cols = pd.read_csv(files[0], nrows=0).columns
    rows = []
    for col in cols:
        z = clean(col)
        lab = ALIASES.get(z, z)
        kind = "exclude"
        region = ""
        if lab in LABELS:
            kind = "label"
        elif "acc" in z or "quat" in z:
            kind = "acceleration" if "acc" in z else "quaternion"
            for r in REGIONS:
                if r.replace("_", "") in z:
                    region = r
            for seg in ["upperarm", "forearm", "hand"]:
                if seg in z:
                    for token, side in [
                        ("lt", "left"),
                        ("rt", "right"),
                        ("left", "left"),
                        ("right", "right"),
                    ]:
                        if token in z:
                            region = side + "_" + seg
        rows.append(
            dict(
                column=col,
                kind=kind,
                region=region,
                label=lab if kind == "label" else "",
            )
        )
    return a, save("01_channels_template", pd.DataFrame(rows))


def tables():
    m = pd.read_csv(RAW / "manifest.csv", dtype=str, keep_default_na=False).apply(
        lambda s: s.str.strip()
    )
    c = pd.read_csv(RAW / "channels.csv", dtype=str, keep_default_na=False)
    if (
        m.empty
        or m.file.duplicated().any()
        or m.trial.duplicated().any()
        or (m[["file", "trial", "task", "person"]] == "").any().any()
    ):
        raise ValueError(
            "Require unique files and global trial IDs plus person and task"
        )
    if (
        not m.cohort.isin(["healthy", "stroke", "mild", "moderate", "severe"]).all()
        or not m.role.isin(["dev", "test"]).all()
    ):
        raise ValueError("Check cohort and role in manifest")
    if (
        (m.groupby("person")[["role", "cohort", "side", "fold", "fma"]].nunique() > 1)
        .any()
        .any()
    ):
        raise ValueError("Inconsistent participant metadata or partition leakage")
    if (m.cohort.eq("severe") & m.role.eq("dev")).any():
        raise ValueError("Reserve severe cohort for Test")
    if not m.side.isin(["", "left", "right"]).all():
        raise ValueError("Invalid affected side")
    if (
        c.column.duplicated().any()
        or not c.kind.isin(
            ["acceleration", "quaternion", "angle", "label", "exclude"]
        ).all()
    ):
        raise ValueError("Check channel types or duplicates")
    labs = c[c.kind == "label"]
    if sorted(labs.label) != sorted(LABELS):
        raise ValueError("Require exactly one annotation column for each primitive")
    f = c[~c.kind.isin(["label", "exclude"])].copy()
    if f.empty or any(
        ALIASES.get(clean(k), clean(k))
        in LABELS + ["markers", "markernames", "motionapd", "subject", "time", "frame"]
        for k in f.column
    ):
        raise ValueError("Check predictor allow-list")
    if not f.region.isin(REGIONS + ["derived", ""]).all():
        raise ValueError("Unknown sensor region")
    paths = [(RAW / x).resolve() for x in m.file]
    if len(set(paths)) != len(paths) or not all(
        p.is_relative_to(RAW.resolve()) and p.is_file() for p in paths
    ):
        raise ValueError("Invalid or duplicate trial path")
    return m, f, labs.set_index("label").loc[LABELS].column.tolist()


@dataclass
class Trial:
    person: str
    task: str
    trial: str
    cohort: str
    side: str
    fold: str
    fma: str
    x: np.ndarray
    y: np.ndarray


from functools import lru_cache


def load(role="dev", group="stroke"):
    maps = tuple((RAW / p).stat().st_mtime_ns for p in ["manifest.csv", "channels.csv"])
    return _read_role(role, group, maps)


@lru_cache(maxsize=3)
def _read_role(role, group, maps):
    m, f, l = tables()
    a = m[m.role.eq(role)]
    if group != "all":
        a = a[a.cohort.eq("healthy") if group == "healthy" else ~a.cohort.eq("healthy")]
    out = []
    for r in a.itertuples():
        t = pd.read_csv(RAW / r.file, usecols=list(f.column) + l)
        x = t[f.column].to_numpy("float32")
        y = t[l].to_numpy(float)
        if len(x) < 2 or not np.isfinite(x).all():
            raise ValueError(
                f"{r.trial}: insufficient data or missing signal. Inspect before inclusion."
            )
        if not np.isin(y, [0, 1]).all() or not (y.sum(1) == 1).all():
            raise ValueError(
                f"{r.trial}: ambiguous annotation. Resolve missing or overlapping labels at source."
            )
        out.append(
            Trial(
                r.person,
                r.task,
                r.trial,
                r.cohort,
                r.side,
                r.fold,
                r.fma,
                x,
                y.argmax(1),
            )
        )
    return out


def split(data):
    if not data:
        raise ValueError("No eligible participants")
    if all(t.fold for t in data):
        for key in sorted({t.fold for t in data}):
            yield [t for t in data if t.fold != key], [t for t in data if t.fold == key]
    elif any(t.fold for t in data):
        raise ValueError("Incomplete development folds")
    else:
        p = [t.person for t in data]
        for a, b in GroupKFold(min(4, len(set(p)))).split(p, groups=p):
            yield [data[i] for i in a], [data[i] for i in b]


def roles():
    dev = load()
    if len({t.person for t in dev}) < 3:
        raise ValueError("Use at least three stroke development participants")
    folds = list(split(dev))
    if len(folds) < 2:
        raise ValueError("Require distinct development folds")
    a, b = folds[0]
    if len({t.person for t in a}) < 2:
        raise ValueError("Need two or more training participants for cross-fitting")
    return a, b


def audit(data):
    events = []
    trans = np.zeros((5, 5), int)
    for t in data:
        s = tokens(t.y)
        for u, v in zip(s, s[1:]):
            trans[u, v] += 1
        for i, j, k in spans(t.y):
            events.append(
                dict(
                    person=t.person,
                    task=t.task,
                    trial=t.trial,
                    start=i,
                    stop=j,
                    primitive=LABELS[k],
                    ms=10 * (j - i),
                )
            )
    a = pd.DataFrame(events)
    a["duration"] = pd.cut(a.ms, [0, 100, 250, 500, 1000, np.inf], right=False)
    save("01_events", a)
    save(
        "01_counts",
        a.groupby(["person", "trial", "primitive"])
        .size()
        .unstack(fill_value=0)
        .reset_index(),
    )
    return a, save(
        "01_transitions", pd.DataFrame(trans, columns=LABELS).assign(source=LABELS)
    )


def preview(t, f):
    import matplotlib.pyplot as plt

    col = next((i for i, v in enumerate(f.kind) if v == "acceleration"), 0)
    z = t.x[:, col]
    time = np.arange(len(z)) / 100
    fig, ax = plt.subplots(3, 1, figsize=(11, 6), layout="constrained")
    ax[0].plot(time, z, label=f.column.iloc[col])
    if len(z) > 20:
        ax[0].plot(
            time,
            signal.sosfiltfilt(signal.butter(3, 10, fs=100, output="sos"), z),
            label="10 Hz illustration",
        )
    ax[0].legend()
    ax[0].set_xlabel("Time (s)")
    freq, power = signal.welch(z, fs=100, nperseg=min(256, len(z)))
    ax[1].semilogy(freq, power + 1e-12)
    ax[1].set(xlabel="Frequency (Hz)", ylabel="Power density")
    ax[2].step(time, t.y, where="post")
    ax[2].set(yticks=range(5), yticklabels=LABELS, xlabel="Time (s)")
    fig.savefig(OUT / "01_signal.png")
    return fig
