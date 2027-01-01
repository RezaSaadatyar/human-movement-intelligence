"""Trial, event and participant summaries."""

from stroke_data import LABELS, save, OUT, spans, tokens
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    matthews_corrcoef,
)


def edits(a, b):
    d = np.zeros((len(a) + 1, len(b) + 1), int)
    d[:, 0] = np.arange(len(a) + 1)
    d[0] = np.arange(len(b) + 1)
    for i, u in enumerate(a, 1):
        for j, v in enumerate(b, 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (u != v))
    i, j = len(a), len(b)
    op = []
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            i -= 1
            j -= 1
            op.append(("equal" if a[i] == b[j] else "sub", a[i], b[j]))
        elif i and d[i, j] == 1 + d[i - 1, j]:
            i -= 1
            op.append(("del", a[i], None))
        else:
            j -= 1
            op.append(("ins", None, b[j]))
    return op[::-1]


def match(a, b, threshold):
    hits = []
    taken = set()
    for l, r, k in b:
        score, j = max(
            [
                ((min(r, v) - max(l, u)) / (max(r, v) - min(l, u)), i)
                for i, (u, v, c) in enumerate(a)
                if i not in taken and k == c
            ]
            + [(0, -1)]
        )
        if score >= threshold:
            taken.add(j)
            hits.append((abs(a[j][0] - l) * 10, abs(a[j][1] - r) * 10))
    return 2 * len(hits) / (len(a) + len(b)), hits


def edge_f(a, b, tol):
    a = [s[0] for s in a[1:]]
    b = [s[0] for s in b[1:]]
    i = j = h = 0
    while i < len(a) and j < len(b):
        if abs(a[i] - b[j]) <= tol:
            h += 1
            i += 1
            j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return 2 * h / (len(a) + len(b)) if a or b else np.nan


def score(t, b, frame=None, full=True):
    a = tokens(t.y)
    b = list(map(int, b))
    ops = edits(a, b)
    e = {k: sum(q[0] == k for q in ops) for k in ["sub", "del", "ins"]}
    dist = sum(e.values())
    o = dict(
        person=t.person,
        task=t.task,
        trial=t.trial,
        cohort=t.cohort,
        fma=t.fma,
        reference=" ".join(map(str, a)),
        prediction=" ".join(map(str, b)),
        n=len(a),
        estimated=len(b),
        aer=dist / len(a),
        edit=100 * (1 - dist / max(len(a), len(b))),
        bias=len(b) - len(a),
        mae=abs(len(b) - len(a)),
        square=(len(b) - len(a)) ** 2,
        active_mae=abs(sum(k != 0 for k in a) - sum(k != 0 for k in b)),
        **e,
    )
    for k, l in enumerate(LABELS):
        o[l + "_bias"] = b.count(k) - a.count(k)
    if frame is not None and full:
        y = t.y
        p = np.asarray(frame)
        pr, rc, f, _ = precision_recall_fscore_support(
            y, p, labels=range(5), average="macro", zero_division=0
        )
        o.update(
            accuracy=accuracy_score(y, p),
            balanced=balanced_accuracy_score(y, p),
            precision=pr,
            recall=rc,
            macro_f1=f,
            mcc=matthews_corrcoef(y, p),
        )
        u, v = spans(y), spans(p)
        for q in [10, 25, 50]:
            o["f1_" + str(q)], hits = match(u, v, q / 100)
        o["onset_ms"], o["offset_ms"] = np.mean(hits, 0) if hits else [np.nan, np.nan]
        for tol in [2, 5, 10]:
            o[f"boundary_{10*tol}ms"] = edge_f(u, v, tol)
    return o


def people(df):
    a = df.groupby("person").mean(numeric_only=True)
    a["rmse"] = np.sqrt(a.square)
    return a


def macro(df):
    return people(df).mean().to_dict()


def final_report(df):
    rows = []
    people_rows = []
    for name, g in df.groupby("model"):
        p = people(g)
        p["model"] = name
        p["cohort"] = g.groupby("person").cohort.first()
        people_rows.append(p.reset_index())
        for cohort, b in [("all", p), *p.groupby("cohort")]:
            rng = np.random.default_rng(42)
            for k in [
                "aer",
                "mae",
                "active_mae",
                "bias",
                "edit",
                "rmse",
                "macro_f1",
                "f1_50",
                "boundary_50ms",
            ]:
                if k not in b:
                    continue
                v = b[k].dropna().values
                if not len(v):
                    continue
                low, high = (
                    np.percentile(rng.choice(v, (2000, len(v))).mean(1), [2.5, 97.5])
                    if len(v) > 1
                    else [np.nan] * 2
                )
                rows.append(
                    dict(
                        model=name,
                        group=cohort,
                        metric=k,
                        participants=len(v),
                        mean=v.mean(),
                        low=low,
                        high=high,
                    )
                )
    save("06_people", pd.concat(people_rows))
    return save("06_intervals", pd.DataFrame(rows))


def duration(t, b):
    refs = iter(spans(t.y))
    rows = []
    for typ, u, v in edits(tokens(t.y), b):
        if u is None:
            continue
        i, j, k = next(refs)
        rows.append(
            dict(
                person=t.person,
                trial=t.trial,
                primitive=LABELS[k],
                ms=10 * (j - i),
                correct=int(typ == "equal"),
                deleted=int(typ == "del"),
            )
        )
    return rows
