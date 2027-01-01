"""Validation-only candidate selection, frozen comparisons and paired inference."""

from pathlib import Path
import json, time, shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from movi_source import OUT, registry, NAMES
from pose import inputs, extract
from kinematics import filtered, FILTERS, globalscore, details
from refinement import MODELS, train, restore, infer, Options, replace, DEVICE


def predictions(data, entry, stage):
    e, m = entry["engine"], entry["method"]
    if m in MODELS:
        folder = OUT / ("05_frozen" if stage == "06" else "04_runs") / entry["run"]
        net, o = restore(folder)
    for r, x, y in data:
        tic = time.perf_counter()
        p = infer(net, r, x, o) if m in MODELS else filtered(x, m, r.fps)
        yield r, x, y, p, 1000 * (time.perf_counter() - tic) / len(p)


def summarise(rows):
    return (
        rows.groupby(["engine", "method", "actor"], as_index=False)
        .mean(numeric_only=True)
        .groupby(["engine", "method"], as_index=False)
        .mean(numeric_only=True)
        .sort_values("median_px")
    )


def candidates():
    t = registry()
    val = t[t.role == "Validation"]
    rows = pd.concat(
        [
            pd.read_csv(OUT / f)
            for f in ["02_metrics.csv", "03_metrics.csv", "04_metrics.csv"]
        ],
        ignore_index=True,
    )
    rows = rows[rows.role == "Validation"].copy()
    if rows.duplicated(["engine", "method", "key"]).any():
        raise ValueError("Duplicate validation rows")
    engines = sorted(rows.engine.unique())
    common = {}
    for engine in engines:
        data = inputs(val, engine)
        for r, x, y in data:
            current = np.isfinite(x).all(-1) & np.isfinite(y).all(-1)
            common[r.key] = common.get(r.key, True) & current
    for key, mask in common.items():
        if not mask.any():
            raise ValueError(
                f"{key}: no common points. Review coverage before ranking."
            )
    results = []
    for engine in engines:
        data = inputs(val, engine)
        sub = rows[rows.engine == engine]
        if set(sub.method) != set(FILTERS + MODELS):
            raise ValueError("Incomplete candidate set")
        for m, g in sub.groupby("method"):
            if set(g.key) != set(val.key):
                raise ValueError("Validation keys differ")
            entry = g.iloc[0]
            for r, x, y, p, _ in predictions(data, entry, "05"):
                err = np.linalg.norm(p - y, axis=-1)[common[r.key]]
                if not np.isfinite(err).all():
                    raise ValueError("Nonfinite paired predictions")
                results.append(
                    dict(
                        engine=engine,
                        method=m,
                        actor=r.actor,
                        key=r.key,
                        common_px=np.median(err),
                        common_pct_diagonal=100 * np.median(err) / np.hypot(r.w, r.h),
                        common_points=len(err),
                    )
                )
    matched = pd.DataFrame(results)
    matched.to_csv(OUT / "05_matched_validation.csv", index=False)
    ranking = summarise(rows).merge(
        matched.groupby(["engine", "method", "actor"])
        [["common_px", "common_pct_diagonal"]].mean()
        .groupby(level=[0, 1])
        .mean()
        .reset_index()
    )
    ranking["family"] = ranking.method.map(
        lambda m: "raw" if m == "raw" else "neural" if m in MODELS else "classical"
    )
    ranking = ranking.sort_values(
        ["common_px", "coverage", "engine", "method"],
        ascending=[True, False, True, True],
    )
    ranking.to_csv(OUT / "05_ranking.csv", index=False)
    return ranking, rows


def ablations(rank, base):
    win = rank[rank.family == "neural"].iloc[0]
    data = inputs(registry(), win.engine)
    tests = (
        [replace(base, seed=s) for s in [43, 44] if s != base.seed]
        + [replace(base, window=w) for w in [15, 45] if w != base.window]
        + [replace(base, velocity=0.25), replace(base, velocity=0.25, acceleration=0.1)]
    )
    result = pd.concat([train(data, win.engine, win.method, o) for o in tests])
    result.to_csv(OUT / "05_ablations.csv", index=False)
    return result.groupby(["run", "actor"]).median_px.mean().groupby("run").mean()


def freeze(rank, rows):
    t = registry()
    val = t[t.role == "Validation"]
    chosen = rank.drop_duplicates("family")
    items = []
    for c in chosen.itertuples():
        d = dict(engine=c.engine, method=c.method, family=c.family)
        if c.family == "neural":
            d["run"] = rows.loc[
                (rows.engine == c.engine) & (rows.method == c.method), "run"
            ].iloc[0]
            target = OUT / "05_frozen" / d["run"]
            target.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(OUT / "04_runs" / d["run"] / "best.pt", target / "best.pt")
        items.append(d)
    # Retain the selected detector without refinement as a within-engine control.
    for e in sorted(set(i["engine"] for i in items)):
        if not any(i["engine"] == e and i["method"] == "raw" for i in items):
            items.append(dict(engine=e, method="raw", family="control"))
    plan = dict(
        primary=items[0],
        models=items,
        development=t[["actor", "key", "role", "start", "stop"]].to_dict("records"),
        criterion="Mean actor mean of matched trial median distance in pixels",
    )
    (OUT / "05_selection.json").write_text(json.dumps(plan, indent=2))
    return plan


def read_plan():
    plan = json.loads((OUT / "05_selection.json").read_text())
    if plan["development"] != registry()[
        ["actor", "key", "role", "start", "stop"]
    ].to_dict("records"):
        raise ValueError("Development changed. Repeat selection.")
    return plan


def evaluate(table, items, stage):
    is_test = stage == "06"
    if not (table.role == ("Test" if is_test else "Validation")).all():
        raise ValueError("Wrong evaluation role")
    datasets = {
        e: inputs(table, e, is_test) for e in sorted(set(d["engine"] for d in items))
    }
    common = {}
    for data in datasets.values():
        for r, x, y in data:
            common[r.key] = (
                common.get(r.key, True)
                & np.isfinite(x).all(-1)
                & np.isfinite(y).all(-1)
            )
    scores = []
    joints = []
    curves = []
    angles = []
    agreement = []
    for item in items:
        e, m = item["engine"], item["method"]
        label = e + "_" + m
        folder = OUT / (stage + "_predictions") / label
        folder.mkdir(exist_ok=True, parents=True)
        for r, x, y, p, ms in predictions(datasets[e], item, stage):
            stats = globalscore(r, p, y)
            mask = common[r.key]
            j, a = details(r, x, p, y)
            meta = dict(model=label, actor=r.actor, task=r.task, view=r.view, key=r.key)
            err = np.linalg.norm(p - y, axis=-1)
            stats.update(
                model=label,
                engine=e,
                method=m,
                refine_ms=ms,
                common_points=int(mask.sum()),
                common_px=np.median(err[mask]) if mask.any() else np.nan,
                common_pct_diagonal=100 * np.median(err[mask]) / np.hypot(r.w, r.h) if mask.any() else np.nan,
            )
            scores.append(stats)
            j.to_parquet(folder / (r.key + ".parquet"), index=False)
            a.to_parquet(folder / (r.key + "_angles.parquet"), index=False)
            j["eligible"] = j.u_ref.notna()
            g = (
                j.groupby("joint")
                .agg(
                    error=("error_px", "median"),
                    n=("error_px", "count"),
                    eligible=("eligible", "sum"),
                )
                .reset_index()
            )
            g["coverage"] = g.n / g.eligible.replace(0, np.nan)
            joints.append(g.assign(**meta))
            a["delta"] = a.estimate - a.reference
            angles.append(
                a.groupby("angle")
                .agg(
                    bias=("delta", "mean"),
                    mae=("delta", lambda x: x.abs().mean()),
                    n=("delta", "count"),
                )
                .reset_index()
                .assign(**meta)
            )
            knee = a[a.angle == "left_knee"].dropna()
            if len(knee):
                agreement.append(
                    dict(
                        **meta,
                        difference=knee.delta.mean(),
                        average=(knee.estimate.mean() + knee.reference.mean()) / 2,
                    )
                )
            for q in [0, 0.25, 0.5, 0.75, 0.9]:
                ok = np.isfinite(err) & (x[..., 2] >= q)
                curves.append(
                    dict(
                        **meta,
                        threshold=q,
                        coverage=(
                            ok.sum() / stats["n_ref"] if stats["n_ref"] else np.nan
                        ),
                        median_px=np.median(err[ok]) if ok.any() else np.nan,
                    )
                )
    df = pd.DataFrame(scores)
    for key, obj in [
        ("trial_metrics", df),
        ("joints", pd.concat(joints)),
        ("angles", pd.concat(angles)),
        ("confidence", pd.DataFrame(curves)),
        (
            "agreement",
            pd.DataFrame(
                agreement,
                columns=[
                    "model",
                    "actor",
                    "task",
                    "view",
                    "key",
                    "difference",
                    "average",
                ],
            ),
        ),
    ]:
        obj.to_csv(OUT / f"{stage}_{key}.csv", index=False)
    people = df.groupby(["model", "actor"], as_index=False).mean(numeric_only=True)
    people.to_csv(OUT / f"{stage}_participants.csv", index=False)
    df.groupby(["model", "task", "view", "actor"]).mean(numeric_only=True).groupby(
        level=[0, 1, 2]
    ).mean().to_csv(OUT / f"{stage}_task_view.csv")
    return df, people


def paired(people, primary, draws=2000, seed=42):
    wide = people.pivot(index="actor", columns="model", values="common_px")
    rng = np.random.default_rng(seed)
    res = []
    for other in wide:
        if other == primary:
            continue
        d = (wide[primary] - wide[other]).dropna().values
        lo, hi = (
            np.percentile(rng.choice(d, (draws, len(d))).mean(1), [2.5, 97.5])
            if len(d) > 1
            else [np.nan] * 2
        )
        res.append(
            dict(
                primary=primary,
                comparator=other,
                n=len(d),
                delta_px=d.mean() if len(d) else np.nan,
                lo=lo,
                hi=hi,
            )
        )
    result = pd.DataFrame(res)
    result.to_csv(OUT / "06_paired.csv", index=False)
    return result


def panels(stage):
    fig, axs = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
    joint = pd.read_csv(OUT / f"{stage}_joints.csv")
    mat = (
        joint.groupby(["model", "actor", "joint"])
        .error.mean()
        .groupby(level=[0, 2])
        .mean()
        .unstack()
    )
    im = axs[0, 0].imshow(mat, aspect="auto", cmap="viridis")
    fig.colorbar(im, ax=axs[0, 0], label="Error (px)")
    axs[0, 0].set_xticks(range(len(mat.columns)), mat.columns, rotation=65, ha="right")
    axs[0, 0].set_yticks(range(len(mat)), mat.index)
    curves = pd.read_csv(OUT / f"{stage}_confidence.csv")
    for label, g in curves.groupby("model"):
        avg = (
            g.groupby(["threshold", "actor"])[["coverage", "median_px"]]
            .mean()
            .groupby(level=0)
            .mean()
        )
        axs[0, 1].plot(avg.coverage, avg.median_px, "o-", label=label)
    axs[0, 1].set(xlabel="Mean coverage", ylabel="Mean trial median error (px)")
    axs[0, 1].legend(fontsize=8)
    agree = pd.read_csv(OUT / f"{stage}_agreement.csv")
    rows = []
    for label, g in agree.groupby("model"):
        t = g.groupby("actor")[["average", "difference"]].mean()
        bias = t.difference.mean()
        span = 1.96 * t.difference.std()
        ax = axs[1, 0]
        dots = ax.scatter(t.average, t.difference, label=label)
        for line in (bias, bias - span, bias + span):
            if np.isfinite(line):
                ax.axhline(
                    line,
                    ls="--" if line != bias else "-",
                    color=dots.get_facecolor()[0],
                    alpha=0.5,
                )
        rows.append([label, len(t), bias, bias - span, bias + span])
    pd.DataFrame(
        rows, columns=["model", "actors", "bias_deg", "lower_deg", "upper_deg"]
    ).to_csv(OUT / f"{stage}_limits.csv", index=False)
    axs[1, 0].set(
        title="Left knee · actor means",
        xlabel="Pair mean (degrees)",
        ylabel="Estimate − reference (degrees)",
    )
    subjects = pd.read_csv(OUT / f"{stage}_participants.csv")
    for label, g in subjects.groupby("model"):
        axs[1, 1].scatter(g.actor, g.common_px, label=label)
    axs[1, 1].set(ylabel="Matched median error (px)", xlabel="Participant")
    axs[1, 1].tick_params(axis="x", rotation=60)
    fig.savefig(OUT / f"{stage}_validity.png", dpi=160)
    plt.show()
    plt.close(fig)


def trace_plot(data, p, key):
    r, x, y = data
    fig, axs = plt.subplots(2, 1, figsize=(10, 5), layout="constrained")
    for a, j in enumerate([8, 9]):
        for label, z in [("Reference", y), ("Raw", x), ("Estimate", p)]:
            axs[a].plot(np.arange(len(z)) / r.fps, z[:, j, 1], label=label)
        axs[a].set(ylabel=NAMES[j] + " y (px)", xlabel="Time (s)")
        axs[a].legend()
    fig.savefig(OUT / (key + ".png"), dpi=140)
    plt.show()
    plt.close(fig)


def occlusion_report(stage, labels):
    """Optional independent binary annotations, in zero-based full video frames."""
    annotations = pd.read_csv(labels)
    keys = ["key", "frame", "joint"]
    if (
        annotations.duplicated(keys).any()
        or not annotations.occluded.isin([0, 1]).all()
    ):
        raise ValueError("Unique source keys and binary occluded labels required")
    scores = pd.read_csv(OUT / f"{stage}_trial_metrics.csv")
    output = []
    for item in scores.itertuples():
        j = pd.read_parquet(
            OUT / (stage + "_predictions") / item.model / (item.key + ".parquet")
        )
        joined = j.assign(key=item.key).merge(
            annotations, on=keys, validate="one_to_one"
        )
        for category, g in joined.groupby("occluded"):
            g = g[g.u_ref.notna()]
            output.append(
                dict(
                    actor=item.actor,
                    model=item.model,
                    key=item.key,
                    occluded=category,
                    eligible=len(g),
                    coverage=g.error_px.notna().mean(),
                    median_px=g.error_px.median(),
                )
            )
    if not output:
        raise ValueError("No matching annotations for this stage.")
    result = pd.DataFrame(output)
    result.to_csv(OUT / f"{stage}_occlusion.csv", index=False)
    return result
