"""Predeclared development comparisons and independent hold-out evaluation."""

from stroke_learn import *
from stroke_metrics import people, duration, final_report
from stroke_classic import design
from scipy import signal, stats


def comparison():
    allrows = []
    for p, names in [("02", CLASSIC), ("03", SEG), ("04", SEQ)]:
        g = pd.read_csv(OUT / (p + "_ranking.csv"))
        if set(g.model) != set(names):
            raise ValueError(
                "Complete the model group or recreate the ranking from saved runs"
            )
        if set(
            pd.read_csv(OUT / (p + "_validation.csv"), dtype={"trial": str}).trial
        ) != set(t.trial for t in roles()[1]):
            raise ValueError("Validation participants changed")
        allrows.append(g.assign(family=p))
    return (
        pd.concat(allrows).sort_values(["aer", "mae", "model"]).reset_index(drop=True)
    )


def classical_cv(o):
    rows = []
    # Reuse the training participants only for inner sensitivity checks.
    for fold, (a, v) in enumerate(split(roles()[0])):
        for w in [25, 50, 100, 200, 500]:
            b = fit_classic("logistic", a, dict(o, window=w))
            for post in ["raw", "vote", "hmm"]:
                b["opt"]["post"] = post
                rows.append(dict(fold=fold, window=w, post=post, **macro(assess(b, v))))
    return save("02_group_cv", pd.DataFrame(rows))


def subsets():
    a, v = roles()
    f = tables()[1].reset_index(drop=True)
    result = []

    def check(label, transform):
        left = [transform(t) for t in a]
        right = [transform(t) for t in v]
        if not left[0].x.shape[1] or len({t.x.shape[1] for t in left + right}) > 1:
            return
        b = fit_classic("forest", left, options(window=50))
        result.append(
            dict(setting=label, channels=left[0].x.shape[1], **macro(assess(b, right)))
        )

    for kinds in [
        ["acceleration"],
        ["quaternion"],
        ["angle"],
        ["acceleration", "quaternion"],
        list(f.kind.unique()),
    ]:
        name = "+".join(sorted(kinds))
        if not set(kinds) <= set(f.kind) or name in [r["setting"] for r in result]:
            continue
        check(name, lambda t: replace(t, x=t.x[:, f.kind.isin(kinds).values]))
    known = all(t.side in ["left", "right"] for t in a + v)
    if known:
        check(
            "add_affected_side",
            lambda t: replace(
                t,
                x=np.column_stack(
                    [t.x, np.full(len(t.y), int(t.side == "left"), dtype="float32")]
                ),
            ),
        )
    raw = f[f.kind.isin(["acceleration", "quaternion"])]
    if len(raw) and set(raw.region) == set(REGIONS):

        def indices(region):
            return (
                raw[raw.region == region].sort_values(["kind", "column"]).index.tolist()
            )

        for k in [9, 6, 5, 3, 2, 1]:
            if k < 6 and not known:
                continue

            def take(t):
                regs = (
                    REGIONS
                    if k == 9
                    else (
                        REGIONS[3:]
                        if k == 6
                        else (REGIONS[:2] if k == 5 else [])
                        + [
                            t.side + "_" + r
                            for r in ["upperarm", "forearm", "hand"][-min(3, k) :]
                        ]
                    )
                )
                return replace(t, x=t.x[:, sum([indices(r) for r in regs], [])])

            check("direct_sensors_" + str(k), take)
    return save("05_feature_sensor", pd.DataFrame(result))


def training_checks(o):
    a, v = roles()
    rows = []
    for name in SEG:
        b = read_model("03_" + name)
        for key in ["best", "f1"]:
            b["net"].load_state_dict(
                torch.load(
                    OUT / "runs" / ("03_" + name) / (key + ".pt"),
                    map_location="cpu",
                    weights_only=True,
                )
            )
            rows.append(dict(network=name, selection=key, **macro(assess(b, v))))
    save("03_checkpoints", pd.DataFrame(rows))
    rows = []
    for kind, seed in [
        ("ce", 42),
        ("weighted", 42),
        ("smooth", 42),
        ("focal", 42),
        ("weighted", 43),
        ("weighted", 44),
    ]:
        b = fit(
            "tcn", a, v, dict(o, loss=kind, seed=seed), "03_loss_" + kind + str(seed)
        )
        rows.append(dict(loss=kind, seed=seed, **macro(assess(b, v))))
    return save("03_loss_sensitivity", pd.DataFrame(rows))


def sequence_checks(o):
    a, v = roles()
    rows = []
    for ratio in [1.0, 0.75]:
        b = (
            read_model("04_raw2seq")
            if ratio == 1
            else fit("raw2seq", a, v, dict(o, teacher=ratio), "04_mixed")
        )
        for beam, trans in [(1, 0), (3, 0), (3, 0.2)]:
            b["opt"] = dict(b["opt"], beam=beam, transition=trans)
            rows.append(
                dict(teacher=ratio, beam=beam, transition=trans, **macro(assess(b, v)))
            )
    return save("04_decoding", pd.DataFrame(rows))


def robustness(b, v):
    rng = np.random.default_rng(42)
    rows = []

    def check(name, fn):
        data = [replace(t, x=fn(t.x).astype("float32")) for t in v]
        rows.append(dict(setting=name, **macro(assess(b, data))))

    check("reference_100Hz", lambda x: x)
    for q in [2, 4]:
        check(
            str(100 // q) + "Hz_reconstructed",
            lambda x: signal.resample_poly(
                signal.resample_poly(x, 1, q, axis=0), q, 1, axis=0
            )[: len(x)],
        )
    for snr in [30, 20, 10]:
        check(
            str(snr) + "dB",
            lambda x: x + rng.normal(size=x.shape) * x.std(0) * 10 ** (-snr / 20),
        )
    for frac in [0.05, 0.10, 0.20]:
        check(
            "missing_" + str(frac),
            lambda x: np.where(rng.random((len(x), 1)) < frac, b["mu"], x),
        )
    f = tables()[1]
    regions = [r for r in REGIONS if r in set(f.region)]
    for group in [[r] for r in regions] + ([regions[:2]] if len(regions) > 1 else []):
        mask = f.region.isin(group).to_numpy()
        check("mask_" + "+".join(group), lambda x: np.where(mask, b["mu"], x))
    for w in [25, 50, 100, 200, 500]:
        alt = dict(b, opt=dict(b["opt"], window=w, stride=w // 2))
        rows.append(dict(setting="inference_window_" + str(w), **macro(assess(alt, v))))
    return save("05_robustness", pd.DataFrame(rows))


def domain(o):
    a, v = roles()
    h = load(group="healthy")
    rows = []

    def add(setting, b, tag):
        rows.append(dict(setting=setting, tag=tag, **macro(assess(b, v))))

    add("stroke", read_model("03_tcn"), "03_tcn")
    if len({t.person for t in h}) >= 2:
        ha, hv = next(split(h))
        base = fit("tcn", ha, hv, o, "05_healthy")
        add("healthy", base, "05_healthy")
        add("pooled", fit("tcn", a + h, v, o, "05_pooled"), "05_pooled")
        add("transfer", fit("tcn", a, v, o, "05_transfer", initial=base), "05_transfer")
    return save("05_domains", pd.DataFrame(rows))


def calibration():
    a, v = roles()
    rows = []
    for person in sorted({t.person for t in v}):
        trials = sorted([t for t in v if t.person == person], key=lambda t: t.trial)
        budget = max([k for k in [0, 1, 3, 5] if k < len(trials)])
        if not budget:
            continue
        for k in [0, 1, 3, 5]:
            if k > budget:
                continue
            b = fit_classic("logistic", a + trials[:k], options(window=50))
            rows.append(
                dict(person=person, budget=k, **macro(assess(b, trials[budget:])))
            )
    return save(
        "05_calibration",
        pd.DataFrame(rows, columns=None if rows else ["person", "budget", "aer"]),
    )


def freeze(rank):
    m, f, l = tables()
    chosen = rank.drop_duplicates("family")
    tags = list(chosen.tag)
    extra = pd.read_csv(OUT / "05_domains.csv").tag.tolist()
    for tag in dict.fromkeys(tags + extra):
        src = OUT / "runs" / tag
        dest = OUT / "05_frozen" / tag
        dest.mkdir(parents=True, exist_ok=True)
        for file in src.glob("model.*"):
            shutil.copy2(file, dest / file.name)
    plan = dict(
        primary=tags[0],
        tags=tags,
        domain=extra,
        registry=m.to_dict("records"),
        features=f.to_dict("records"),
        labels=l,
    )
    (OUT / "05_selection.json").write_text(json.dumps(plan, indent=2))
    return tags


def test_study():
    plan = json.loads((OUT / "05_selection.json").read_text())
    m, f, l = tables()
    if (
        plan["registry"] != m.to_dict("records")
        or plan["features"] != f.to_dict("records")
        or l != plan["labels"]
    ):
        raise ValueError("Study inputs changed since selection")
    data = load("test", "all")
    if not any(t.cohort != "healthy" for t in data):
        raise ValueError("No held-out stroke people")
    rows = []
    dur = []
    domains = []
    for tag in dict.fromkeys(plan["tags"] + plan["domain"]):
        b = read_model(tag, True)
        df = assess(b, data)
        if tag in plan["tags"]:
            rows.append(df)
            for t, p in zip(data, df.prediction):
                dur.extend(
                    dict(model=b["name"], **r)
                    for r in duration(t, list(map(int, p.split())))
                )
        if tag in plan["domain"]:
            domains.append(df.assign(experiment=tag))
    allscores = save("06_trials", pd.concat(rows))
    save("06_domain", pd.concat(domains))
    save("06_duration", pd.DataFrame(dur))
    stroke = allscores[allscores.cohort != "healthy"]
    summary = final_report(stroke)
    base = stroke[stroke.model == plan["primary"][3:]]
    rng = np.random.default_rng(42)
    deltas = []
    for model, g in stroke.groupby("model"):
        d = people(base).aer - people(g).aer
        lo, hi = (
            np.percentile(rng.choice(d, (2000, len(d))).mean(1), [2.5, 97.5])
            if len(d) > 1
            else [np.nan] * 2
        )
        deltas.append(dict(comparator=model, delta=d.mean(), low=lo, high=hi))
    save("06_paired", pd.DataFrame(deltas))
    return allscores, summary


def agreement(g):
    a = g.groupby("person")[["n", "estimated", "bias"]].mean()
    diff = a.bias
    avg = (a.n + a.estimated) / 2
    offset = diff.mean()
    span = 1.96 * diff.std()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    ax[0].scatter(a.n, a.estimated)
    ax[0].plot([0, a.n.max()], [0, a.n.max()], "--")
    ax[0].set(xlabel="Reference count", ylabel="Predicted count")
    ax[1].scatter(avg, diff)
    for value in [offset, offset - span, offset + span]:
        if np.isfinite(value):
            ax[1].axhline(value, ls="--")
    ax[1].set(xlabel="Average count", ylabel="Predicted minus reference")
    fig.savefig(OUT / "06_agreement.png")
    return save(
        "06_limits",
        pd.DataFrame(
            [dict(bias=offset, low=offset - span, high=offset + span, n=len(a))]
        ),
    )


def clinical(df):
    a = (
        df.assign(fma=pd.to_numeric(df.fma, errors="coerce"))
        .groupby("person")[["aer", "mae", "fma"]]
        .mean()
        .dropna()
    )
    rows = []
    for key in ["aer", "mae"]:
        if len(a) >= 3 and a.fma.nunique() > 1 and a[key].nunique() > 1:
            rho, p = stats.spearmanr(a.fma, a[key])
            rows.append(dict(metric=key, n=len(a), rho=rho, p_exploratory=p))
    return save(
        "06_clinical",
        pd.DataFrame(rows, columns=["metric", "n", "rho", "p_exploratory"]),
    )


def dense_figures(plan):
    """Visualise already fixed methods without changing the Test decision."""
    from sklearn.metrics import confusion_matrix
    import matplotlib.pyplot as plt

    data = load("test", "all")
    data = [t for t in data if t.cohort != "healthy"]
    tag = next(t for t in plan["tags"] if t.startswith("03_"))
    b = read_model(tag, True)
    mat = np.zeros((5, 5), int)
    examples = []
    for t in data:
        s, y, _ = predict(b, t)
        mat += confusion_matrix(t.y, y, labels=range(5))
        examples.append((score(t, s)["aer"], t, y))
    examples.sort(key=lambda a: a[0])
    save("06_confusion", pd.DataFrame(mat, columns=LABELS).assign(reference=LABELS))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4), layout="constrained")
    im = ax[0].imshow(
        mat / mat.sum(1, keepdims=True).clip(1), vmin=0, vmax=1, cmap="Blues"
    )
    ax[0].set(
        xticks=range(5),
        yticks=range(5),
        xticklabels=LABELS,
        yticklabels=LABELS,
        xlabel="Predicted class",
        ylabel="Reference class",
    )
    ax[0].tick_params(axis="x", rotation=30)
    fig.colorbar(im, ax=ax[0])
    err, t, y = examples[-1]
    for z, l in [(t.y, "Reference"), (y, "Prediction")]:
        ax[1].step(np.arange(len(z)) / 100, z, where="post", label=l, alpha=0.8)
    ax[1].set(
        yticks=range(5),
        yticklabels=LABELS,
        xlabel="Time (s)",
        title=f"{tag} · highest trial AER {err:.2f}",
    )
    ax[1].legend()
    fig.savefig(OUT / "06_dense_review.png")
    return fig
