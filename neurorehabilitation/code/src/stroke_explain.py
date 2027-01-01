"""Fixed-stage attribution. Interpret sensitivity rather than causal effects."""

from stroke_learn import *
from stroke_classic import design


def tree_explain(data):
    import shap

    b = read_model("02_forest")
    scaler, forest = b["model"].steps[0][1], b["model"].steps[1][1]
    a = np.concatenate([design(t, b["window"])[0][:20] for t in data[:8]])
    x = scaler.transform(a)
    vals = np.asarray(shap.TreeExplainer(forest).shap_values(x, check_additivity=False))
    if vals.shape[0] != len(a):
        vals = vals.transpose(1, 2, 0)
    names = [
        k + "_" + col
        for k in [
            "mean",
            "sd",
            "rms",
            "abs",
            "energy",
            "entropy",
            "skew",
            "kurt",
            "cross",
            "peak",
            "adjacent",
        ]
        for col in tables()[1].column
    ] + ["sma"]
    return save(
        "05_tree_shap",
        pd.DataFrame(
            dict(feature=names, importance=np.abs(vals).mean((0, 2)))
        ).sort_values("importance", ascending=False),
    )


def explain(b, v, limit=8, steps=16, samples=96):
    import shap

    net = b["net"].to(DEVICE).eval()
    f = tables()[1]
    groups = f.region.replace("", "unmapped").values
    regions = sorted(set(groups))
    rng = np.random.default_rng(42)
    rows = []
    occlusion = []
    for person in sorted({t.person for t in v})[:limit]:
        t = next(t for t in v if t.person == person)
        x = tensor(standard(b, t)[: b["opt"]["window"]])
        with torch.no_grad():
            prob = net(x[None])[0][0].softmax(-1)
        for k in prob.argmax(1).unique().tolist():
            mask = prob.argmax(1) == k

            def response(z):
                return net(z)[0].softmax(-1)[:, mask, k].mean(1)

            base = float(prob[mask, k].mean())
            grad = []
            for alpha in (np.arange(steps) + 0.5) / steps:
                z = (x * float(alpha)).detach().requires_grad_()
                grad.append(torch.autograd.grad(response(z[None]).sum(), z)[0])
            ig = (torch.stack(grad).mean(0) * x).abs().sum(0).cpu().numpy()

            def evaluate(bits):
                idx = [regions.index(g) for g in groups]
                with torch.no_grad():
                    return np.concatenate(
                        [
                            response(x[None] * tensor(u[:, idx]).float()[:, None, :])
                            .cpu()
                            .numpy()
                            for u in np.array_split(
                                bits, max(1, int(np.ceil(len(bits) / 16)))
                            )
                        ]
                    )

            np.random.seed(42)
            if len(regions) > 1:
                ks = shap.KernelExplainer(evaluate, np.zeros((1, len(regions))))
                phi = np.asarray(
                    ks.shap_values(
                        np.ones((1, len(regions))),
                        nsamples=samples,
                        silent=True,
                        l1_reg=0,
                    )
                ).ravel()
            else:
                phi = [base - evaluate(np.zeros((1, 1)))[0]]
            for j, r in enumerate(regions):
                sel = groups == r
                pert = x.clone()
                pert[:, sel] = x[tensor(rng.permutation(len(x)))][:, sel]
                with torch.no_grad():
                    delta = base - float(response(pert[None])[0])
                rows.append(
                    dict(
                        person=person,
                        trial=t.trial,
                        primitive=LABELS[k],
                        region=r,
                        integrated=ig[sel].sum(),
                        kernel=phi[j],
                        permutation=delta,
                    )
                )
            for i in range(0, len(x), 10):
                z = x.clone()
                z[i : i + 10] = 0
                with torch.no_grad():
                    occlusion.append(
                        dict(
                            person=person,
                            trial=t.trial,
                            primitive=LABELS[k],
                            sample=i,
                            delta=base - float(response(z[None])[0]),
                        )
                    )
    save("05_temporal_occlusion", pd.DataFrame(occlusion))
    df = save("05_attribution", pd.DataFrame(rows))
    save(
        "05_stability",
        df.groupby(["primitive", "region"])
        .kernel.agg(["mean", "std", "count"])
        .reset_index(),
    )
    return df


def efficiency(rank, v):
    import copy
    from torch.utils.flop_counter import FlopCounterMode

    rows = []
    for entry in rank.itertuples():
        if entry.model in CLASSIC:
            continue
        b = read_model(entry.tag)
        x = torch.zeros(1, b["opt"]["window"], len(b["mu"]))
        args = (
            (x, tensor([[5]]).cpu())
            if entry.model in ["raw2seq", "seg2seq", "decoder"]
            else (x,)
        )
        net = b["net"].cpu().eval()
        with torch.no_grad():
            net(*args)
            start = time.perf_counter()
            for _ in range(5):
                net(*args)
            ms = (time.perf_counter() - start) * 200
            try:
                with FlopCounterMode(display=False) as fc:
                    net(*args)
                flops = fc.get_total_flops()
            except (RuntimeError, NotImplementedError, AssertionError):
                flops = np.nan
            mb = np.nan
            if DEVICE == "cuda":
                torch.cuda.reset_peak_memory_stats()
                net.to(DEVICE)(*[a.to(DEVICE) for a in args])
                torch.cuda.synchronize()
                mb = torch.cuda.max_memory_allocated() / 1e6
            rows.append(
                dict(
                    model=entry.model,
                    cpu_forward_ms=ms,
                    partial_flops=flops,
                    gpu_peak_mb=mb,
                )
            )
    return save("05_efficiency", pd.DataFrame(rows))
