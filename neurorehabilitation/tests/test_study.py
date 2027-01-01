"""Generate short private-format fixtures and exercise all twenty methods."""

import os, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/src"))
tmp = tempfile.TemporaryDirectory()
os.environ["STROKE_INPUT"] = tmp.name
os.environ["STROKE_OUTPUT"] = tmp.name + "/run"
from stroke_learn import *
from stroke_metrics import edits, edge_f

torch.set_num_threads(1)


def fixture():
    (RAW / "trials").mkdir()
    rng = np.random.default_rng(72)
    for j in range(14):
        for k in range(2):
            n = 60
            y = (np.arange(n) // 10 + k) % 5
            d = pd.DataFrame(
                rng.normal(size=(n, 9)), columns=[r + "acc" for r in REGIONS]
            )
            for i, label in enumerate(LABELS):
                d[label] = (y == i).astype(int)
            d.to_csv(RAW / "trials" / f"s{j}_cup_{k}.csv", index=False)
    m, c = inspect_source()
    m["role"] = np.where(m.person.isin(["s8", "s9", "s10", "s13"]), "test", "dev")
    m["cohort"] = np.where(m.person.isin(["s11", "s12", "s13"]), "healthy", "mild")
    m.loc[m.person == "s10", "cohort"] = "severe"
    m["side"] = "left"
    m.to_csv(RAW / "manifest.csv", index=False)
    c.to_csv(RAW / "channels.csv", index=False)


if __name__ == "__main__":
    fixture()
    a, v = roles()
    assert not {t.person for t in a} & {t.person for t in v}
    assert tokens([1, 1, 2, 1]) == [1, 2, 1]
    assert len([op for op in edits([1, 2, 3], [1, 3, 2]) if op[0] != "equal"]) == 2
    o = options(epochs=1, width=8, window=30, stride=15, batch=8)
    for prefix, names in [("02", CLASSIC), ("03", SEG), ("04", SEQ)]:
        assert len(run_group(prefix, names, o)) == len(names)
        for n in names:
            b = read_model(prefix + "_" + n)
            assert len(assess(b, v)) == len(v)
    print("All model families passed")
    from stroke_experiments import *
    from stroke_explain import *

    classical_cv(o)
    subsets()
    training_checks(o)
    sequence_checks(o)
    rank = comparison()
    b = read_model("03_tcn")
    robustness(b, v)
    domain(o)
    calibration()
    tree_explain(v)
    explain(b, v, steps=2, samples=30)
    efficiency(rank, v)
    freeze(rank)
    scores, summary = test_study()
    agreement(scores[scores.model == "tcn"])
    clinical(scores)
    print("Full analysis passed")
    fit("cnn", a, v, dict(o, epochs=2), "03_cnn")
    assert len(pd.read_csv(OUT / "runs/03_cnn/history.csv")) == 2
    try:
        fit("cnn", a, a, o, "overlap")
        raise AssertionError("Overlap accepted")
    except ValueError as err:
        assert "leakage" in str(err)
    assert score(v[0], tokens(v[0].y), v[0].y)["aer"] == 0
    print("Resume, perfect reference and leakage checks passed")
