"""Window descriptors and decoding. Train-only estimates."""

from stroke_data import *
from scipy.stats import skew, kurtosis
from scipy.ndimage import uniform_filter1d
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

CLASSIC = ["prior", "logistic", "lda", "svm", "forest", "xgboost"]


def design(t, w, step=10, limit=None, rng=None):
    x = t.x
    n = len(x)
    centres = np.arange(0, n, step)
    if limit and len(centres) > limit:
        centres = np.sort(rng.choice(centres, limit, replace=False))
    a = np.pad(x, ((w // 2, w - 1 - w // 2), (0, 0)), mode="edge")
    a = np.lib.stride_tricks.sliding_window_view(a, w, axis=0)
    return (
        np.vstack(
            [
                describe(a[centres[i : i + 96]].astype(float), w)
                for i in range(0, len(centres), 96)
            ]
        ),
        t.y[centres],
        centres,
    )


def describe(a, w):
    m = a.mean(2)
    sd = a.std(2)
    z = a - m[..., None]
    power = abs(np.fft.rfft(z, axis=-1)) ** 2
    p = power / (power.sum(-1, keepdims=True) + 1e-10)
    u = z / (sd[..., None] + 1e-9)
    features = [
        m,
        sd,
        np.sqrt((a * a).mean(2)),
        abs(a).mean(2),
        (a * a).sum(2),
        -(p * np.log(p + 1e-12)).sum(2),
        (u**3).mean(2),
        (u**4).mean(2) - 3,
        ((z[:, :, 1:] * z[:, :, :-1]) < 0).mean(2),
        power.argmax(2) * 100 / w,
        (u * np.roll(u, 1, axis=1)).mean(2),
        abs(a).sum(1).mean(1, keepdims=True),
    ]
    return np.hstack(features).astype("float32")


def transitions(data):
    mat = np.ones((5, 5))
    prior = np.ones(5)
    for t in data:
        np.add.at(mat, (t.y[:-1], t.y[1:]), 1)
        prior[t.y[0]] += 1
    return np.log(mat / mat.sum(1, keepdims=True)), np.log(prior / prior.sum())


def viterbi(p, tr):
    a, init = tr
    v = init + np.log(p[0] + 1e-8)
    back = []
    for row in p[1:]:
        s = v[:, None] + a
        back.append(s.argmax(0))
        v = s.max(0) + np.log(row + 1e-8)
    path = [v.argmax()]
    for s in reversed(back):
        path.append(s[path[-1]])
    return np.array(path[::-1])


def fit_classic(name, data, opt):
    seed = opt["seed"]
    w = opt["window"]
    models = dict(
        prior=DummyClassifier(strategy="prior"),
        lda=LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        logistic=LogisticRegression(max_iter=500, class_weight="balanced"),
        forest=RandomForestClassifier(
            n_estimators=100,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=2,
            random_state=seed,
        ),
        svm=SVC(class_weight="balanced", probability=True, random_state=seed),
    )
    if name == "xgboost":
        from xgboost import XGBClassifier

        models[name] = XGBClassifier(
            n_estimators=80, max_depth=4, n_jobs=2, random_state=seed
        )
    rng = np.random.default_rng(seed)
    budget = max(1, opt["centres"] // len(data))
    rows = [design(t, w, limit=budget, rng=rng) for t in data]
    x = np.concatenate([a for a, b, c in rows])
    y = np.concatenate([b for a, b, c in rows])
    if set(y) != set(range(5)):
        raise ValueError("All five classes must occur at training centres")
    if name == "svm" and len(y) > opt["svm_limit"]:
        from sklearn.model_selection import train_test_split

        x, _, y, _ = train_test_split(
            x, y, train_size=opt["svm_limit"], stratify=y, random_state=seed
        )
    model = make_pipeline(StandardScaler(), models[name]).fit(x, y)
    return dict(name=name, model=model, window=w, trans=transitions(data), opt=opt)


def classic_predict(bundle, t):
    x, _, centres = design(t, bundle["window"])
    p = bundle["model"].predict_proba(x)
    idx = np.minimum((np.arange(len(t.y)) + 5) // 10, len(centres) - 1)
    p = p[idx]
    mode = bundle["opt"]["post"]
    if mode == "hmm":
        y = viterbi(p, bundle["trans"])
    elif mode == "vote":
        y = uniform_filter1d(np.eye(5)[p.argmax(1)], 11, axis=0).argmax(1)
    else:
        y = p.argmax(1)
    return tokens(y), y, p
