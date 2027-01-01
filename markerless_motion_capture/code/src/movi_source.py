"""Round F registration. See MoVi Toolbox, MoCap/video.py and single_motions.m."""

import os, re
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[2]
RAW = Path(os.getenv("MOVI_ROOT", ROOT / "data/raw")).expanduser()
OUT = Path(os.getenv("MOVI_OUTPUT", ROOT / "output")).expanduser()
OUT.mkdir(exist_ok=True, parents=True)
NAMES = [
    f"{side}_{part}"
    for part in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
    for side in ("left", "right")
]
SMPL = [16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8]
TASKS = ("walk", "sit", "jump")


def action(label):
    s = re.sub("[^a-z]", "", str(label).lower())
    if "walk" in s and "back" not in s:
        return "walk"
    if "sit" in s and "cross" not in s and "stand" not in s:
        return "sit"
    if (
        "jump" in s
        and "jack" not in s
        and ("vertical" in s or s in ("jump", "jumping"))
    ):
        return "jump"
    return None


def movements(path):
    mat = loadmat(path, simplify_cells=True)
    structs = [v for v in mat.values() if isinstance(v, dict) and "move" in v]
    if len(structs) != 1:
        raise ValueError(f"{path}: expected one MoVi subject structure with move")
    return list(np.atleast_1d(structs[0]["move"]).flat)


def discover(raw=RAW):
    files = {}
    patterns = {
        "amass": r"f_amass_subject_(\d+)\.mat",
        "v3d": r"f_v3d_subject_(\d+)\.mat",
        **{p: rf"f_{p}_subject_(\d+)(?:_l)?\.(?:avi|mp4)" for p in ("PG1", "PG2")},
    }
    for path in raw.rglob("*"):
        for kind, p in patterns.items():
            m = re.fullmatch(p, path.name, re.I)
            if m:
                key = f"S{int(m[1]):03d}"
                if kind in files.setdefault(key, {}):
                    raise ValueError(f"Duplicate {key} {kind}")
                files[key][kind] = str(path.resolve())
    if not files:
        raise FileNotFoundError(
            f"Extract authorised F_amass, F_v3d and F_PG1/PG2 files under {raw}. See README."
        )
    return (
        pd.DataFrame.from_dict(files, orient="index")
        .rename_axis("actor")
        .reset_index()
        .reindex(columns=["actor", *patterns])
        .sort_values("actor")
    )


def camera(folder, view):
    params = {}
    for key in ["cameraParams", "Extrinsics"]:
        with np.load(folder / f"{key}_{view}.npz", allow_pickle=False) as data:
            params.update(dict(data))
    k = np.asarray(params["IntrinsicMatrix"], float).T.copy()
    r = np.asarray(params["rotationMatrix"], float).T.copy()
    t = np.asarray(params["translationVector"], float).reshape(3)
    d = np.asarray(params["RadialDistortion"], float).ravel()
    if (
        not np.allclose(r @ r.T, np.eye(3), atol=1e-4)
        or np.linalg.det(r) < 0
        or min(k[0, 0], k[1, 1]) <= 0
        or len(d) not in (2, 3)
    ):
        raise ValueError("Invalid MATLAB camera convention")
    return k, r, t, np.array([*d[:2], 0.0, 0.0, d[2] if len(d) == 3 else 0.0])


def project(xyz, cal):
    k, r, t, d = cal
    x = np.ascontiguousarray(xyz, dtype=np.float64).reshape(-1, 3)
    valid = (
        np.isfinite(x).all(1)
        & (np.linalg.norm(x, axis=1) > 0)
        & ((x @ r.T + t)[:, 2] > 0)
    )
    uv = np.full((len(x), 2), np.nan)
    if valid.any():
        uv[valid] = cv2.projectPoints(x[valid], cv2.Rodrigues(r)[0], t, k, d)[0][:, 0]
    return uv.reshape(*xyz.shape[:-1], 2)


def clips(raw=RAW, tasks=TASKS, views=("PG1", "PG2"), actors=None):
    inv = discover(raw)
    inv.to_csv(OUT / "01_inventory.csv", index=False)
    mapping = pd.DataFrame(
        dict(
            joint=NAMES,
            smplh_index=SMPL,
            mediapipe_index=[11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28],
            coco_index=range(5, 17),
        )
    )
    # MediaPipe interleaves hand points between wrists and hips.

    mapping.to_csv(OUT / "01_joint_mapping.csv", index=False)
    rows = []
    refs = {}
    issues = []
    for rec in inv.dropna(subset=["amass", "v3d"]).to_dict("records"):
        who = rec["actor"]
        if actors and who not in actors:
            continue
        a = movements(rec["amass"])
        v = movements(rec["v3d"])[0]
        f30 = np.atleast_2d(v["flags30"])
        f120 = np.atleast_2d(v["flags120"])
        labels = np.atleast_1d(v.get("motions_list", [])).ravel()
        if f30.shape != f120.shape or f30.shape != (len(a), 2) or len(labels) != len(a):
            raise ValueError(f"{who}: check V3D flags and AMASS move order")
        for view in views:
            if pd.isna(rec[view]):
                continue
            path = rec[view]
            reader = cv2.VideoCapture(path)
            fps = reader.get(cv2.CAP_PROP_FPS)
            w, h, n = [int(reader.get(prop)) for prop in (3, 4, 7)]
            reader.release()
            if not np.isclose(fps, 30, atol=0.1) or (w, h) != (800, 600):
                raise ValueError(
                    f"{path}: expected native PG 800 × 600, 30 fps. Check calibration before changing."
                )
            cal = camera(raw / "Camera_parameters", view)
            for i, m in enumerate(a):
                name = action(labels[i])
                desc = action(m.get("description", ""))
                if name and desc and desc != name:
                    raise ValueError(f"{who} motion {i+1}: inconsistent task labels")
                task = name or desc
                if task not in tasks:
                    continue
                first, last = map(int, f30[i])
                lo, hi = map(int, f120[i])
                xyz = np.asarray(m["jointsLocation_amass"], float)
                if xyz.ndim != 3 or xyz.shape[1:] != (52, 3):
                    raise ValueError(f"{who}: inspect jointsLocation_amass {xyz.shape}")
                if not (
                    1 <= first <= last <= n
                    and 1 <= lo <= hi
                    and abs(hi - lo + 1 - len(xyz)) <= 3
                    and abs(len(xyz[::4]) - (last - first + 1)) <= 1
                ):
                    issues.append(
                        [who, view, i + 1, task, first, last, len(xyz), lo, hi]
                    )
                    continue
                length = min(last - first + 1, len(xyz[::4]))
                key = f"{who}_{view}_{i+1:02d}"
                ref = project(xyz[::4][:length, SMPL], cal)
                inside = (
                    (ref[..., 0] >= 0)
                    & (ref[..., 0] < w)
                    & (ref[..., 1] >= 0)
                    & (ref[..., 1] < h)
                )
                ref[~inside] = np.nan
                if not inside.any():
                    raise ValueError(
                        f"{key}: all joints outside frame. Check world frame and units."
                    )
                refs[key] = ref.astype("float32")
                rows.append(
                    dict(
                        key=key,
                        actor=who,
                        task=task,
                        view=view,
                        motion=i + 1,
                        label=str(labels[i]),
                        path=path,
                        start=first - 1,
                        stop=first - 1 + length,
                        source_end=last,
                        mocap_first=lo,
                        mocap_length=len(xyz),
                        fps=fps,
                        w=w,
                        h=h,
                        reference_coverage=inside.mean(),
                    )
                )
    pd.DataFrame(
        issues, columns="actor view motion task first last rows lo hi".split()
    ).to_csv(OUT / "01_alignment_exclusions.csv", index=False)
    if not rows:
        raise ValueError(
            "No aligned trials. Inspect 01_inventory, V3D motions_list, flags and 01_alignment_exclusions."
        )
    return pd.DataFrame(rows), refs


def partition(table, refs, seed=42):
    people = sorted(table.actor.unique())
    np.random.default_rng(seed).shuffle(people)
    if len(people) < 3:
        raise ValueError(
            "At least three people for disjoint roles. Use clips() alone to inspect smaller pilots."
        )
    m = max(1, round(0.2 * len(people)))
    roles = {
        p: ("Test" if i < m else "Validation" if i < 2 * m else "Train")
        for i, p in enumerate(people)
    }
    t = table.assign(role=table.actor.map(roles))
    check(t)
    t.to_csv(OUT / "01_pair_registry.csv", index=False)
    t.groupby(["role", "task", "view"]).agg(
        actors=("actor", "nunique"),
        trials=("key", "size"),
        coverage=("reference_coverage", "mean"),
    ).to_csv(OUT / "01_camera_coverage.csv")
    np.savez_compressed(OUT / "01_reference.npz", **refs)
    return t


def check(t):
    if (
        t.key.duplicated().any()
        or t.actor.isna().any()
        or t.groupby("actor").role.nunique().max() != 1
        or set(t.role) != {"Train", "Validation", "Test"}
    ):
        raise ValueError("Trial identity or participant role conflict")


def registry(test=False):
    t = pd.read_csv(OUT / "01_pair_registry.csv")
    check(t)
    return t.loc[(t.role == "Test") == test].copy()


def frames(row):
    cap = cv2.VideoCapture(row.path)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(row.start))
        if abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - row.start) > 0.5:
            raise IOError("Seek failed")
        for i in range(row.start, row.stop):
            ok, frame = cap.read()
            if not ok:
                raise IOError(f"{row.key}: missing frame {i}")
            yield frame
    finally:
        cap.release()


def examples(t, refs, indices=(0.15, 0.5, 0.85)):
    """Review reference coordinates without storing any image files."""
    import matplotlib.pyplot as plt

    for r in t.itertuples():
        targets = {
            min(r.stop - r.start - 1, int(q * (r.stop - r.start))) for q in indices
        }
        fig, axes = plt.subplots(
            1, len(targets), figsize=(5 * len(targets), 4), squeeze=False
        )
        k = 0
        for j, frame in enumerate(frames(r)):
            if j not in targets:
                continue
            ax = axes[0, k]
            k += 1
            ax.imshow(frame[:, :, ::-1])
            for side, col in enumerate(["cyan", "orange"]):
                q = refs[r.key][j, side::2]
                for chain in [[0, 1, 2], [0, 3, 4, 5]]:
                    ax.plot(*q[chain].T, "o-", ms=3, color=col)
            ax.set_title(f"{r.key} · frame {r.start+j}")
            ax.axis("off")
        plt.show()
        plt.close(fig)
