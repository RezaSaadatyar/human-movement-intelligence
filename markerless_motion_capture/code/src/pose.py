"""Native-frame single-person inference, retaining detector failures."""

from time import perf_counter
from urllib.request import urlretrieve
import cv2
import numpy as np
import pandas as pd
from movi_source import OUT, RAW, frames

ENGINES = ("mediapipe", "rtmpose")
MP_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"


def detector(name):
    if name == "mediapipe":
        import mediapipe as mp

        model = RAW / "models" / "pose_landmarker_full.task"
        if not model.exists():
            model.parent.mkdir(exist_ok=True, parents=True)
            tmp = model.with_suffix(".part")
            urlretrieve(MP_URL, tmp)
            tmp.replace(model)
        v = mp.tasks.vision
        runner = v.PoseLandmarker.create_from_options(
            v.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
                running_mode=v.RunningMode.IMAGE,
                num_poses=1,
            )
        )

        def predict(frame):
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )
            poses = runner.detect(image).pose_landmarks
            if poses:
                h, w = frame.shape[:2]
                return np.array(
                    [
                        (p.x * w, p.y * h, min(p.visibility, p.presence))
                        for p in poses[0]
                    ]
                )[[11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]]

        return predict
    if name != "rtmpose":
        raise ValueError(name)
    from rtmlib import Body

    runner = Body(
        mode="balanced", backend="onnxruntime", device="cpu", to_openpose=False
    )

    def predict(frame):
        points, scores = runner(frame)
        if len(points):
            idx = int(np.argmax(scores[:, 5:17].mean(1)))
            if points.shape[1] != 17:
                raise ValueError("COCO 17 layout required")
            return np.column_stack((points[idx, 5:17], scores[idx, 5:17]))

    return predict


def extract(table, engine, test=False, backend=None):
    if not ((table.role == "Test") == test).all():
        raise ValueError("Incorrect participant role for inference")
    model = backend if backend is not None else detector(engine)
    dest = OUT / ("06_test" if test else "02_dev") / engine
    dest.mkdir(exist_ok=True, parents=True)
    rows = []
    for r in table.itertuples():
        x = np.full((r.stop - r.start, 12, 3), np.nan, dtype="float32")
        elapsed = []
        for j, im in enumerate(frames(r)):
            tic = perf_counter()
            p = model(im)
            elapsed.append(perf_counter() - tic)
            if p is not None:
                if p.shape != (12, 3):
                    raise ValueError("Unexpected detector shape")
                x[j] = p
        x[~np.isfinite(x).all(-1)] = np.nan
        np.savez_compressed(
            dest / (r.key + ".npz"), points=x, start=r.start, stop=r.stop
        )
        rows.append(
            dict(
                key=r.key,
                engine=engine,
                frames=len(x),
                coverage=np.isfinite(x[:, :, 0]).mean(),
                failed_frames=(~np.isfinite(x[:, :, 0]).any(1)).sum(),
                ms_frame=1000 * np.mean(elapsed),
                fps=len(x) / max(sum(elapsed), 1e-10),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(dest / "runtime.csv", index=False)
    return df


def inputs(t, engine, test=False):
    if not ((t.role == "Test") == test).all():
        raise ValueError("Incorrect cohort requested")
    data = []
    with np.load(OUT / "01_reference.npz") as refs:
        for r in t.itertuples():
            with np.load(
                OUT / ("06_test" if test else "02_dev") / engine / (r.key + ".npz")
            ) as f:
                if int(f["start"]) != r.start or int(f["stop"]) != r.stop:
                    raise ValueError(r.key)
                x = f["points"]
            y = refs[r.key]
            if x.shape != (r.stop - r.start, 12, 3) or y.shape != x[:, :, :2].shape:
                raise ValueError(r.key)
            data.append((r, x, y))
    return data
