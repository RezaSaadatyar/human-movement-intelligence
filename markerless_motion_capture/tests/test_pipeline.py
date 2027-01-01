"""Offline integration checks. All fixtures are generated in a temporary folder."""

import os, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy.io import savemat
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/src"))
import movi_source as src
import pose, kinematics as kin, refinement as deep, evaluation as ev


class TestStudy(unittest.TestCase):
    def test_pipeline(self):
        deep.torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as loc:
            path = Path(loc)
            cam = path / "Camera_parameters"
            cam.mkdir()
            for m in (src, pose, kin, deep, ev):
                p = patch.object(m, "OUT", path)
                p.start()
                self.addCleanup(p.stop)
            k = np.array([[500.0, 0, 400], [0, 500, 300], [0, 0, 1]])
            np.savez(
                cam / "cameraParams_PG1.npz",
                IntrinsicMatrix=k.T,
                RadialDistortion=np.zeros(2),
            )
            np.savez(
                cam / "Extrinsics_PG1.npz",
                rotationMatrix=np.eye(3),
                translationVector=np.zeros(3),
            )
            cal = src.camera(cam, "PG1")
            np.testing.assert_allclose(
                src.project(np.array([[100.0, 0, 1000], [0, 40, 1000]]), cal),
                [[450, 300], [400, 320]],
            )
            assert np.isnan(src.project(np.array([[0.0, 0, -1]]), cal)).all()
            xyz = np.random.default_rng(2).normal(0, 30, (144, 52, 3))
            xyz[:, :, 2] = 1000
            for i in range(1, 5):
                v = cv2.VideoWriter(
                    str(path / f"F_PG1_Subject_{i}_L.avi"),
                    cv2.VideoWriter_fourcc(*"MJPG"),
                    30,
                    (800, 600),
                )
                for _ in range(36):
                    v.write(np.zeros((600, 800, 3), np.uint8))
                v.release()
                for kind, m in [
                    (
                        "v3d",
                        dict(
                            motions_list="walking", flags30=[1, 36], flags120=[1, 144]
                        ),
                    ),
                    ("amass", dict(description="walking", jointsLocation_amass=xyz)),
                ]:
                    savemat(
                        path / f"F_{kind}_Subject_{i}.mat", dict(subject=dict(move=m))
                    )
            table, refs = src.clips(path)
            t = src.partition(table, refs)
            assert len(t) == 4 and all(len(r) == 36 for r in refs.values())
            with self.assertRaises(ValueError):
                src.check(pd.concat([t, t]))
            dev, test = src.registry(), src.registry(True)

            def stub(im):
                return np.column_stack(
                    [np.arange(12) ** 2 + 330, np.arange(12) + 300, np.ones(12)]
                )

            with self.assertRaises(ValueError):
                pose.extract(test, "stub", backend=stub)
            pose.extract(dev, "stub", backend=stub)
            data = pose.inputs(dev, "stub")
            raw = kin.baseline(data, "stub", "raw")
            raw.to_csv(path / "02_metrics.csv", index=False)
            pd.concat([kin.baseline(data, "stub", m) for m in kin.FILTERS[1:]]).to_csv(
                path / "03_metrics.csv", index=False
            )
            x = data[0][1].copy()
            x[10] = np.nan
            for m in kin.FILTERS:
                assert np.isnan(kin.filtered(x, m, 30)[10]).all()
            assert (
                kin.globalscore(data[0][0], refs[t.key.iloc[0]], refs[t.key.iloc[0]])[
                    "median_px"
                ]
                == 0
            )
            o = deep.Options(epochs=1, batch=2, width=16)
            scores = pd.concat([deep.train(data, "stub", m, o) for m in deep.MODELS])
            scores.to_csv(path / "04_metrics.csv", index=False)
            deep.train(data, "stub", "cnn", deep.replace(o, resume=True, epochs=2))
            rank, rows = ev.candidates()
            assert len(rank) == 11
            ev.ablations(rank, o)
            plan = ev.freeze(rank, rows)
            assert plan == ev.read_plan()
            pose.extract(test, "stub", True, stub)
            for stage, cohort in [("05", dev[dev.role == "Validation"]), ("06", test)]:
                df, people = ev.evaluate(cohort, plan["models"], stage)
                ev.panels(stage)
                assert len(df) == 3
            assert len(ev.paired(people, people.model.iloc[0])) == 2


if __name__ == "__main__":
    unittest.main()
