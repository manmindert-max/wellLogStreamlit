from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from welllogsai.data.synthetic import generate_synthetic_dataset
from welllogsai.experiment.artifacts import load_json, load_model_state, load_normalizer, save_json, save_model_state, save_normalizer
from welllogsai.models.cnn_param import CnnParamModel
from welllogsai.train.trainer import TrainConfig, train_cnn_param_model


class TestArtifactsReplay(unittest.TestCase):
    def test_save_and_reload_normalizer_and_model(self) -> None:
        ds = generate_synthetic_dataset(n_wells=30, n_months=24, depth_samples=64, seed=7)
        out = train_cnn_param_model(ds, config=TrainConfig(epochs=2, batch_size=16, seed=7, device="cpu"))
        model: torch.nn.Module = out["model"]
        normalizer = out["normalizer"]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            save_normalizer(root / "normalizer.npz", normalizer)
            save_model_state(root / "model_state.pt", model)
            save_json(root / "config.json", {"width": 64, "dropout_p": 0.1})

            normalizer2 = load_normalizer(root / "normalizer.npz")
            cfg = load_json(root / "config.json")
            self.assertIsInstance(cfg, dict)

            model2 = CnnParamModel(
                n_curves=int(ds.curves.shape[1]),
                n_streams=len(ds.stream_names),
                width=int(cfg.get("width", 64)),  # type: ignore[union-attr]
                dropout_p=float(cfg.get("dropout_p", 0.1)),  # type: ignore[union-attr]
            )
            load_model_state(root / "model_state.pt", model2, map_location="cpu")
            model2.eval()

            x = normalizer.transform(ds.curves[:5])
            x2 = normalizer2.transform(ds.curves[:5])
            self.assertTrue(np.allclose(x, x2, rtol=0.0, atol=0.0))

            with torch.no_grad():
                p1 = model(torch.from_numpy(x)).numpy()
                p2 = model2(torch.from_numpy(x2)).numpy()
            self.assertTrue(np.allclose(p1, p2, rtol=0.0, atol=0.0))


if __name__ == "__main__":
    unittest.main()

