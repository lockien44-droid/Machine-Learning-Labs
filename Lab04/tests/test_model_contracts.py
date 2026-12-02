"""Regression checks for configurable networks, checkpoints and preprocessing."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from Lab04.src.checkpoint import load_mlp, save_mlp
from Lab04.src.evaluate import predict
from Lab04.src.model import MLP
from Lab04.src.preprocessing import FEATURES, TARGET, prepare


class ModelContractTests(unittest.TestCase):
    def test_invalid_architecture_is_rejected(self):
        for settings in (
            {"hidden_activations": []},
            {"hidden_activations": ["unknown"]},
            {"output_activation": "unknown"},
            {"dropout_rate": -0.1},
            {"dropout_rate": 1.0},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                MLP(8, [4], **settings)

    def test_output_activation_and_single_sample_shape(self):
        X = torch.zeros(1, 8)
        for activation, expected in (
            ("linear", torch.tensor([-2.])),
            ("relu", torch.tensor([0.])),
            ("softplus", F.softplus(torch.tensor([-2.]))),
        ):
            with self.subTest(activation=activation):
                model = MLP(8, [], output_activation=activation)
                with torch.no_grad():
                    model.output_layer.weight.zero_()
                    model.output_layer.bias.fill_(-2)
                torch.testing.assert_close(model(X), expected)

    def test_prediction_disables_dropout_and_restores_training_mode(self):
        model = MLP(8, [16], dropout_rate=0.75)
        model.train()
        X = np.ones((5, 8), dtype=np.float32)
        first = predict(model, X)
        second = predict(model, X)
        np.testing.assert_array_equal(first, second)
        self.assertTrue(model.training)
        model.eval()
        predict(model, X)
        self.assertFalse(model.training)

    def test_new_and_legacy_checkpoints(self):
        X = torch.ones(3, 8)
        with TemporaryDirectory(dir=Path.cwd()) as temporary:
            path = Path(temporary) / "model.pt"
            for activation in ("linear", "relu", "softplus"):
                with self.subTest(activation=activation):
                    model = MLP(8, [4], hidden_activations=["tanh"],
                                dropout_rate=0.2, output_activation=activation).eval()
                    save_mlp(model, path)
                    restored = load_mlp(path)
                    self.assertEqual(restored.architecture, model.architecture)
                    self.assertFalse(restored.training)
                    torch.testing.assert_close(model(X), restored(X))
            model = MLP(8, [4]).eval()
            torch.save({"input_dim": 8, "hidden": [4],
                        "state_dict": model.state_dict()}, path)
            torch.testing.assert_close(model(X), load_mlp(path)(X))
            torch.save({"format_version": 999}, path)
            with self.assertRaises(ValueError):
                load_mlp(path)

    def test_imputer_and_scaler_learn_only_from_train(self):
        rng = np.random.default_rng(4)
        frame = pd.DataFrame(rng.normal(size=(100, len(FEATURES))), columns=FEATURES)
        frame[TARGET] = np.arange(100, dtype=float)
        frame["row_id"] = np.arange(100)
        frame.loc[::4, FEATURES[0]] = np.nan
        config = {"test_fraction": .2, "validation_fraction": .2, "seed": 42}
        with TemporaryDirectory(dir=Path.cwd()) as temporary:
            root = Path(temporary)
            splits, arrays, processor = prepare(frame, config, root / "first")
            train = splits["train"][FEATURES]
            imputer = processor.named_steps["simpleimputer"]
            scaler = processor.named_steps["standardscaler"]
            np.testing.assert_allclose(imputer.statistics_, train.median())
            filled = train.fillna(train.median())
            np.testing.assert_allclose(scaler.mean_, filled.mean())
            self.assertTrue(all(np.isfinite(pair[0]).all() for pair in arrays.values()))
            altered = frame.copy()
            held_out = pd.concat([splits["validation"], splits["test"]]).index
            altered.loc[held_out, FEATURES] = 100000
            _, _, other = prepare(altered, config, root / "second")
            np.testing.assert_array_equal(
                imputer.statistics_, other.named_steps["simpleimputer"].statistics_)
            np.testing.assert_allclose(
                scaler.mean_, other.named_steps["standardscaler"].mean_, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
