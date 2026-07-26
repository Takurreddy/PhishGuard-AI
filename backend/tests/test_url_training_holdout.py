"""Tests for the unified URL training holdout path."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


def _load_train_unified_module():
    module_path = Path(__file__).resolve().parents[2] / "ml" / "url_model" / "train_unified.py"
    spec = importlib.util.spec_from_file_location("train_unified", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


class _ToyModel:
    def __init__(self, bias: float):
        self.bias = bias

    def predict_proba(self, features):
        values = np.asarray(features, dtype=np.float32)
        scores = np.clip(values[:, 0] * 0.1 + self.bias, 0.0, 1.0)
        return np.column_stack([1.0 - scores, scores])


class _ToyMetaModel:
    def predict_proba(self, features):
        values = np.asarray(features, dtype=np.float32)
        scores = np.clip(values[:, 0] * 0.6 + values[:, 1] * 0.05, 0.0, 1.0)
        return np.column_stack([1.0 - scores, scores])


def test_split_dataset_keeps_holdout_disjoint():
    module = _load_train_unified_module()

    frame = pd.DataFrame(
        {
            "row_id": np.arange(40),
            "feature_a": np.linspace(0.0, 1.0, 40),
            "feature_b": np.arange(40) % 3,
            "label": [0, 1] * 20,
        }
    )

    X_train, X_holdout, y_train, y_holdout = module.split_dataset(
        frame.drop(columns=["label"]),
        frame["label"],
        test_size=0.25,
        random_state=7,
    )

    assert len(X_train) + len(X_holdout) == len(frame)
    assert len(y_train) + len(y_holdout) == len(frame)

    train_ids = set(X_train[:, 0].astype(int).tolist())
    holdout_ids = set(X_holdout[:, 0].astype(int).tolist())
    assert train_ids.isdisjoint(holdout_ids)

    assert set(np.unique(y_train)).issubset({0, 1})
    assert set(np.unique(y_holdout)).issubset({0, 1})


def test_holdout_ensemble_uses_unseen_split():
    module = _load_train_unified_module()

    base_models = [
        ("ds1", _ToyModel(0.20), pd.DataFrame(), pd.Series(dtype=int)),
        ("ds2", _ToyModel(0.35), pd.DataFrame(), pd.Series(dtype=int)),
    ]
    holdout_sets = [
        (
            "ds1",
            np.array([[1.0, 0.1], [2.0, 0.2], [3.0, 0.3]], dtype=np.float32),
            np.array([0, 0, 1], dtype=int),
        ),
        (
            "ds2",
            np.array([[4.0, 0.4], [5.0, 0.5], [6.0, 0.6]], dtype=np.float32),
            np.array([0, 1, 1], dtype=int),
        ),
    ]

    metrics = module.evaluate_holdout_ensemble(base_models, holdout_sets, _ToyMetaModel())

    assert metrics["n_samples"] == 6
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert len(metrics["confusion_matrix"]) == 2
    assert len(metrics["confusion_matrix"][0]) == 2
