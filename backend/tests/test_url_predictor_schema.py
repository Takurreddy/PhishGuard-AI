"""Tests for the schema-aware URL predictor."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ml.feature_extractor import extract_url_features


def _load_predictor_module():
    module_path = Path(__file__).resolve().parents[1] / "app" / "ml" / "url_predictor.py"
    spec = importlib.util.spec_from_file_location("url_predictor", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


class _ToyModel:
    def __init__(self, bias: float):
        self.bias = bias

    def predict_proba(self, features):
        values = np.asarray(features, dtype=np.float32)
        scores = np.clip(values.mean(axis=1) * 0.2 + self.bias, 0.0, 1.0)
        return np.column_stack([1.0 - scores, scores])


def test_model_path_resolves_inside_repo():
    module = _load_predictor_module()
    assert str(module._MODEL_PATH).endswith(r"ml\url_model\model.pkl")


def test_schema_projection_covers_common_url_features():
    module = _load_predictor_module()
    features = extract_url_features("https://paypal-login-verify.example.com/path")
    runtime_lookup = module._build_runtime_lookup(features)

    expected = ["qty_dot_url", "length_url", "having_IPhaving_IP_Address", "shortining_service"]
    vector, coverage = module._project_features(expected, runtime_lookup)

    assert len(vector) == len(expected)
    assert coverage == 1.0
    assert vector[1] == features.url_length


def test_weighted_ensemble_prediction_runs_on_projected_features():
    module = _load_predictor_module()
    module._bundle = {
        "base_models": {
            "ds2": _ToyModel(0.15),
            "ds6": _ToyModel(0.25),
        },
        "feature_names": {
            "ds2": ["qty_dot_url", "length_url", "shortining_service"],
            "ds6": ["NumDots", "UrlLength", "NoHttps"],
        },
        "metrics": {
            "per_dataset": {
                "ds2": {"holdout": {"auc": 0.91}},
                "ds6": {"holdout": {"auc": 0.95}},
            }
        },
    }
    module._model_weights = module._compute_model_weights(module._bundle)

    result = module.predict_url("https://paypal-login-verify.example.com/path")

    assert result["model_used"] == "xgboost_weighted_ensemble"
    assert 0.0 <= result["probability"] <= 1.0
