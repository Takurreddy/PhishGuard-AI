"""Stress tests for URL feature extraction and model prediction."""

from __future__ import annotations

import pytest

from app.ml.url_predictor import predict_url


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com",
        "https://bit.ly/a",
        "http://192.0.2.10/login?verify=1",
        "https://例え.テスト/ログイン",
        "https://" + "a" * 240 + ".example/path",
        "http://bad:99999/path",
        "not a url",
        "",
    ],
)
def test_prediction_handles_stress_urls(url: str):
    result = predict_url(url)

    assert 0.0 <= result["probability"] <= 1.0
    assert result["model_used"] in {"heuristic", "xgboost_weighted_ensemble"}
    assert result["features"] is not None

