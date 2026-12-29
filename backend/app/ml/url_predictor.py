"""
URL ML Model - schema-aware XGBoost ensemble predictor.
Loads the model bundle produced by train_unified.py.
Falls back to heuristic scoring if model is unavailable or the feature
projection coverage is too low.
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path

import joblib
import numpy as np

from app.ml.feature_extractor import URLFeatures, extract_url_features

logger = logging.getLogger(__name__)

_bundle = None
_model_weights: dict[str, float] = {}


def _resolve_model_path() -> Path:
    # Allow environment variable override
    env = os.getenv("URL_MODEL_PATH")
    if env:
        env_path = Path(env)
        if env_path.exists():
            return env_path
        print(f"WARNING: URL_MODEL_PATH is invalid: {env_path}")
    current = Path(__file__).resolve()

    # Candidate locations
    candidates = [
        current.parent.parent.parent / "ml" / "url_model" / "model.pkl",   # /app/ml/url_model/model.pkl
        current.parent.parent.parent.parent / "ml" / "url_model" / "model.pkl",
        Path("/app/ml/url_model/model.pkl"),
        Path("/app/backend/ml/url_model/model.pkl"),
        Path("/app/backend/app/ml/url_model/model.pkl"),
    ]

    for path in candidates:
        if path.exists():
            return path

    # fallback
    return candidates[0]


_MODEL_PATH = _resolve_model_path()

print("=" * 60)
print("FILE   :", Path(__file__).resolve())
print("MODEL  :", _MODEL_PATH)
print("ABS    :", _MODEL_PATH.resolve())
print("EXISTS :", _MODEL_PATH.exists())
print("ENV    :", os.getenv("URL_MODEL_PATH"))
print("=" * 60)

print("Searching for model.pkl...")

for root, _, files in os.walk("/app"):
    if "model.pkl" in files:
        print("FOUND:", os.path.join(root, "model.pkl"))

print("=" * 60)

def _load_json_model() -> dict | None:
    """Load the v2 runtime model from XGBoost JSON + metrics.json.

    The JSON artifact is the committed source of truth (text, diffable);
    model.pkl is only a local cache from training.
    """
    json_path = _MODEL_PATH.with_name("model.json")
    metrics_path = _MODEL_PATH.with_name("metrics.json")
    if not json_path.exists() or not metrics_path.exists():
        return None
    import json as _json

    from xgboost import XGBClassifier

    with open(metrics_path, encoding="utf-8") as f:
        metrics = _json.load(f)
    feature_names = metrics.get("feature_names") or URLFeatures.feature_names()
    model = XGBClassifier()
    model.load_model(str(json_path))
    return {
        "base_models": {"runtime": model},
        "meta_model": None,
        "feature_names": {"runtime": feature_names},
        "runtime_feature_names": feature_names,
        "metrics": metrics,
    }


def load_url_model() -> bool:
    """Load the model bundle from disk. Returns True if successful."""
    global _bundle, _model_weights
    try:
        json_bundle = _load_json_model()
    except Exception as exc:
        logger.error("Failed to load JSON URL model: %s", exc)
        json_bundle = None
    if json_bundle is not None:
        _bundle = json_bundle
        _model_weights = _compute_model_weights(_bundle)
        logger.info("URL model loaded from model.json (runtime v2)")
        return True
    if _MODEL_PATH.exists():
        try:
            _bundle = joblib.load(_MODEL_PATH)
            _model_weights = _compute_model_weights(_bundle)
            names = list(_bundle.get("base_models", {}).keys())
            logger.info("URL model bundle loaded: base_models=%s", names)
            return True
        except Exception as exc:
            logger.error("Failed to load URL model: %s", exc)
    else:
        logger.warning("URL model not found at %s - using heuristic fallback", _MODEL_PATH)
    _bundle = None
    _model_weights = {}
    return False


def predict_url(url: str) -> dict:
    """
    Predict phishing probability for a URL.

    Returns:
        {
            "probability": float,   # 0.0-1.0 phishing probability
            "features": URLFeatures,
            "model_used": str,
        }
    """
    features = extract_url_features(url)

    if _bundle is not None:
        try:
            prob, coverage = _predict_with_bundle(features)
            model_used = "xgboost_weighted_ensemble"
            if coverage < 0.15:
                raise ValueError("feature coverage too low for reliable inference")
            return {"probability": prob, "features": features, "model_used": model_used}
        except Exception as exc:
            logger.error("Ensemble prediction failed: %s", exc)

    prob = _heuristic_score(features)
    return {"probability": prob, "features": features, "model_used": "heuristic"}


def _predict_with_bundle(features: URLFeatures) -> tuple[float, float]:
    """
    Project URLFeatures into each trained model schema and combine the model
    outputs using holdout-quality weights.
    """
    base_models: dict = _bundle["base_models"]
    feature_names: dict = _bundle.get("feature_names", {})
    runtime_lookup = _build_runtime_lookup(features)

    weighted_sum = 0.0
    weight_total = 0.0
    covered_models = 0

    for model_name, model in base_models.items():
        expected_names = feature_names.get(model_name, [])
        vec, coverage = _project_features(expected_names, runtime_lookup)
        if coverage <= 0.0:
            continue

        probability = float(model.predict_proba(vec.reshape(1, -1))[0][1])
        model_weight = _model_weights.get(model_name, 1.0) * max(coverage, 0.1)
        weighted_sum += probability * model_weight
        weight_total += model_weight
        covered_models += 1

    if weight_total <= 0.0 or covered_models == 0:
        raise ValueError("no base model could be projected from the current URL schema")

    return weighted_sum / weight_total, covered_models / max(len(base_models), 1)


def _compute_model_weights(bundle: dict) -> dict[str, float]:
    """Build normalized model weights from holdout metrics."""
    base_models = bundle.get("base_models", {})
    per_dataset = bundle.get("metrics", {}).get("per_dataset", {})
    raw_weights: dict[str, float] = {}

    for model_name in base_models:
        holdout = per_dataset.get(model_name, {}).get("holdout", {})
        score = holdout.get("auc")
        if score is None or not isinstance(score, (int, float)) or not math.isfinite(score):
            score = holdout.get("accuracy", 0.5)
        raw_weights[model_name] = max(float(score), 0.01)

    total = sum(raw_weights.values())
    if total <= 0:
        count = max(len(raw_weights), 1)
        return {name: 1.0 / count for name in raw_weights}
    return {name: weight / total for name, weight in raw_weights.items()}


def _build_runtime_lookup(features: URLFeatures) -> dict[str, float]:
    """Create a normalized lookup table for runtime URL features."""
    lookup = { _normalize(name): float(value) for name, value in features.__dict__.items() }

    url_letters = float(round(features.url_length * features.letter_ratio))
    url_digits = float(features.digit_count)
    obfuscation_ratio = float(features.special_char_count / max(features.url_length, 1))

    lookup.update(
        {
            "urllength": float(features.url_length),
            "lengthurl": float(features.url_length),
            "domainlength": float(features.domain_length),
            "lengthhostname": float(features.domain_length),
            "hostnamelength": float(features.domain_length),
            "pathlength": float(features.path_length),
            "querylength": float(features.query_length),
            "fragmentlength": float(features.fragment_length),
            "subdomainlength": float(features.subdomain_length),
            "subdomaincount": float(features.subdomain_count),
            "subdomaindepth": float(features.subdomain_depth),
            "pathdepth": float(features.path_depth),
            "pathlevel": float(features.path_depth),
            "subdomainlevel": float(features.subdomain_depth),
            "dotcount": float(features.dot_count),
            "slashcount": float(features.slash_count),
            "digitcount": url_digits,
            "lettercount": url_letters,
            "hyphencount": float(features.hyphen_count),
            "dashcount": float(features.hyphen_count),
            "underscorecount": float(features.underscore_count),
            "atcount": float(features.at_count),
            "questioncount": float(features.question_count),
            "ampersandcount": float(features.ampersand_count),
            "equalcount": float(features.equal_count),
            "percentcount": float(features.percent_count),
            "hashcount": float(features.hash_count),
            "tildecount": float(features.tilde_count),
            "specialcharcount": float(features.special_char_count),
            "hashttps": float(features.has_https),
            "sslfinalstate": float(features.has_https),
            "httpstoken": float(features.has_https),
            "nohttps": float(1 - features.has_https),
            "hasipaddress": float(features.has_ip_address),
            "ipaddress": float(features.has_ip_address),
            "isdomainip": float(features.has_ip_address),
            "hasport": float(features.has_port),
            "port": float(features.has_port),
            "portnumber": float(features.port_number),
            "hasmultiplsubdomains": float(features.has_multiple_subdomains),
            "hassuspicioustld": float(features.has_suspicious_tld),
            "tldlength": float(features.tld_length),
            "phishingkeywordcount": float(features.phishing_keyword_count),
            "hasloginkeyword": float(features.has_login_keyword),
            "hasverifykeyword": float(features.has_verify_keyword),
            "hassecurekeyword": float(features.has_secure_keyword),
            "hasbankkeyword": float(features.has_bank_keyword),
            "hascryptokeyword": float(features.has_crypto_keyword),
            "hasbrandkeyword": float(features.has_brand_keyword),
            "urlentropy": float(features.url_entropy),
            "domainentropy": float(features.domain_entropy),
            "pathentropy": float(features.path_entropy),
            "hasdoubleslashredirect": float(features.has_double_slash_redirect),
            "hasatsymbol": float(features.has_at_symbol),
            "prefixsuffixhyphen": float(features.prefix_suffix_hyphen),
            "hasencodedchars": float(features.has_encoded_chars),
            "hashexchars": float(features.has_hex_chars),
            "digitratio": float(features.digit_ratio),
            "letterratio": float(features.letter_ratio),
            "isshortened": float(features.is_shortened),
            "hasmultiplesubdomains": float(features.has_multiple_subdomains),
            "haslongsubdomain": float(features.has_long_subdomain),
            "hasnumericdomain": float(features.has_numeric_domain),
            "hasconsecutivehyphens": float(features.has_consecutive_hyphens),
            "hasmisleadingdomain": float(features.has_misleading_domain),
            "nooflettersinurl": url_letters,
            "letterratioinurl": float(features.letter_ratio),
            "noofdegitsinurl": url_digits,
            "degitratioinurl": float(features.digit_ratio),
            "noofsubdomain": float(features.subdomain_count),
            "shortinineservice": float(features.is_shortened),
            "shortiningservice": float(features.is_shortened),
            "ranking": 0.0,
            "mldres": float(features.has_misleading_domain),
            "mldpsres": 0.0,
            "cardrem": 0.0,
            "ratioremm": 0.0,
            "jaccardrr": 0.0,
            "jaccardra": 0.0,
            "jaccardar": 0.0,
            "jaccardaa": 0.0,
            "jaccardarrd": 0.0,
            "jaccardarrem": 0.0,
            "urlsimilarityindex": 0.0,
            "urlcharprob": 0.0,
            "hasobfuscation": float(features.has_encoded_chars or features.has_consecutive_hyphens),
            "noofobfuscatedchar": float(features.special_char_count),
            "obfuscationratio": obfuscation_ratio,
            "randomstring": float(features.domain_entropy > 3.5 or features.path_entropy > 3.5),
        }
    )

    return lookup


def _project_features(expected_names: list[str], runtime_lookup: dict[str, float]) -> tuple[np.ndarray, float]:
    """Project runtime features into a model-specific vector."""
    if not expected_names:
        return np.zeros(1, dtype=np.float32), 0.0

    values: list[float] = []
    matched = 0
    for name in expected_names:
        value, found = _feature_value_for_name(name, runtime_lookup)
        values.append(value)
        if found:
            matched += 1

    return np.array(values, dtype=np.float32), matched / len(expected_names)


def _feature_value_for_name(name: str, runtime_lookup: dict[str, float]) -> tuple[float, bool]:
    key = _normalize(name)
    if not key:
        return 0.0, False

    if key in runtime_lookup:
        return float(runtime_lookup[key]), True

    if ("url" in key and "length" in key) or key in {"urllength", "lengthurl"}:
        return runtime_lookup.get("urllength", 0.0), True
    if ("host" in key or "domain" in key) and "length" in key:
        return runtime_lookup.get("domainlength", 0.0), True
    if "subdomain" in key and ("count" in key or "level" in key or "depth" in key):
        return runtime_lookup.get("subdomaincount", 0.0), True
    if "path" in key and ("depth" in key or "level" in key or "length" in key):
        if "length" in key:
            return runtime_lookup.get("pathlength", 0.0), True
        return runtime_lookup.get("pathdepth", 0.0), True

    if "dot" in key:
        return runtime_lookup.get("dotcount", 0.0), True
    if "slash" in key:
        return runtime_lookup.get("slashcount", 0.0), True
    if "hyphen" in key or "dash" in key:
        return runtime_lookup.get("hyphencount", 0.0), True
    if "underscore" in key:
        return runtime_lookup.get("underscorecount", 0.0), True
    if "at" in key or "symbol" in key:
        return runtime_lookup.get("atcount", 0.0), True
    if "question" in key or key.endswith("qm"):
        return runtime_lookup.get("questioncount", 0.0), True
    if "and" in key or "ampersand" in key:
        return runtime_lookup.get("ampersandcount", 0.0), True
    if "equal" in key or key.endswith("eq"):
        return runtime_lookup.get("equalcount", 0.0), True
    if "percent" in key:
        return runtime_lookup.get("percentcount", 0.0), True
    if "hash" in key or "number" in key:
        return runtime_lookup.get("hashcount", 0.0), True
    if "tilde" in key:
        return runtime_lookup.get("tildecount", 0.0), True
    if "special" in key or "obfusc" in key:
        return runtime_lookup.get("specialcharcount", 0.0), True

    if "https" in key or "ssl" in key:
        return runtime_lookup.get("hashttps", 0.0), True
    if "ip" in key or "address" in key:
        return runtime_lookup.get("hasipaddress", 0.0), True
    if "port" in key:
        if "number" in key:
            return runtime_lookup.get("portnumber", 0.0), True
        return runtime_lookup.get("hasport", 0.0), True

    if "login" in key:
        return runtime_lookup.get("hasloginkeyword", 0.0), True
    if "verify" in key or "confirm" in key:
        return runtime_lookup.get("hasverifykeyword", 0.0), True
    if "secure" in key or "security" in key:
        return runtime_lookup.get("hassecurekeyword", 0.0), True
    if "bank" in key:
        return runtime_lookup.get("hasbankkeyword", 0.0), True
    if "crypto" in key or "wallet" in key:
        return runtime_lookup.get("hascryptokeyword", 0.0), True
    if "brand" in key:
        return runtime_lookup.get("hasbrandkeyword", 0.0), True

    if "entropy" in key:
        if "path" in key:
            return runtime_lookup.get("pathentropy", 0.0), True
        if "domain" in key:
            return runtime_lookup.get("domainentropy", 0.0), True
        return runtime_lookup.get("urlentropy", 0.0), True
    if "ratio" in key:
        if "digit" in key or "degit" in key or "numeric" in key:
            return runtime_lookup.get("digitratio", 0.0), True
        if "letter" in key:
            return runtime_lookup.get("letterratio", 0.0), True
        if "obfusc" in key:
            return runtime_lookup.get("obfuscationratio", 0.0), True

    if "short" in key:
        return runtime_lookup.get("isshortened", 0.0), True
    if "multiple" in key or "multi" in key:
        return runtime_lookup.get("hasmultiplesubdomains", 0.0), True
    if "longsubdomain" in key:
        return runtime_lookup.get("haslongsubdomain", 0.0), True
    if "numericdomain" in key:
        return runtime_lookup.get("hasnumericdomain", 0.0), True
    if "consecutive" in key and "hyphen" in key:
        return runtime_lookup.get("hasconsecutivehyphens", 0.0), True
    if "misleading" in key or "domaininsubdomains" in key or "domaininpaths" in key:
        return runtime_lookup.get("hasmisleadingdomain", 0.0), True

    if key in {"ranking", "randomstring", "urlsimilarityindex", "urlcharprob", "cardrem"}:
        return runtime_lookup.get(key, 0.0), True
    if key.startswith("jaccard"):
        return runtime_lookup.get(key, 0.0), True

    return 0.0, False


def _normalize(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def _heuristic_score(f: URLFeatures) -> float:
    """Simple weighted heuristic when ML model is unavailable."""
    score = 0.0
    score += 0.15 * (1 - f.has_https)
    score += 0.20 * f.has_ip_address
    score += 0.10 * min(f.phishing_keyword_count / 3, 1.0)
    score += 0.10 * f.has_suspicious_tld
    score += 0.08 * f.has_misleading_domain
    score += 0.07 * f.has_multiple_subdomains
    score += 0.05 * min(f.url_length / 200, 1.0)
    score += 0.05 * f.has_at_symbol
    score += 0.05 * f.has_encoded_chars
    score += 0.05 * f.is_shortened
    score += 0.05 * f.has_brand_keyword
    score += 0.05 * f.has_long_subdomain
    return min(score, 1.0)


def get_model_status() -> dict:
    metrics = {}
    if _bundle and "metrics" in _bundle:
        metrics = _bundle["metrics"].get("ensemble", {})
    return {
        "name": "url_xgboost_ensemble",
        "loaded": _bundle is not None,
        "path": str(_MODEL_PATH),
        "metrics": metrics,
        "weights": _model_weights,
    }
