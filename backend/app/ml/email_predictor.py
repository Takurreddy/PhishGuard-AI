"""
Email ML Model — DistilBERT fine-tuned for phishing email classification.
Falls back to keyword heuristics if model is unavailable.
"""
import logging
import os
import re
from pathlib import Path

logger = logging.getLogger(__name__)

_tokenizer = None
_model = None
_MODEL_PATH = Path(os.getenv("EMAIL_MODEL_PATH", "../ml/text_model/distilbert_model"))

URGENCY_WORDS = {
    "urgent", "immediately", "action required", "verify now", "suspended",
    "limited time", "expires", "click here", "confirm your", "unusual activity",
    "unauthorized", "locked", "disabled", "compromised",
}

FINANCIAL_WORDS = {
    "bank account", "credit card", "social security", "wire transfer",
    "bitcoin", "cryptocurrency", "payment", "invoice", "refund",
    "prize", "winner", "lottery", "inheritance", "million dollars",
}


def load_email_model() -> bool:
    """Load DistilBERT model. Returns True if successful."""
    global _tokenizer, _model
    if not _MODEL_PATH.exists():
        logger.warning("Email model not found at %s — using heuristic fallback", _MODEL_PATH)
        return False
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import torch

        _tokenizer = AutoTokenizer.from_pretrained(str(_MODEL_PATH))
        _model = AutoModelForSequenceClassification.from_pretrained(str(_MODEL_PATH))
        _model.eval()
        logger.info("Email DistilBERT model loaded from %s", _MODEL_PATH)
        return True
    except Exception as e:
        logger.error("Failed to load email model: %s", e)
        return False


def predict_email(text: str) -> dict:
    """
    Predict phishing probability for email text.

    Returns:
        {
            "probability": float,
            "model_used": str,
        }
    """
    if _model is not None and _tokenizer is not None:
        try:
            import torch

            inputs = _tokenizer(
                text[:512],
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            )
            with torch.no_grad():
                logits = _model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)
                # Assumes label 1 = phishing
                prob = float(probs[0][1])
            return {"probability": prob, "model_used": "distilbert"}
        except Exception as e:
            logger.error("DistilBERT prediction failed: %s", e)

    prob = _keyword_heuristic(text)
    return {"probability": prob, "model_used": "keyword_heuristic"}


def _keyword_heuristic(text: str) -> float:
    text_lower = text.lower()
    score = 0.0

    urgency_hits = sum(1 for w in URGENCY_WORDS if w in text_lower)
    financial_hits = sum(1 for w in FINANCIAL_WORDS if w in text_lower)

    score += min(urgency_hits * 0.08, 0.40)
    score += min(financial_hits * 0.08, 0.30)

    # URL count in email body
    url_count = len(re.findall(r"https?://\S+", text))
    score += min(url_count * 0.05, 0.20)

    # Suspicious patterns
    if re.search(r"dear\s+(customer|user|member|valued)", text_lower):
        score += 0.05
    if re.search(r"click\s+(here|below|this\s+link)", text_lower):
        score += 0.05

    return min(score, 1.0)


def get_model_status() -> dict:
    return {
        "name": "email_distilbert",
        "loaded": _model is not None,
        "path": str(_MODEL_PATH),
    }
