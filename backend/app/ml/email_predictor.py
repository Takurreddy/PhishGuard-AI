
"""
Hybrid Email Phishing Detector

Uses:
- URL ML model (XGBoost)
- Keyword heuristic

No DistilBERT model required.
"""

import logging
import re

from app.ml.url_predictor import predict_url

logger = logging.getLogger(__name__)

URGENCY_WORDS = {
    "urgent", "immediately", "action required", "verify now", "suspended",
    "limited time", "expires", "click here", "confirm your",
    "unusual activity", "unauthorized", "locked", "disabled",
    "compromised",
}

FINANCIAL_WORDS = {
    "bank account", "credit card", "social security", "wire transfer",
    "bitcoin", "cryptocurrency", "payment", "invoice",
    "refund", "prize", "winner", "lottery",
    "inheritance", "million dollars",
}


def load_email_model() -> bool:
    logger.info("Using Hybrid Email Detector")
    return True


def predict_email(text: str) -> dict:
    urls = re.findall(r"https?://[^\s]+", text)

    url_score = 0.0

    if urls:
        scores = []

        for url in urls:
            try:
                result = predict_url(url)
                scores.append(result["probability"])
            except Exception as e:
                logger.warning(f"URL prediction failed for {url}: {e}")
                continue

        if scores:
            url_score = max(scores)

    keyword_score = _keyword_heuristic(text)

    if urls:
        final_score = 0.7 * url_score + 0.3 * keyword_score
    else:
        final_score = keyword_score

    classification = "Phishing" if final_score >= 0.5 else "Legitimate"

    return {
        "probability": round(final_score, 4),
        "classification": classification,
        "model_used": "Hybrid Email Detector",
        "url_score": round(url_score, 4),
        "keyword_score": round(keyword_score, 4),
    }


def _keyword_heuristic(text: str) -> float:
    text = text.lower()

    urgency_hits = sum(word in text for word in URGENCY_WORDS)
    financial_hits = sum(word in text for word in FINANCIAL_WORDS)

    score = 0.0
    score += min(urgency_hits * 0.08, 0.40)
    score += min(financial_hits * 0.08, 0.30)

    url_count = len(re.findall(r"https?://\S+", text))
    score += min(url_count * 0.05, 0.20)

    if re.search(r"dear\s+(customer|user|member|valued)", text):
        score += 0.05

    if re.search(r"click\s+(here|below|this\s+link)", text):
        score += 0.05

    return min(score, 1.0)


def get_model_status():
    return {
        "name": "Hybrid Email Detector",
        "loaded": True,
        "path": None,
    }