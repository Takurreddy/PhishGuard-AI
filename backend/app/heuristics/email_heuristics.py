"""
Heuristic checks for email content analysis.
"""
import re
import logging
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

URGENCY_PATTERNS = [
    r"\burgent\b", r"\bimmediately\b", r"\baction required\b",
    r"\bverify now\b", r"\baccount suspended\b", r"\blimited time\b",
    r"\bexpires?\b", r"\bunusual activity\b", r"\bunauthorized\b",
    r"\baccount locked\b", r"\bdisabled\b", r"\bcompromised\b",
]

FINANCIAL_PATTERNS = [
    r"\bbank account\b", r"\bcredit card\b", r"\bsocial security\b",
    r"\bwire transfer\b", r"\bbitcoin\b", r"\bcryptocurrency\b",
    r"\binvoice\b", r"\brefund\b", r"\bprize\b", r"\blottery\b",
    r"\binheritance\b", r"\bmillion dollars?\b",
]


def run_email_heuristics(text: str, subject: str = "", sender: str = "") -> dict:
    """
    Run heuristic checks on email content.

    Returns:
        {
            "score": float,
            "reasons": list[str],
        }
    """
    reasons: list[str] = []
    score = 0.0

    clean_text = _strip_html(text)
    text_lower = clean_text.lower()

    # --- Urgency language ---
    urgency_hits = [p for p in URGENCY_PATTERNS if re.search(p, text_lower)]
    if urgency_hits:
        reasons.append(f"Urgency language detected ({len(urgency_hits)} patterns)")
        score += min(len(urgency_hits) * 0.06, 0.25)

    # --- Financial language ---
    financial_hits = [p for p in FINANCIAL_PATTERNS if re.search(p, text_lower)]
    if financial_hits:
        reasons.append(f"Financial/sensitive language detected ({len(financial_hits)} patterns)")
        score += min(len(financial_hits) * 0.06, 0.20)

    # --- URLs in body ---
    urls = re.findall(r"https?://\S+", text)
    if len(urls) > 3:
        reasons.append(f"Multiple URLs in email body ({len(urls)} links)")
        score += min(len(urls) * 0.03, 0.15)

    # --- Suspicious URL patterns ---
    suspicious_urls = [u for u in urls if _is_suspicious_url(u)]
    if suspicious_urls:
        reasons.append(f"Suspicious URLs found in email ({len(suspicious_urls)})")
        score += min(len(suspicious_urls) * 0.08, 0.20)

    # --- Generic greeting ---
    if re.search(r"dear\s+(customer|user|member|valued|sir|madam)", text_lower):
        reasons.append("Generic greeting (not personalized)")
        score += 0.05

    # --- Click here patterns ---
    if re.search(r"click\s+(here|below|this\s+link|the\s+link)", text_lower):
        reasons.append("'Click here' call-to-action detected")
        score += 0.05

    # --- Reply-To mismatch ---
    if sender and subject:
        reply_to_mismatch = _check_reply_to_mismatch(text, sender)
        if reply_to_mismatch:
            reasons.append("Reply-To address differs from sender (possible spoofing)")
            score += 0.15

    # --- HTML tricks ---
    if "<html" in text.lower() or "<body" in text.lower():
        hidden_links = _check_hidden_links(text)
        if hidden_links:
            reasons.append("Hidden or misleading links detected in HTML")
            score += 0.15

    # --- Base64 encoded content ---
    if re.search(r"[A-Za-z0-9+/]{50,}={0,2}", text):
        reasons.append("Base64-encoded content detected")
        score += 0.05

    # --- Subject line analysis ---
    if subject:
        subject_lower = subject.lower()
        if any(re.search(p, subject_lower) for p in URGENCY_PATTERNS):
            reasons.append("Urgency language in subject line")
            score += 0.08
        if re.search(r"re:|fwd:", subject_lower) and not sender:
            reasons.append("Forwarded/reply subject without clear sender")
            score += 0.05

    return {"score": min(score, 1.0), "reasons": reasons}


def _strip_html(html: str) -> str:
    try:
        soup = BeautifulSoup(html, "lxml")
        return soup.get_text(separator=" ")
    except Exception:
        return re.sub(r"<[^>]+>", " ", html)


def _is_suspicious_url(url: str) -> bool:
    suspicious_tlds = {".xyz", ".tk", ".ml", ".ga", ".cf", ".gq", ".pw"}
    return any(url.lower().endswith(tld) or f"{tld}/" in url.lower() for tld in suspicious_tlds)


def _check_reply_to_mismatch(text: str, sender: str) -> bool:
    reply_to_match = re.search(r"reply-to:\s*([^\s<>]+@[^\s<>]+)", text, re.IGNORECASE)
    if reply_to_match:
        reply_to = reply_to_match.group(1).lower()
        sender_domain = sender.split("@")[-1].lower() if "@" in sender else ""
        reply_domain = reply_to.split("@")[-1].lower() if "@" in reply_to else ""
        return sender_domain != reply_domain
    return False


def _check_hidden_links(html: str) -> bool:
    try:
        soup = BeautifulSoup(html, "lxml")
        for a in soup.find_all("a", href=True):
            href = a["href"]
            visible_text = a.get_text().strip()
            # Link text looks like a URL but href is different
            if re.match(r"https?://", visible_text) and visible_text != href:
                return True
            # Zero-size or hidden elements
            style = a.get("style", "")
            if "display:none" in style.replace(" ", "") or "font-size:0" in style.replace(" ", ""):
                return True
    except Exception:
        pass
    return False
