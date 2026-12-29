"""
URL Feature Extractor — extracts 81 numerical features from a URL.
Used as input to the XGBoost classifier.
"""
import ipaddress
import math
import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

from app.utils.url_parsing import URL_EXTRACTOR, normalize_url_input

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PHISHING_KEYWORDS = {
    "login", "verify", "update", "secure", "password", "wallet",
    "crypto", "bank", "free", "reward", "account", "confirm",
    "signin", "security", "alert", "urgent", "suspended", "limited",
    "paypal", "amazon", "apple", "microsoft", "google", "netflix",
    "ebay", "chase", "wellsfargo", "citibank",
}

SUSPICIOUS_TLDS = {
    ".xyz", ".tk", ".ml", ".ga", ".cf", ".gq", ".pw",
    ".top", ".click", ".link", ".online", ".site", ".info",
}

# ---------------------------------------------------------------------------
# Feature dataclass
# ---------------------------------------------------------------------------

@dataclass
class URLFeatures:
    # Basic length features
    url_length: int = 0
    domain_length: int = 0
    path_length: int = 0
    query_length: int = 0
    fragment_length: int = 0
    subdomain_length: int = 0

    # Character count features
    dot_count: int = 0
    slash_count: int = 0
    digit_count: int = 0
    hyphen_count: int = 0
    underscore_count: int = 0
    at_count: int = 0
    question_count: int = 0
    ampersand_count: int = 0
    equal_count: int = 0
    percent_count: int = 0
    hash_count: int = 0
    tilde_count: int = 0
    special_char_count: int = 0

    # Security features
    has_https: int = 0
    has_ip_address: int = 0
    has_port: int = 0
    port_number: int = 0

    # Domain features
    subdomain_count: int = 0
    has_suspicious_tld: int = 0
    tld_length: int = 0

    # Keyword features
    phishing_keyword_count: int = 0
    has_login_keyword: int = 0
    has_verify_keyword: int = 0
    has_secure_keyword: int = 0
    has_bank_keyword: int = 0
    has_crypto_keyword: int = 0
    has_brand_keyword: int = 0

    # Entropy
    url_entropy: float = 0.0
    domain_entropy: float = 0.0
    path_entropy: float = 0.0

    # Structural features
    has_double_slash_redirect: int = 0
    has_at_symbol: int = 0
    prefix_suffix_hyphen: int = 0
    subdomain_depth: int = 0
    path_depth: int = 0
    has_encoded_chars: int = 0
    has_hex_chars: int = 0
    digit_ratio: float = 0.0
    letter_ratio: float = 0.0

    # URL shortener
    is_shortened: int = 0

    # Suspicious patterns
    has_multiple_subdomains: int = 0
    has_long_subdomain: int = 0
    has_numeric_domain: int = 0
    has_consecutive_hyphens: int = 0
    has_misleading_domain: int = 0

    # Extended lexical features (v2)
    vowel_ratio: float = 0.0
    domain_vowel_ratio: float = 0.0
    uppercase_ratio: float = 0.0
    max_digit_run: int = 0
    max_letter_run: int = 0
    max_repeated_char_run: int = 0
    token_count: int = 0
    longest_token_length: int = 0
    avg_token_length: float = 0.0
    query_param_count: int = 0
    has_query: int = 0
    domain_digit_count: int = 0
    domain_digit_ratio: float = 0.0
    subdomain_digit_count: int = 0
    path_digit_ratio: float = 0.0
    has_punycode: int = 0
    has_www: int = 0
    has_common_tld: int = 0
    has_executable_extension: int = 0
    has_php_extension: int = 0
    keyword_in_domain: int = 0
    keyword_in_path: int = 0
    brand_in_path: int = 0
    brand_in_subdomain: int = 0
    host_token_count: int = 0
    path_token_count: int = 0
    dot_in_path_count: int = 0
    underscore_in_path_count: int = 0
    hyphen_in_domain_count: int = 0
    scheme_is_http: int = 0

    def to_list(self) -> list[float]:
        return [float(v) for v in self.__dict__.values()]

    @classmethod
    def feature_names(cls) -> list[str]:
        return list(cls.__dataclass_fields__.keys())


# ---------------------------------------------------------------------------
# URL shortener domains
# ---------------------------------------------------------------------------

URL_SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly",
    "short.link", "buff.ly", "rebrand.ly", "cutt.ly", "is.gd",
}


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    freq = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in freq.values())


def _is_ip_address(hostname: str) -> bool:
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


def _count_special_chars(text: str) -> int:
    return sum(1 for ch in text if not ch.isalnum() and ch not in "-._~/")


# ---------------------------------------------------------------------------
# Main extractor
# ---------------------------------------------------------------------------

def extract_url_features(url: str) -> URLFeatures:
    """Extract all numerical features from a URL string."""
    features = URLFeatures()
    normalized_url = normalize_url_input(url)
    parsed = urlparse(normalized_url)
    ext = URL_EXTRACTOR(normalized_url)

    full_url = normalized_url
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path
    query = parsed.query or ""
    fragment = parsed.fragment or ""
    hostname = parsed.hostname or ""
    domain = ext.domain.lower()
    suffix = ext.suffix.lower()
    subdomain = ext.subdomain.lower()

    # --- Basic lengths ---
    features.url_length = len(full_url)
    features.domain_length = len(hostname)
    features.path_length = len(path)
    features.query_length = len(query)
    features.fragment_length = len(fragment)
    features.subdomain_length = len(subdomain)

    # --- Character counts ---
    features.dot_count = full_url.count(".")
    features.slash_count = full_url.count("/")
    features.digit_count = sum(c.isdigit() for c in full_url)
    features.hyphen_count = full_url.count("-")
    features.underscore_count = full_url.count("_")
    features.at_count = full_url.count("@")
    features.question_count = full_url.count("?")
    features.ampersand_count = full_url.count("&")
    features.equal_count = full_url.count("=")
    features.percent_count = full_url.count("%")
    features.hash_count = full_url.count("#")
    features.tilde_count = full_url.count("~")
    features.special_char_count = _count_special_chars(full_url)

    # --- Security ---
    features.has_https = 1 if scheme == "https" else 0
    features.has_ip_address = 1 if _is_ip_address(hostname) else 0
    try:
        parsed_port = parsed.port
    except ValueError:
        parsed_port = None
    features.has_port = 1 if parsed_port else 0
    features.port_number = parsed_port or 0

    # --- Domain ---
    subdomains = [s for s in subdomain.split(".") if s] if subdomain else []
    features.subdomain_count = len(subdomains)
    features.has_suspicious_tld = 1 if f".{suffix}" in SUSPICIOUS_TLDS else 0
    features.tld_length = len(suffix)

    # --- Keywords ---
    url_lower = full_url.lower()
    matched_keywords = [kw for kw in PHISHING_KEYWORDS if kw in url_lower]
    features.phishing_keyword_count = len(matched_keywords)
    features.has_login_keyword = 1 if "login" in url_lower or "signin" in url_lower else 0
    features.has_verify_keyword = 1 if "verify" in url_lower or "confirm" in url_lower else 0
    features.has_secure_keyword = 1 if "secure" in url_lower or "security" in url_lower else 0
    features.has_bank_keyword = 1 if "bank" in url_lower else 0
    features.has_crypto_keyword = 1 if any(k in url_lower for k in ("crypto", "wallet", "bitcoin", "eth")) else 0
    brand_keywords = {"paypal", "amazon", "apple", "microsoft", "google", "netflix", "ebay"}
    features.has_brand_keyword = 1 if any(b in url_lower for b in brand_keywords) else 0

    # --- Entropy ---
    features.url_entropy = _shannon_entropy(full_url)
    features.domain_entropy = _shannon_entropy(hostname)
    features.path_entropy = _shannon_entropy(path)

    # --- Structural ---
    features.has_double_slash_redirect = 1 if "//" in path else 0
    features.has_at_symbol = 1 if "@" in netloc else 0
    features.prefix_suffix_hyphen = 1 if "-" in domain else 0
    features.subdomain_depth = len(subdomains)
    features.path_depth = len([p for p in path.split("/") if p])
    features.has_encoded_chars = 1 if "%" in full_url else 0
    features.has_hex_chars = 1 if re.search(r"%[0-9a-fA-F]{2}", full_url) else 0

    url_len = len(full_url) or 1
    features.digit_ratio = features.digit_count / url_len
    features.letter_ratio = sum(c.isalpha() for c in full_url) / url_len

    # --- URL shortener ---
    registered = f"{domain}.{suffix}"
    features.is_shortened = 1 if registered in URL_SHORTENERS else 0

    # --- Suspicious patterns ---
    features.has_multiple_subdomains = 1 if len(subdomains) > 2 else 0
    features.has_long_subdomain = 1 if len(subdomain) > 20 else 0
    features.has_numeric_domain = 1 if domain.isdigit() else 0
    features.has_consecutive_hyphens = 1 if "--" in full_url else 0

    # Misleading: brand name in subdomain but different registered domain
    features.has_misleading_domain = 1 if (
        any(b in subdomain for b in brand_keywords) and
        not any(b == domain for b in brand_keywords)
    ) else 0

    # --- Extended lexical features (v2) ---
    vowels = set("aeiou")
    letters = [c for c in url_lower if c.isalpha()]
    features.vowel_ratio = (
        sum(c in vowels for c in letters) / len(letters) if letters else 0.0
    )
    domain_letters = [c for c in domain if c.isalpha()]
    features.domain_vowel_ratio = (
        sum(c in vowels for c in domain_letters) / len(domain_letters)
        if domain_letters else 0.0
    )
    features.uppercase_ratio = (
        sum(c.isupper() for c in full_url) / url_len
    )

    def _max_run(pattern: str, text: str) -> int:
        runs = re.findall(pattern, text)
        return max((len(r) for r in runs), default=0)

    features.max_digit_run = _max_run(r"\d+", full_url)
    features.max_letter_run = _max_run(r"[A-Za-z]+", full_url)
    features.max_repeated_char_run = max(
        (len(m.group(0)) for m in re.finditer(r"(.)\1*", full_url)), default=0
    )

    tokens = [t for t in re.split(r"[^A-Za-z0-9]+", full_url) if t]
    features.token_count = len(tokens)
    features.longest_token_length = max((len(t) for t in tokens), default=0)
    features.avg_token_length = (
        sum(len(t) for t in tokens) / len(tokens) if tokens else 0.0
    )

    features.has_query = 1 if query else 0
    features.query_param_count = len(query.split("&")) if query else 0
    features.domain_digit_count = sum(c.isdigit() for c in domain)
    features.domain_digit_ratio = (
        features.domain_digit_count / len(domain) if domain else 0.0
    )
    features.subdomain_digit_count = sum(c.isdigit() for c in subdomain)
    features.path_digit_ratio = (
        sum(c.isdigit() for c in path) / len(path) if path else 0.0
    )
    features.has_punycode = 1 if "xn--" in hostname else 0
    features.has_www = 1 if subdomain == "www" or subdomain.startswith("www.") else 0
    features.has_common_tld = 1 if suffix in {
        "com", "org", "net", "edu", "gov", "io", "co", "in", "uk", "de",
    } else 0
    path_lower = path.lower()
    features.has_executable_extension = 1 if re.search(
        r"\.(exe|zip|rar|msi|dmg|apk|scr|bat|jar)(/|$|\?)", path_lower
    ) else 0
    features.has_php_extension = 1 if ".php" in path_lower else 0
    features.keyword_in_domain = 1 if any(
        kw in domain for kw in PHISHING_KEYWORDS
    ) else 0
    features.keyword_in_path = 1 if any(
        kw in path_lower for kw in PHISHING_KEYWORDS
    ) else 0
    features.brand_in_path = 1 if any(b in path_lower for b in brand_keywords) else 0
    features.brand_in_subdomain = 1 if any(
        b in subdomain for b in brand_keywords
    ) else 0
    features.host_token_count = len([t for t in hostname.split(".") if t])
    features.path_token_count = len(
        [t for t in re.split(r"[^A-Za-z0-9]+", path) if t]
    )
    features.dot_in_path_count = path.count(".")
    features.underscore_in_path_count = path.count("_")
    features.hyphen_in_domain_count = domain.count("-")
    features.scheme_is_http = 1 if scheme == "http" else 0

    return features
