"""URL preprocessing, character encoding, engineered features and human-readable signals."""
import re
import math
from urllib.parse import urlparse
from collections import Counter

MAX_LEN = 200
CHARS = "abcdefghijklmnopqrstuvwxyz0123456789-._~:/?#[]@!$&'()*+,;=%"
CHAR_IDX = {c: i + 2 for i, c in enumerate(CHARS)}  # 0 = padding, 1 = unknown
VOCAB_SIZE = len(CHARS) + 2

KEYWORDS = ["login", "signin", "verify", "account", "update", "secure", "bank",
            "password", "confirm", "wallet", "billing", "support", "paypal", "free"]

FEATURE_NAMES = [
    "url_length", "hostname_length", "path_length", "query_length", "num_digits",
    "num_subdomains", "num_path_segments", "num_dots", "num_hyphens", "has_at",
    "has_encoding", "is_https", "has_ip_host", "num_special_chars", "entropy",
    "keyword_count", "digit_ratio", "tld_length",
]
N_FEATS = len(FEATURE_NAMES)


def normalize(url: str) -> str:
    url = (url or "").strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", url):
        url = "http://" + url
    return url


def encode_chars(url: str):
    ids = [CHAR_IDX.get(c, 1) for c in url.lower()[:MAX_LEN]]
    return ids + [0] * (MAX_LEN - len(ids))


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def _parts(url: str):
    p = urlparse(url)
    host = p.hostname or ""
    return p, host


def extract_features(url: str):
    url = normalize(url)
    p, host = _parts(url)
    labels = host.split(".") if host else []
    digits = sum(ch.isdigit() for ch in url)
    low = url.lower()
    return [
        len(url), len(host), len(p.path), len(p.query), digits,
        max(len(labels) - 2, 0),
        len([s for s in p.path.split("/") if s]),
        url.count("."), url.count("-"),
        int("@" in url),
        int("%" in url),
        int(p.scheme == "https"),
        int(bool(re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host))),
        len(re.findall(r"[^a-zA-Z0-9]", url)),
        _entropy(url),
        sum(k in low for k in KEYWORDS),
        digits / max(len(url), 1),
        len(labels[-1]) if labels else 0,
    ]


def get_signals(url: str):
    """Human-readable detection signals (rule-based explanation layer)."""
    url = normalize(url)
    p, host = _parts(url)
    f = dict(zip(FEATURE_NAMES, extract_features(url)))
    out = []
    if f["has_ip_host"]:
        out.append("Uses an IP address instead of a domain name")
    if f["has_at"]:
        out.append("Contains '@' which can hide the real destination")
    if f["has_encoding"]:
        out.append("Contains URL-encoded characters (possible obfuscation)")
    if not f["is_https"]:
        out.append("Does not use HTTPS")
    if f["num_subdomains"] >= 3:
        out.append(f"Many subdomains ({int(f['num_subdomains'])})")
    if f["url_length"] > 75:
        out.append(f"Unusually long URL ({int(f['url_length'])} characters)")
    if f["num_hyphens"] >= 3:
        out.append("Many hyphens in the URL")
    if f["digit_ratio"] > 0.25:
        out.append("High proportion of digits")
    if host.startswith("xn--") or "xn--" in host:
        out.append("Punycode domain (possible look-alike characters)")
    kws = [k for k in KEYWORDS if k in url.lower()]
    if kws:
        out.append("Security-sensitive keyword detected: " + ", ".join(kws[:4]))
    if f["entropy"] > 4.6:
        out.append("High character randomness")
    return out


def heuristic_score(url: str) -> float:
    """Fallback score used only when no trained model is found (demo mode)."""
    f = dict(zip(FEATURE_NAMES, extract_features(url)))
    z = -2.6
    z += 1.8 * f["has_ip_host"] + 1.5 * f["has_at"] + 0.8 * f["has_encoding"]
    z += 0.7 * (1 - f["is_https"]) + 0.5 * min(f["num_subdomains"], 4)
    z += 0.02 * max(f["url_length"] - 50, 0) + 0.45 * min(f["keyword_count"], 4)
    z += 0.25 * min(f["num_hyphens"], 5) + 2.0 * f["digit_ratio"]
    return 1 / (1 + math.exp(-z))
