from __future__ import annotations

from email.utils import parseaddr
import re
from typing import Any
from urllib.parse import urlparse

import numpy as np

URGENCY_PHRASES = (
    "urgent",
    "immediately",
    "verify your account",
    "suspended",
    "account locked",
    "confirm your identity",
    "click below",
    "click here",
    "limited time",
    "act now",
    "winner",
    "congratulations",
    "free money",
    "claim your",
    "wire transfer",
    "bank account",
    "social security",
    "password",
    "reset your",
    "invoice attached",
    "unsubscribe",
)

SHORTENER_DOMAINS = frozenset({
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "rebrand.ly",
    "tiny.cc",
})

IP_URL_RE = re.compile(r"https?://\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?(?:/|$)", re.IGNORECASE)
URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"'\)\]]+", re.IGNORECASE)
CURRENCY_RE = re.compile(r"[$€£¥]")

FEATURE_NAMES = [
    "char_count",
    "word_count",
    "subject_len",
    "uppercase_ratio",
    "digit_ratio",
    "exclamation_count",
    "currency_count",
    "url_count",
    "has_ip_url",
    "has_shortener_url",
    "has_at_in_url",
    "has_html",
    "anchor_mismatches",
    "urgency_hits",
]


def extract_urls(text: str) -> list[str]:
    """Extract unique URLs from raw text while preserving order."""
    return list(dict.fromkeys(URL_RE.findall(text or "")))


def _url_domain(url: str) -> str:
    candidate = url if url.lower().startswith(("http://", "https://")) else f"http://{url}"
    return urlparse(candidate).netloc.split("@")[-1].split(":")[0].lower().lstrip("www.")


def _extract_email_domain(header_value: str) -> str:
    _, addr = parseaddr(header_value or "")
    if "@" not in addr:
        return ""
    return addr.split("@")[-1].strip().lower()


def count_urgency_hits(text: str) -> int:
    lowered = (text or "").lower()
    return sum(1 for phrase in URGENCY_PHRASES if phrase in lowered)


def compute_structural_row(
    subject: str,
    body: str,
    has_html: int = 0,
    url_count: int | None = None,
    urls_str: str = "",
    anchor_mismatches: int = 0,
) -> list[float]:
    """Compute numeric structural/content features for a single email."""
    subj = subject or ""
    bdy = body or ""
    combined = f"{subj} {bdy}".strip()
    total_chars = max(len(combined), 1)
    words = combined.split()

    urls = urls_str.split() if urls_str else extract_urls(combined)

    resolved_url_count = float(url_count if url_count is not None else len(urls))
    has_ip_url = float(any(IP_URL_RE.search(u) for u in urls))
    has_shortener = float(any(_url_domain(u) in SHORTENER_DOMAINS for u in urls))
    has_at_in_url = float(any("@" in u for u in urls))

    upper_count = sum(1 for ch in combined if ch.isupper())
    digit_count = sum(1 for ch in combined if ch.isdigit())
    exclam_count = combined.count("!")
    currency_count = len(CURRENCY_RE.findall(combined))
    urgency_hits = count_urgency_hits(combined)

    return [
        float(len(combined)),
        float(len(words)),
        float(len(subj)),
        upper_count / total_chars,
        digit_count / total_chars,
        float(exclam_count),
        float(currency_count),
        resolved_url_count,
        has_ip_url,
        has_shortener,
        has_at_in_url,
        float(int(bool(has_html))),
        float(anchor_mismatches),
        float(urgency_hits),
    ]


def extract_structural_matrix(records: list[dict[str, Any]]) -> np.ndarray:
    """Transform a list of email dictionaries into a 2D numpy float matrix."""
    rows: list[list[float]] = []
    for rec in records:
        raw_uc = rec.get("url_count", None)
        url_count = None if raw_uc in (None, "") else int(raw_uc)
        rows.append(
            compute_structural_row(
                subject=str(rec.get("subject") or ""),
                body=str(rec.get("body") or ""),
                has_html=int(rec.get("has_html") or 0),
                url_count=url_count,
                urls_str=str(rec.get("urls") or ""),
                anchor_mismatches=int(rec.get("anchor_mismatches") or 0),
            )
        )
    return np.asarray(rows, dtype=np.float64)


def analyze_email_signals(
    subject: str,
    body: str,
    urls: list[str] | None = None,
    from_header: str = "",
    reply_to_header: str = "",
    return_path_header: str = "",
    auth_results_header: str = "",
    anchor_mismatches: int = 0,
) -> list[str]:
    """Generate human-readable red-flag warnings for inference and UI explanations."""
    flags: list[str] = []
    combined = f"{subject or ''}\n{body or ''}"
    resolved_urls = urls if urls is not None else extract_urls(combined)

    if any(IP_URL_RE.search(u) for u in resolved_urls):
        flags.append("Contains a raw IP-address URL (common in phishing links).")
    if any(_url_domain(u) in SHORTENER_DOMAINS for u in resolved_urls):
        flags.append("Uses a URL shortener that hides the true destination domain.")
    if any("@" in u for u in resolved_urls):
        flags.append("Contains '@' inside a URL, which can obscure the actual host.")
    if anchor_mismatches > 0:
        flags.append(
            f"Detected {anchor_mismatches} HTML link(s) whose visible text domain mismatches the target href."
        )
    if len(resolved_urls) >= 5:
        flags.append(f"High link density ({len(resolved_urls)} URLs found).")

    urgency_hits = count_urgency_hits(combined)
    if urgency_hits >= 2:
        flags.append(f"Contains multiple urgency/credential/scam phrases ({urgency_hits} matches).")
    elif urgency_hits == 1:
        flags.append("Contains an urgency or account-action phrase.")

    if len(combined) >= 20:
        upper_ratio = sum(1 for c in combined if c.isupper()) / len(combined)
        if upper_ratio > 0.25:
            flags.append(f"Unusually high uppercase ratio ({upper_ratio:.0%}).")
    if combined.count("!") >= 3:
        flags.append(f"Excessive exclamation marks ({combined.count('!')}).")

    from_domain = _extract_email_domain(from_header)
    reply_domain = _extract_email_domain(reply_to_header)
    return_domain = _extract_email_domain(return_path_header)

    if from_domain and reply_domain and from_domain != reply_domain:
        flags.append(f"Reply-To domain ({reply_domain}) differs from From domain ({from_domain}).")
    if from_domain and return_domain and from_domain != return_domain:
        flags.append(f"Return-Path domain ({return_domain}) differs from From domain ({from_domain}).")

    auth_lower = (auth_results_header or "").lower()
    if any(tok in auth_lower for tok in ("spf=fail", "spf=softfail", "dkim=fail", "dmarc=fail")):
        flags.append("Email authentication header reports SPF/DKIM/DMARC failure.")

    return flags
