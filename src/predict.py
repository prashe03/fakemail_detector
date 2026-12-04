from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import joblib
import numpy as np

from src.features import analyze_email_signals, extract_urls
from src.load_emails import parse_email_bytes, strip_html
from src.preprocess import clean_text

MODEL_PATH = PROJECT_DIR / "models" / "fake_email_detector.joblib"
METRICS_PATH = PROJECT_DIR / "models" / "metrics.json"


@lru_cache(maxsize=2)
def load_model(model_path: str = str(MODEL_PATH)):
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run `python src/train.py` first."
        )
    return joblib.load(path)


def _extract_linear_contributions(model, row: dict[str, Any], top_k: int = 8) -> dict[str, list[dict[str, Any]]]:
    """Return top contributing word/structural features if the classifier exposes linear weights."""
    try:
        feature_pipe = model.features
        clf = model.classifier
        if not hasattr(clf, "coef_"):
            return {"spam_indicators": [], "ham_indicators": []}

        coef = np.asarray(clf.coef_[0], dtype=np.float64)
        x_vec = feature_pipe.transform([row])
        x_dense = x_vec.toarray()[0]
        contributions = x_dense * coef
        feature_names = feature_pipe.get_feature_names_out()

        nonzero_idx = np.where(x_dense != 0)[0]
        spam_items: list[tuple[str, float]] = []
        ham_items: list[tuple[str, float]] = []

        for idx in nonzero_idx:
            score = float(contributions[idx])
            raw_name = str(feature_names[idx])
            if raw_name.startswith("char_tfidf__"):
                continue
            display_name = raw_name.replace("word_tfidf__", "").replace("structural__", "signal: ")
            if score > 0:
                spam_items.append((display_name, score))
            elif score < 0:
                ham_items.append((display_name, abs(score)))

        spam_items.sort(key=lambda item: item[1], reverse=True)
        ham_items.sort(key=lambda item: item[1], reverse=True)

        return {
            "spam_indicators": [{"feature": k, "weight": round(v, 4)} for k, v in spam_items[:top_k]],
            "ham_indicators": [{"feature": k, "weight": round(v, 4)} for k, v in ham_items[:top_k]],
        }
    except Exception:
        return {"spam_indicators": [], "ham_indicators": []}


def predict_email(
    subject: str = "",
    body: str = "",
    raw_eml_bytes: bytes | None = None,
    from_header: str = "",
    reply_to_header: str = "",
    return_path_header: str = "",
    auth_results_header: str = "",
    model_path: Path = MODEL_PATH,
) -> dict[str, Any]:
    """Classify an email from text or raw .eml bytes and return score + explanations."""
    has_html = 0
    anchor_mismatches = 0
    urls: list[str] = []

    if raw_eml_bytes is not None:
        parsed = parse_email_bytes(raw_eml_bytes)
        if parsed is None:
            raise ValueError("Uploaded file does not appear to be a valid RFC-2822 email.")
        subject = parsed["subject"]
        body = parsed["body"]
        has_html = parsed["has_html"]
        anchor_mismatches = parsed["anchor_mismatches"]
        urls = parsed["urls"].split() if parsed["urls"] else []
        from_header = from_header or parsed["from_header"]
        reply_to_header = reply_to_header or parsed["reply_to_header"]
        return_path_header = return_path_header or parsed["return_path_header"]
        auth_results_header = auth_results_header or parsed["auth_results_header"]
    else:
        if "<html" in body.lower() or "<a " in body.lower() or "<div" in body.lower():
            has_html = 1
            stripped, links = strip_html(body)
            if stripped:
                body = stripped
            href_urls = [href for href, _ in links if href.lower().startswith(("http://", "https://", "www."))]
            urls = list(dict.fromkeys(extract_urls(f"{subject}\n{body}") + href_urls))
        else:
            urls = extract_urls(f"{subject}\n{body}")

    combined_text = f"{subject} {body}".strip()
    cleaned = clean_text(combined_text)

    row = {
        "clean_text": cleaned,
        "subject": subject or "",
        "body": body or "",
        "has_html": int(has_html),
        "url_count": len(urls),
        "urls": " ".join(urls),
        "anchor_mismatches": int(anchor_mismatches),
    }

    model = load_model(str(model_path))
    fake_prob = float(model.predict_proba([row])[0, 1])

    if fake_prob >= 0.75:
        risk_level = "High"
    elif fake_prob >= 0.40:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    prediction = "Fake / Suspicious" if fake_prob >= 0.50 else "Legitimate (Ham)"
    red_flags = analyze_email_signals(
        subject=subject,
        body=body,
        urls=urls,
        from_header=from_header,
        reply_to_header=reply_to_header,
        return_path_header=return_path_header,
        auth_results_header=auth_results_header,
        anchor_mismatches=anchor_mismatches,
    )
    contributions = _extract_linear_contributions(model, row)

    if risk_level == "High":
        verdict_title = "Likely Fake / Scam"
        recommended_action = (
            "Do not click any links, download attachments, or reply with personal or banking details. "
            "If this claims to be from a known company, visit their official website directly."
        )
    elif risk_level == "Medium":
        verdict_title = "Suspicious — Check Carefully"
        recommended_action = (
            "Verify the sender's real email address through a trusted contact or official website "
            "before clicking links or taking action."
        )
    else:
        verdict_title = "Likely Real (Safe)"
        recommended_action = (
            "This email looks safe, though you should still double-check any flagged links or sender details."
            if red_flags
            else "No strong scam or phishing signs were detected. Normal email safety still applies."
        )

    friendly_map = {
        "signal: has_ip_url": "Raw IP-address link",
        "signal: has_shortener_url": "Shortened link",
        "signal: has_at_in_url": "'@' trick inside link",
        "signal: anchor_mismatches": "Mismatched HTML link text",
        "signal: urgency_hits": "Urgent or scam wording",
        "signal: exclamation_count": "Many exclamation marks",
        "signal: uppercase_ratio": "Heavy ALL-CAPS text",
        "signal: currency_count": "Currency symbols",
        "signal: url_count": "Number of links",
        "signal: has_html": "HTML formatting",
        "signal: char_count": "Email length",
        "signal: word_count": "Word count",
        "signal: subject_len": "Subject length",
        "signal: digit_ratio": "Numeric characters",
        "__url__": "Website link",
        "__email__": "Email address",
        "__money__": "Money amount",
        "__num__": "Numbers",
    }

    def _to_friendly(items: list[dict[str, Any]]) -> list[str]:
        seen: set[str] = set()
        labels: list[str] = []
        for item in items:
            raw = item["feature"]
            if raw.startswith("signal: ") and raw not in friendly_map:
                continue
            label = friendly_map.get(raw, f'Word/phrase: "{raw}"')
            if label not in seen:
                seen.add(label)
                labels.append(label)
            if len(labels) >= 5:
                break
        return labels

    return {
        "prediction": prediction,
        "verdict_title": verdict_title,
        "recommended_action": recommended_action,
        "fake_probability": round(fake_prob, 4),
        "ham_probability": round(1.0 - fake_prob, 4),
        "risk_level": risk_level,
        "subject": subject,
        "url_count": len(urls),
        "urls_found": urls,
        "red_flags": red_flags,
        "top_contributing_terms": contributions,
        "friendly_signals": {
            "fake_reasons": _to_friendly(contributions["spam_indicators"]),
            "real_reasons": _to_friendly(contributions["ham_indicators"]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze an email for spam/phishing/fake signals.")
    parser.add_argument("--subject", default="", help="Email subject line")
    parser.add_argument("--body", default="", help="Email body text")
    parser.add_argument("--eml", type=Path, default=None, help="Path to a raw .eml file")
    args = parser.parse_args()

    raw_bytes = args.eml.read_bytes() if args.eml else None
    result = predict_email(subject=args.subject, body=args.body, raw_eml_bytes=raw_bytes)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
