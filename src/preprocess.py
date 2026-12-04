from __future__ import annotations

import csv
from pathlib import Path
import re
import sys
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.load_emails import EMAIL_FIELDNAMES, read_csv_rows

EMAILS_CSV = PROJECT_DIR / "dataset" / "emails.csv"
CLEANED_CSV = PROJECT_DIR / "dataset" / "cleaned_emails.csv"

CLEANED_FIELDNAMES = [*EMAIL_FIELDNAMES, "text", "clean_text"]

URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
MONEY_PATTERN = re.compile(r"[$€£¥]\s*\d+(?:[.,]\d+)?")
NUMBER_PATTERN = re.compile(r"\b\d+(?:[.,]\d+)?\b")


def clean_text(text: str) -> str:
    """Normalize email text while preserving special tokens for URLs, emails, and money."""
    if not text:
        return ""
    cleaned = str(text).lower()
    cleaned = URL_PATTERN.sub(" __url__ ", cleaned)
    cleaned = EMAIL_PATTERN.sub(" __email__ ", cleaned)
    cleaned = MONEY_PATTERN.sub(" __money__ ", cleaned)
    cleaned = NUMBER_PATTERN.sub(" __num__ ", cleaned)
    cleaned = re.sub(r"[^a-z_\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def preprocess_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Clean email rows and drop records whose normalized text is empty."""
    cleaned_rows: list[dict[str, Any]] = []
    for row in rows:
        subject = str(row.get("subject") or "")
        body = str(row.get("body") or "")
        combined = f"{subject} {body}".strip()
        normalized = clean_text(combined)
        if not normalized:
            continue
        out = dict(row)
        out["subject"] = subject
        out["body"] = body
        out["text"] = combined
        out["clean_text"] = normalized
        cleaned_rows.append(out)
    return cleaned_rows


def main() -> None:
    if not EMAILS_CSV.exists():
        raise FileNotFoundError(f"Missing {EMAILS_CSV}. Run src/load_emails.py first.")

    rows = read_csv_rows(EMAILS_CSV)
    cleaned_rows = preprocess_records(rows)

    CLEANED_CSV.parent.mkdir(parents=True, exist_ok=True)
    with CLEANED_CSV.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=CLEANED_FIELDNAMES)
        writer.writeheader()
        for row in cleaned_rows:
            writer.writerow({k: row.get(k, "") for k in CLEANED_FIELDNAMES})

    print("Text preprocessing completed!")
    print("Total emails:", len(cleaned_rows))
    print("Sample cleaned text:", cleaned_rows[0]["clean_text"][:250])
    print("Cleaned dataset saved at:", CLEANED_CSV)


if __name__ == "__main__":
    main()
