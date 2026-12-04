from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import sys

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.load_emails import read_csv_rows

EMAILS_CSV = PROJECT_DIR / "dataset" / "emails.csv"
EDA_DIR = PROJECT_DIR / "models" / "eda"

BASIC_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "you", "your", "from", "are",
    "was", "were", "have", "has", "had", "not", "but", "can", "will", "all",
    "one", "about", "out", "get", "http", "https", "www", "com", "org", "net",
    "they", "their", "there", "what", "when", "who", "how", "more", "just",
    "would", "could", "should", "been", "into", "than", "then", "also", "any",
    "some", "our", "use", "using", "only", "new", "like", "now", "here", "email",
})


def top_terms_by_class(rows: list[dict[str, str]], label: str, top_n: int = 12) -> list[tuple[str, int]]:
    """Return top unigram counts for a given class label."""
    counts: Counter[str] = Counter()
    for row in rows:
        if row.get("label") != label:
            continue
        text = f"{row.get('subject', '')} {row.get('body', '')}".lower()
        tokens = re.findall(r"\b[a-z]{3,}\b", text)
        counts.update(tok for tok in tokens if tok not in BASIC_STOPWORDS)
    return counts.most_common(top_n)


def run_eda(csv_path: Path = EMAILS_CSV, output_dir: Path = EDA_DIR) -> dict:
    """Compute exploratory statistics and save matplotlib charts."""
    rows = read_csv_rows(csv_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    ham_rows = [r for r in rows if r.get("label") == "ham"]
    spam_rows = [r for r in rows if r.get("label") == "spam"]

    seen = set()
    exact_dupes = 0
    for r in rows:
        key = (r.get("subject", ""), r.get("body", ""))
        if key in seen:
            exact_dupes += 1
        seen.add(key)

    ham_lengths = [len((r.get("subject", "") + " " + r.get("body", "")).strip()) for r in ham_rows]
    spam_lengths = [len((r.get("subject", "") + " " + r.get("body", "")).strip()) for r in spam_rows]
    ham_urls = [int(r.get("url_count", 0) or 0) for r in ham_rows]
    spam_urls = [int(r.get("url_count", 0) or 0) for r in spam_rows]

    html_rate = {
        "ham": round(float(np.mean([int(r.get("has_html", 0) or 0) for r in ham_rows])), 4) if ham_rows else 0.0,
        "spam": round(float(np.mean([int(r.get("has_html", 0) or 0) for r in spam_rows])), 4) if spam_rows else 0.0,
    }
    avg_urls = {
        "ham": round(float(np.mean(ham_urls)), 2) if ham_urls else 0.0,
        "spam": round(float(np.mean(spam_urls)), 2) if spam_urls else 0.0,
    }
    median_len = {
        "ham": round(float(np.median(ham_lengths)), 1) if ham_lengths else 0.0,
        "spam": round(float(np.median(spam_lengths)), 1) if spam_lengths else 0.0,
    }

    # 1. Class distribution plot
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["ham", "spam"]
    counts = [len(ham_rows), len(spam_rows)]
    bars = ax.bar(labels, counts, color=["#2b7bba", "#d94e4e"])
    ax.set_title("Email Class Distribution")
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 30, str(val), ha="center", fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Length & URL distributions
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    all_len = ham_lengths + spam_lengths
    cap = float(np.percentile(all_len, 95)) if all_len else 5000.0
    axes[0].hist(
        [x for x in ham_lengths if x <= cap],
        bins=30,
        alpha=0.65,
        label="ham",
        color="#2b7bba",
    )
    axes[0].hist(
        [x for x in spam_lengths if x <= cap],
        bins=30,
        alpha=0.65,
        label="spam",
        color="#d94e4e",
    )
    axes[0].set_title("Email Character Length (<=95th pct)")
    axes[0].set_xlabel("Characters")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].boxplot(
        [[min(u, 20) for u in ham_urls], [min(u, 20) for u in spam_urls]],
        tick_labels=["ham", "spam"],
    )
    axes[1].set_title("URL Count by Class (capped at 20)")
    axes[1].set_ylabel("URLs per Email")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "length_and_urls.png", dpi=150)
    plt.close(fig)

    # 3. Top terms comparison
    ham_top = top_terms_by_class(rows, "ham", 12)
    spam_top = top_terms_by_class(rows, "spam", 12)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    if ham_top:
        terms, vals = zip(*reversed(ham_top))
        axes[0].barh(terms, vals, color="#2b7bba")
        axes[0].set_title("Top Terms in Legitimate (Ham) Emails")
        axes[0].grid(axis="x", alpha=0.25)
    if spam_top:
        terms, vals = zip(*reversed(spam_top))
        axes[1].barh(terms, vals, color="#d94e4e")
        axes[1].set_title("Top Terms in Fake / Spam Emails")
        axes[1].grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "top_terms.png", dpi=150)
    plt.close(fig)

    summary = {
        "total_emails": len(rows),
        "class_counts": {"ham": len(ham_rows), "spam": len(spam_rows)},
        "exact_duplicate_subject_body": exact_dupes,
        "html_rate_by_class": html_rate,
        "avg_url_count_by_class": avg_urls,
        "median_char_length_by_class": median_len,
        "top_ham_terms": ham_top,
        "top_spam_terms": spam_top,
    }
    (output_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    if not EMAILS_CSV.exists():
        raise FileNotFoundError(f"Missing {EMAILS_CSV}. Run src/load_emails.py first.")
    summary = run_eda()
    print("EDA completed!")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
