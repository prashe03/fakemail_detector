from __future__ import annotations

import csv
from email import policy
from email.parser import BytesParser
import html
from html.parser import HTMLParser
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse

PROJECT_DIR = Path(__file__).resolve().parent.parent
HAM_FOLDER = PROJECT_DIR / "dataset" / "easy_ham"
SPAM_FOLDER = PROJECT_DIR / "dataset" / "spam"
DEFAULT_EMAILS_CSV = PROJECT_DIR / "dataset" / "emails.csv"

URL_PATTERN = re.compile(r"(?:https?://|www\.)[^\s<>\"'\)\]]+", re.IGNORECASE)

EMAIL_FIELDNAMES = [
    "file_name",
    "label",
    "subject",
    "body",
    "has_html",
    "url_count",
    "urls",
    "anchor_mismatches",
    "from_header",
    "reply_to_header",
    "return_path_header",
    "auth_results_header",
]


class _HTMLTextExtractor(HTMLParser):
    """Strip scripts/styles/tags from HTML while capturing visible text and anchor hrefs."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []
        self._skip_depth = 0
        self._current_href: str | None = None
        self._current_anchor_text: list[str] = []
        self.links: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        if tag_l in ("script", "style", "head"):
            self._skip_depth += 1
        elif tag_l in ("br", "p", "div", "li", "tr"):
            self._chunks.append(" ")
        elif tag_l == "a":
            attr_map = dict(attrs)
            self._current_href = attr_map.get("href")
            self._current_anchor_text = []

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l in ("script", "style", "head") and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag_l == "a" and self._current_href is not None:
            anchor_label = "".join(self._current_anchor_text).strip()
            self.links.append((self._current_href.strip(), anchor_label))
            self._current_href = None
            self._current_anchor_text = []

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._chunks.append(data)
            if self._current_href is not None:
                self._current_anchor_text.append(data)

    def get_text(self) -> str:
        raw_text = html.unescape(" ".join(self._chunks))
        return re.sub(r"\s+", " ", raw_text).strip()


def strip_html(html_content: str) -> tuple[str, list[tuple[str, str]]]:
    """Convert HTML into plain text and return extracted (href, anchor_text) pairs."""
    parser = _HTMLTextExtractor()
    parser.feed(html_content)
    parser.close()
    return parser.get_text(), parser.links


def _decode_part_content(part: Any) -> str:
    """Safely extract text content from an email MIME part."""
    try:
        content = part.get_content()
        if isinstance(content, bytes):
            charset = part.get_content_charset() or "utf-8"
            return content.decode(charset, errors="replace")
        return str(content)
    except Exception:
        payload = part.get_payload(decode=True)
        if isinstance(payload, bytes):
            charset = part.get_content_charset() or "utf-8"
            return payload.decode(charset, errors="replace")
        return str(part.get_payload() or "")


def _count_anchor_mismatches(links: list[tuple[str, str]]) -> int:
    """Count HTML links where visible text looks like a different domain than href."""
    mismatches = 0
    for href, label in links:
        if not href.lower().startswith(("http://", "https://")):
            continue
        href_domain = urlparse(href).netloc.lower().lstrip("www.")
        label_match = re.search(r"([a-z0-9.-]+\.[a-z]{2,})", label.lower())
        if label_match and href_domain:
            label_domain = label_match.group(1).lstrip("www.")
            if label_domain != href_domain and not href_domain.endswith("." + label_domain):
                mismatches += 1
    return mismatches


def _safe_header(message: Any, name: str, raw_message: Any = None) -> str:
    """Read an email header safely even when RFC-2047 charset names are invalid."""
    try:
        return str(message.get(name) or "").strip()
    except (LookupError, UnicodeDecodeError, ValueError):
        if raw_message is not None:
            try:
                return str(raw_message.get(name) or "").strip()
            except Exception:
                return ""
        return ""


def parse_email_bytes(raw_bytes: bytes) -> dict[str, Any] | None:
    """Parse raw RFC-2822 email bytes into structured text, URLs, and safe headers.

    Returns None when the bytes represent a non-email manifest (e.g., SpamAssassin `cmds`).
    """
    message = BytesParser(policy=policy.default).parsebytes(raw_bytes)
    raw_message = BytesParser(policy=policy.compat32).parsebytes(raw_bytes)

    subject = _safe_header(message, "subject", raw_message)
    from_header = _safe_header(message, "from", raw_message)
    date_header = _safe_header(message, "date", raw_message)

    # Skip non-email manifest files (such as SpamAssassin's `cmds` script)
    if not from_header and not subject and not date_header:
        return None

    plain_parts: list[str] = []
    html_parts: list[str] = []

    if message.is_multipart():
        for part in message.walk():
            if part.get_content_disposition() == "attachment":
                continue
            ctype = part.get_content_type()
            if ctype == "text/plain":
                text = _decode_part_content(part)
                if text.strip():
                    plain_parts.append(text)
            elif ctype == "text/html":
                raw_html = _decode_part_content(part)
                if raw_html.strip():
                    html_parts.append(raw_html)
    else:
        ctype = message.get_content_type()
        content = _decode_part_content(message)
        if ctype == "text/html":
            html_parts.append(content)
        else:
            plain_parts.append(content)

    has_html = int(bool(html_parts))
    html_links: list[tuple[str, str]] = []
    stripped_html_parts: list[str] = []
    for raw_html in html_parts:
        stripped, links = strip_html(raw_html)
        if stripped:
            stripped_html_parts.append(stripped)
        html_links.extend(links)

    if plain_parts:
        body = "\n".join(plain_parts).strip()
    elif stripped_html_parts:
        body = "\n".join(stripped_html_parts).strip()
    else:
        body = ""

    raw_urls = URL_PATTERN.findall(f"{subject}\n{body}")
    href_urls = [href for href, _ in html_links if href.lower().startswith(("http://", "https://", "www."))]
    all_urls = list(dict.fromkeys(raw_urls + href_urls))

    return {
        "subject": subject,
        "body": body,
        "has_html": has_html,
        "url_count": len(all_urls),
        "urls": " ".join(all_urls),
        "anchor_mismatches": _count_anchor_mismatches(html_links),
        "from_header": from_header,
        "reply_to_header": _safe_header(message, "reply-to", raw_message),
        "return_path_header": _safe_header(message, "return-path", raw_message),
        "auth_results_header": (
            _safe_header(message, "authentication-results", raw_message)
            or _safe_header(message, "received-spf", raw_message)
        ),
    }


def extract_email(file_path: Path, label: str) -> dict[str, Any] | None:
    """Read an email file from disk and extract structured fields with its label."""
    try:
        raw_bytes = file_path.read_bytes()
        parsed = parse_email_bytes(raw_bytes)
        if parsed is None:
            return None
        parsed["label"] = label
        parsed["file_name"] = file_path.name
        return parsed
    except Exception as error:
        print(f"Error reading {file_path.name}: {error}")
        return None


def load_dataset(
    ham_folder: Path = HAM_FOLDER,
    spam_folder: Path = SPAM_FOLDER,
) -> list[dict[str, Any]]:
    """Load all valid emails from ham and spam folders into a list of records."""
    emails: list[dict[str, Any]] = []
    for folder, label in ((ham_folder, "ham"), (spam_folder, "spam")):
        if not folder.exists():
            continue
        for file_path in sorted(folder.iterdir()):
            if file_path.is_file():
                record = extract_email(file_path, label)
                if record is not None:
                    emails.append(record)
    return emails


def save_emails_csv(records: list[dict[str, Any]], output_path: Path = DEFAULT_EMAILS_CSV) -> None:
    """Write extracted email records to CSV using stdlib csv."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=EMAIL_FIELDNAMES)
        writer.writeheader()
        for row in records:
            writer.writerow({key: row.get(key, "") for key in EMAIL_FIELDNAMES})


def read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    """Read CSV rows safely with a raised field-size limit for large emails."""
    csv.field_size_limit(10 * 1024 * 1024)
    with csv_path.open("r", newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def main() -> None:
    records = load_dataset()
    save_emails_csv(records, DEFAULT_EMAILS_CSV)

    ham_count = sum(1 for r in records if r["label"] == "ham")
    spam_count = sum(1 for r in records if r["label"] == "spam")
    ham_html = sum(int(r["has_html"]) for r in records if r["label"] == "ham")
    spam_html = sum(int(r["has_html"]) for r in records if r["label"] == "spam")
    empty_bodies = sum(1 for r in records if not r["body"].strip())

    print("Dataset loaded successfully!")
    print(f"Total valid emails: {len(records)} (ham={ham_count}, spam={spam_count})")
    print(f"HTML emails: ham={ham_html}, spam={spam_html}")
    print(f"Empty bodies: {empty_bodies}")
    print("Dataset saved to:", DEFAULT_EMAILS_CSV)


if __name__ == "__main__":
    main()
