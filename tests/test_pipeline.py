from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import unittest

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from server import app as web_app, resolve_bind_config
from src.features import analyze_email_signals, compute_structural_row
from src.load_emails import parse_email_bytes, strip_html
from src.predict import MODEL_PATH, predict_email
from src.preprocess import clean_text


async def _call_asgi(method: str, path: str, body: bytes = b"", headers: list[tuple[bytes, bytes]] | None = None):
    messages = []
    req_sent = False

    async def receive():
        nonlocal req_sent
        if not req_sent:
            req_sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers or [],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }
    await web_app(scope, receive, send)
    start = next(m for m in messages if m["type"] == "http.response.start")
    resp_body = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
    return start["status"], resp_body


class TestEmailPipeline(unittest.TestCase):
    def test_strip_html_extracts_text_and_links(self) -> None:
        raw_html = (
            "<html><head><style>body{color:red;}</style></head>"
            "<body><p>Hello <b>User</b>,</p>"
            "<a href='https://evil.example/login'>https://paypal.com</a></body></html>"
        )
        text, links = strip_html(raw_html)
        self.assertIn("Hello User", text)
        self.assertNotIn("color:red", text)
        self.assertEqual(links, [("https://evil.example/login", "https://paypal.com")])

    def test_parse_email_bytes_skips_manifest(self) -> None:
        manifest = b"mv 1 00001.abc\nmv 2 00002.def\n"
        self.assertIsNone(parse_email_bytes(manifest))

    def test_parse_email_bytes_html_multipart_fallback(self) -> None:
        raw_eml = (
            b"From: sender@example.com\r\n"
            b"Subject: HTML Only Offer\r\n"
            b"MIME-Version: 1.0\r\n"
            b"Content-Type: multipart/alternative; boundary=\"b1\"\r\n\r\n"
            b"--b1\r\n"
            b"Content-Type: text/html; charset=\"utf-8\"\r\n\r\n"
            b"<html><body><p>Claim your prize at <a href=\"http://192.168.1.10/win\">paypal.com</a></p></body></html>\r\n"
            b"--b1--\r\n"
        )
        parsed = parse_email_bytes(raw_eml)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["subject"], "HTML Only Offer")
        self.assertEqual(parsed["has_html"], 1)
        self.assertIn("Claim your prize", parsed["body"])
        self.assertEqual(parsed["url_count"], 1)
        self.assertEqual(parsed["anchor_mismatches"], 1)

    def test_clean_text_preserves_tokens(self) -> None:
        cleaned = clean_text("Win $500 now! Visit https://spam.example or mail a@b.com.")
        self.assertIn("__money__", cleaned)
        self.assertIn("__url__", cleaned)
        self.assertIn("__email__", cleaned)

    def test_analyze_email_signals_detects_red_flags(self) -> None:
        flags = analyze_email_signals(
            subject="URGENT: Verify your account immediately!!!",
            body="Click http://10.0.0.5/verify or https://bit.ly/abc",
            from_header="Bank Support <support@bank.com>",
            reply_to_header="hacker@other-domain.example",
            auth_results_header="spf=fail; dkim=fail",
            anchor_mismatches=1,
        )
        joined = " ".join(flags)
        self.assertIn("IP-address URL", joined)
        self.assertIn("URL shortener", joined)
        self.assertIn("Reply-To domain", joined)
        self.assertIn("SPF/DKIM/DMARC", joined)
        self.assertIn("HTML link(s)", joined)

    def test_compute_structural_row_shape(self) -> None:
        row = compute_structural_row("Test", "Hello world http://example.com", has_html=0)
        self.assertEqual(len(row), 14)

    def test_trained_model_end_to_end_prediction(self) -> None:
        self.assertTrue(MODEL_PATH.exists(), "Expected trained model at models/fake_email_detector.joblib")
        ham_res = predict_email(
            subject="Re: Team lunch and weekly patch notes",
            body="Hi John, let's meet at noon to review the Linux kernel mailing list notes and repository commits.",
        )
        spam_res = predict_email(
            subject="URGENT! Claim your FREE $5000 cash prize NOW!!!",
            body="Congratulations! Click http://192.168.1.50/claim or https://bit.ly/freewin to verify your bank account!",
        )
        self.assertGreaterEqual(ham_res["fake_probability"], 0.0)
        self.assertLessEqual(ham_res["fake_probability"], 1.0)
        self.assertGreater(spam_res["fake_probability"], ham_res["fake_probability"])
        self.assertEqual(spam_res["prediction"], "Fake / Suspicious")
        self.assertTrue(len(spam_res["red_flags"]) >= 2)

    def test_website_routes_and_analyze_api(self) -> None:
        status, html_body = asyncio.run(_call_asgi("GET", "/"))
        self.assertEqual(status, 200)
        self.assertIn(b"FakeMail", html_body)

        status_h, health_body = asyncio.run(_call_asgi("GET", "/api/health"))
        self.assertEqual(status_h, 200)
        self.assertTrue(json.loads(health_body)["model_ready"])

        status_m, metrics_body = asyncio.run(_call_asgi("GET", "/api/metrics"))
        self.assertEqual(status_m, 200)
        self.assertIn("metrics", json.loads(metrics_body))

        payload = json.dumps({
            "subject": "URGENT: Verify bank account now!",
            "body": "Click http://192.168.1.50/verify immediately!",
            "from_header": "security@bank.com",
            "reply_to_header": "scam@evil.example",
        }).encode("utf-8")
        status_a, analyze_body = asyncio.run(
            _call_asgi(
                "POST",
                "/api/analyze",
                body=payload,
                headers=[
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(payload)).encode("ascii")),
                ],
            )
        )
        self.assertEqual(status_a, 200)
        parsed = json.loads(analyze_body)
        self.assertEqual(parsed["prediction"], "Fake / Suspicious")
        self.assertEqual(parsed["risk_level"], "High")
        self.assertEqual(parsed["verdict_title"], "Likely Fake / Scam")
        self.assertIn("recommended_action", parsed)
        self.assertIn("friendly_signals", parsed)

        # Single-box raw_text paste with inline headers
        raw_payload = json.dumps({
            "raw_text": (
                "From: security@yourbank.com\n"
                "Reply-To: claim@scam-domain.example\n"
                "Subject: URGENT: Verify your bank account now!\n\n"
                "Click http://192.168.1.50/verify immediately!"
            )
        }).encode("utf-8")
        status_r, raw_body = asyncio.run(
            _call_asgi(
                "POST",
                "/api/analyze",
                body=raw_payload,
                headers=[
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(raw_payload)).encode("ascii")),
                ],
            )
        )
        self.assertEqual(status_r, 200)
        raw_parsed = json.loads(raw_body)
        self.assertEqual(raw_parsed["verdict_title"], "Likely Fake / Scam")
        self.assertTrue(any("Reply-To domain" in f for f in raw_parsed["red_flags"]))

    def test_resolve_bind_config(self) -> None:
        orig_host = os.environ.pop("HOST", None)
        orig_port = os.environ.pop("PORT", None)
        try:
            self.assertEqual(resolve_bind_config(lan=False), ("127.0.0.1", 8000))
            self.assertEqual(resolve_bind_config(lan=True), ("0.0.0.0", 8000))
            os.environ["PORT"] = "10000"
            self.assertEqual(resolve_bind_config(lan=False), ("0.0.0.0", 10000))
        finally:
            os.environ.pop("HOST", None)
            os.environ.pop("PORT", None)
            if orig_host is not None:
                os.environ["HOST"] = orig_host
            if orig_port is not None:
                os.environ["PORT"] = orig_port


if __name__ == "__main__":
    unittest.main()
