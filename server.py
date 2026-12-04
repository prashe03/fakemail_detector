from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import sys

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
import uvicorn

from src.predict import METRICS_PATH, MODEL_PATH, predict_email

STATIC_DIR = PROJECT_DIR / "static"
MODELS_DIR = PROJECT_DIR / "models"
EDA_SUMMARY_PATH = MODELS_DIR / "eda" / "eda_summary.json"


async def home(_request: Request) -> HTMLResponse:
    """Serve the main website page."""
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


async def health(_request: Request) -> JSONResponse:
    """Return service and model readiness status."""
    return JSONResponse(
        {
            "status": "ok",
            "model_ready": MODEL_PATH.exists(),
        }
    )


def parse_raw_email_text(raw_text: str) -> tuple[str, str, str, str, str]:
    """Extract optional Subject/From/Reply-To/Return-Path headers from a single pasted block."""
    lines = raw_text.splitlines()
    headers: dict[str, str] = {}
    body_start_idx = 0
    header_prefixes = ("from:", "reply-to:", "return-path:", "subject:", "to:", "date:")

    saw_header = False
    for idx, line in enumerate(lines[:20]):
        stripped = line.strip()
        if not stripped:
            if saw_header:
                body_start_idx = idx + 1
                break
            continue
        lower = stripped.lower()
        if any(lower.startswith(prefix) for prefix in header_prefixes):
            saw_header = True
            key, _, val = stripped.partition(":")
            headers[key.strip().lower()] = val.strip()
            body_start_idx = idx + 1
        elif saw_header:
            body_start_idx = idx
            break
        else:
            break

    body_text = "\n".join(lines[body_start_idx:]).strip() if saw_header else raw_text.strip()
    return (
        headers.get("subject", ""),
        body_text,
        headers.get("from", ""),
        headers.get("reply-to", ""),
        headers.get("return-path", ""),
    )


async def analyze(request: Request) -> JSONResponse:
    """Analyze pasted email text/headers or an uploaded .eml file."""
    if not MODEL_PATH.exists():
        return JSONResponse(
            {"error": "Trained model not found. Run `python src/train.py` first."},
            status_code=503,
        )

    content_type = request.headers.get("content-type", "").lower()

    try:
        if "multipart/form-data" in content_type:
            form = await request.form()
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                return JSONResponse({"error": "No .eml file was uploaded."}, status_code=400)
            raw_bytes = await upload.read()
            if not raw_bytes:
                return JSONResponse({"error": "Uploaded file is empty."}, status_code=400)
            result = predict_email(raw_eml_bytes=raw_bytes)
            result["file_name"] = getattr(upload, "filename", "uploaded.eml")
            return JSONResponse(result)

        payload = await request.json()
        raw_text = str(payload.get("raw_text") or "")
        subject = str(payload.get("subject") or "")
        body = str(payload.get("body") or "")
        from_header = str(payload.get("from_header") or "")
        reply_to_header = str(payload.get("reply_to_header") or "")
        return_path_header = str(payload.get("return_path_header") or "")

        if raw_text.strip() and not body.strip():
            ext_subj, ext_body, ext_from, ext_reply, ext_ret = parse_raw_email_text(raw_text)
            subject = subject or ext_subj
            body = ext_body
            from_header = from_header or ext_from
            reply_to_header = reply_to_header or ext_reply
            return_path_header = return_path_header or ext_ret

        if not subject.strip() and not body.strip():
            return JSONResponse(
                {"error": "Please paste an email or enter a subject/message to check."},
                status_code=400,
            )

        result = predict_email(
            subject=subject,
            body=body,
            from_header=from_header,
            reply_to_header=reply_to_header,
            return_path_header=return_path_header,
        )
        return JSONResponse(result)

    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"error": f"Analysis failed: {exc}"}, status_code=500)


async def get_metrics(_request: Request) -> JSONResponse:
    """Return saved model benchmarks and dataset EDA statistics."""
    data: dict = {}
    if METRICS_PATH.exists():
        data["metrics"] = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    if EDA_SUMMARY_PATH.exists():
        data["eda"] = json.loads(EDA_SUMMARY_PATH.read_text(encoding="utf-8"))
    if not data:
        return JSONResponse({"error": "Metrics not generated yet."}, status_code=404)
    return JSONResponse(data)


routes = [
    Route("/", home, methods=["GET"]),
    Route("/api/health", health, methods=["GET"]),
    Route("/api/analyze", analyze, methods=["POST"]),
    Route("/api/metrics", get_metrics, methods=["GET"]),
    Mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static"),
    Mount("/charts", StaticFiles(directory=str(MODELS_DIR)), name="charts"),
]

app = Starlette(debug=False, routes=routes)


def resolve_bind_config(lan: bool = False) -> tuple[str, int]:
    """Determine host and port from CLI flag or HOST/PORT environment variables."""
    port = int(os.environ.get("PORT", "8000"))
    if lan:
        host = "0.0.0.0"
    elif "HOST" in os.environ:
        host = os.environ["HOST"]
    elif "PORT" in os.environ:
        host = "0.0.0.0"
    else:
        host = "127.0.0.1"
    return host, port


def _get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the FakeMail Detector web server.")
    parser.add_argument("--lan", action="store_true", help="Expose on local Wi-Fi/LAN (0.0.0.0)")
    args = parser.parse_args()

    bind_host, bind_port = resolve_bind_config(lan=args.lan)
    print(f"Local URL: http://127.0.0.1:{bind_port}/")
    if bind_host == "0.0.0.0":
        print(f"Wi-Fi / LAN URL: http://{_get_lan_ip()}:{bind_port}/")
    uvicorn.run("server:app", host=bind_host, port=bind_port, reload=False)
