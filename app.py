from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import streamlit as st

from src.predict import METRICS_PATH, MODEL_PATH, predict_email

EDA_DIR = PROJECT_DIR / "models" / "eda"

SAMPLE_EMAILS = {
    "Legitimate Work Update": {
        "subject": "Re: Q4 sprint planning notes and schedule",
        "body": (
            "Hi team,\n\n"
            "Thanks for sharing the updated timeline from yesterday's meeting. "
            "I reviewed the API milestones and left two minor comments in the doc. "
            "Let's sync at 10:30 AM tomorrow to finalize the release checklist.\n\n"
            "Best regards,\nAlex"
        ),
        "from_header": "alex@company.com",
        "reply_to_header": "alex@company.com",
    },
    "Phishing / Account Spoof": {
        "subject": "URGENT: Your bank account has been suspended!!",
        "body": (
            "Dear Customer,\n\n"
            "We detected unauthorized login activity on your account. "
            "Verify your identity immediately within 24 hours or your account will be locked permanently!\n"
            "Click here to confirm your password: http://192.168.45.12/login/verify\n"
            "Or use our backup link: https://bit.ly/3xFakeVerify\n\n"
            "Security Department"
        ),
        "from_header": "security@yourbank-support.com",
        "reply_to_header": "claim-desk@external-mail-ru.example",
    },
    "Classic Promotional Spam": {
        "subject": "CONGRATULATIONS! Claim your FREE $5000 cash reward now!!!",
        "body": (
            "You have been selected as today's lucky WINNER! "
            "Click below to claim your guaranteed $5000 bonus and 100% free investment guide. "
            "Limited time offer — act now before midnight! http://www.super-deals-promo.example/claim"
        ),
        "from_header": "rewards@promo-blast.example",
        "reply_to_header": "",
    },
}

st.set_page_config(
    page_title="AI Fake Email Detector",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ AI Fake Email Detection")
st.caption(
    "Detects spam, phishing, and spoofed emails using NLP (word + char TF-IDF), "
    "structural content signals, and header/URL red-flag inspection."
)

if not MODEL_PATH.exists():
    st.error(
        "Trained model not found (`models/fake_email_detector.joblib`). "
        "Run `python src/load_emails.py`, `python src/preprocess.py`, and `python src/train.py` first."
    )
    st.stop()

tab_analyze, tab_insights = st.tabs(["🔍 Analyze Email", "📊 Model Performance & Dataset"])

with tab_analyze:
    st.subheader("Input Email")

    sample_choice = st.selectbox(
        "Load a sample email (optional)",
        options=["Custom input", *SAMPLE_EMAILS.keys()],
    )

    default_vals = SAMPLE_EMAILS.get(
        sample_choice,
        {"subject": "", "body": "", "from_header": "", "reply_to_header": ""},
    )

    input_mode = st.radio(
        "Choose input method",
        options=["Paste Email Text", "Upload .eml File"],
        horizontal=True,
    )

    uploaded_bytes = None
    subject_input = default_vals["subject"]
    body_input = default_vals["body"]
    from_input = default_vals.get("from_header", "")
    reply_to_input = default_vals.get("reply_to_header", "")
    return_path_input = ""

    if input_mode == "Paste Email Text":
        subject_input = st.text_input("Subject", value=default_vals["subject"])
        body_input = st.text_area("Email Body", value=default_vals["body"], height=200)
        with st.expander("Optional Email Headers (for Spoofing Check)"):
            col_h1, col_h2, col_h3 = st.columns(3)
            with col_h1:
                from_input = st.text_input("From Header", value=default_vals.get("from_header", ""))
            with col_h2:
                reply_to_input = st.text_input("Reply-To Header", value=default_vals.get("reply_to_header", ""))
            with col_h3:
                return_path_input = st.text_input("Return-Path Header", value="")
    else:
        uploaded_file = st.file_uploader("Upload an .eml or raw email file", type=["eml", "txt"])
        if uploaded_file is not None:
            uploaded_bytes = uploaded_file.read()
            st.info(f"Loaded `{uploaded_file.name}` ({len(uploaded_bytes):,} bytes)")

    analyze_clicked = st.button("Analyze Email", type="primary")

    if analyze_clicked:
        if input_mode == "Upload .eml File" and uploaded_bytes is None:
            st.warning("Please upload an email file first.")
        elif input_mode == "Paste Email Text" and not (subject_input.strip() or body_input.strip()):
            st.warning("Please enter a subject or body to analyze.")
        else:
            try:
                result = predict_email(
                    subject=subject_input,
                    body=body_input,
                    raw_eml_bytes=uploaded_bytes,
                    from_header=from_input,
                    reply_to_header=reply_to_input,
                    return_path_header=return_path_input,
                )

                fake_pct = result["fake_probability"] * 100
                st.divider()
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Verdict", result["prediction"])
                with col2:
                    st.metric("Fake / Spam Probability", f"{fake_pct:.1f}%")
                with col3:
                    st.metric("Risk Level", result["risk_level"])

                st.progress(min(max(result["fake_probability"], 0.0), 1.0))

                if result["risk_level"] == "High":
                    st.error("High risk of fake, phishing, or spam content.")
                elif result["risk_level"] == "Medium":
                    st.warning("Moderate suspicion — inspect sender and links carefully.")
                else:
                    st.success("Low risk — content looks legitimate.")

                col_left, col_right = st.columns(2)
                with col_left:
                    st.markdown("#### 🚩 Red Flags Detected")
                    if result["red_flags"]:
                        for flag in result["red_flags"]:
                            st.write(f"- {flag}")
                    else:
                        st.write("No explicit header or URL red flags detected.")

                    if result["urls_found"]:
                        st.markdown(f"**Extracted URLs ({result['url_count']}):**")
                        for url in result["urls_found"][:10]:
                            st.code(url, language=None)

                with col_right:
                    st.markdown("#### 🧠 Top Contributing ML Signals")
                    terms = result["top_contributing_terms"]
                    if terms["spam_indicators"]:
                        st.markdown("**Pushing toward Fake / Spam:**")
                        for item in terms["spam_indicators"]:
                            st.write(f"- `{item['feature']}` (+{item['weight']:.3f})")
                    if terms["ham_indicators"]:
                        st.markdown("**Pushing toward Legitimate:**")
                        for item in terms["ham_indicators"]:
                            st.write(f"- `{item['feature']}` (-{item['weight']:.3f})")
            except Exception as exc:
                st.error(f"Could not analyze email: {exc}")

with tab_insights:
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        ds = metrics["dataset"]
        st.subheader(f"Best Model: {metrics['best_model']}")

        m1, m2, m3, m4 = st.columns(4)
        best_test = metrics["benchmarks"][metrics["best_model"]]["test"]
        m1.metric("Test F1 (Fake/Spam)", f"{best_test['f1']:.4f}")
        m2.metric("Precision", f"{best_test['precision']:.4f}")
        m3.metric("Recall", f"{best_test['recall']:.4f}")
        m4.metric("ROC-AUC", f"{best_test['roc_auc']:.4f}")

        st.caption(
            f"Dataset after deduplication: {ds['rows_after_dedup']} emails "
            f"({ds['train_rows']} train / {ds['test_rows']} test)"
        )

        st.markdown("#### Model Benchmark Comparison")
        md_lines = [
            "| Model | CV F1 | CV ROC-AUC | Test F1 | Test Precision | Test Recall | Test PR-AUC |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for model_name, vals in metrics["benchmarks"].items():
            md_lines.append(
                f"| {model_name} | {vals['cv_f1_mean']:.4f} | {vals['cv_roc_auc_mean']:.4f} "
                f"| {vals['test']['f1']:.4f} | {vals['test']['precision']:.4f} "
                f"| {vals['test']['recall']:.4f} | {vals['test']['pr_auc']:.4f} |"
            )
        st.markdown("\n".join(md_lines))

        c1, c2 = st.columns(2)
        cm_img = PROJECT_DIR / "models" / "confusion_matrix.png"
        roc_img = PROJECT_DIR / "models" / "roc_pr_curves.png"
        if cm_img.exists():
            c1.image(str(cm_img), caption="Held-out Test Confusion Matrix")
        if roc_img.exists():
            c2.image(str(roc_img), caption="ROC & Precision-Recall Curves")
    else:
        st.info("Run `python src/train.py` to generate evaluation metrics and plots.")

    if EDA_DIR.exists():
        st.divider()
        st.markdown("#### Dataset Exploratory Analysis")
        e1, e2 = st.columns(2)
        if (EDA_DIR / "class_distribution.png").exists():
            e1.image(str(EDA_DIR / "class_distribution.png"), caption="Class Distribution")
        if (EDA_DIR / "top_terms.png").exists():
            e2.image(str(EDA_DIR / "top_terms.png"), caption="Top Terms by Class")
        if (EDA_DIR / "length_and_urls.png").exists():
            st.image(str(EDA_DIR / "length_and_urls.png"), caption="Length and URL Distributions")
