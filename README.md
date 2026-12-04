# AI Fake Email Detection

An end-to-end machine learning and heuristic inspection system for detecting **spam, phishing, and spoofed emails**, complete with an interactive **Streamlit** dashboard.

## Project Structure

- `dataset/easy_ham/` & `dataset/spam/` — Raw email corpus
- `src/load_emails.py` — Parses RFC-2822 emails (with HTML fallback, URL extraction, and manifest filtering) into `dataset/emails.csv`
- `src/explore_dataset.py` — Generates dataset statistics and exploratory charts in `models/eda/`
- `src/features.py` — Structural content feature transformer + header/URL red-flag analyzer
- `src/preprocess.py` — Normalizes text into `dataset/cleaned_emails.csv`
- `src/vectorize.py` — Combines word TF-IDF, character n-gram TF-IDF, and scaled structural features
- `src/train.py` — Runs stratified train/test splitting, 5-fold CV benchmarking, and saves the best model to `models/fake_email_detector.joblib`
- `src/predict.py` — CLI and library inference returning verdict, risk score, red flags, and top contributing features
- `server.py` & `static/` — Standalone website (HTML/CSS/JS + Starlette/Uvicorn REST API)
- `app.py` — Interactive Streamlit web application
- `tests/test_pipeline.py` — Unit and integration tests

## Usage

```powershell
# 1. Parse raw emails & run exploratory analysis
.\venv\Scripts\python.exe src\load_emails.py
.\venv\Scripts\python.exe src\explore_dataset.py

# 2. Preprocess & train model
.\venv\Scripts\python.exe src\preprocess.py
.\venv\Scripts\python.exe src\train.py

# 3. Launch the Website locally (double-click start_website.bat or run:)
.\venv\Scripts\python.exe server.py
# Local link: http://127.0.0.1:8000

# 4. Share on your local Wi-Fi (double-click start_lan_share.bat or run:)
.\venv\Scripts\python.exe server.py --lan

# Or launch the Streamlit UI
.\venv\Scripts\python.exe -m streamlit run app.py
```

## Public Link Deployment (Render / Docker)

Push this repo to GitHub (the `.gitignore` excludes `venv/` and the large raw corpus while keeping the trained `models/` directory), then deploy using `render.yaml` on [Render](https://render.com) (free Web Service) or any Docker host via `Dockerfile` to get a permanent public `https://...` URL.
