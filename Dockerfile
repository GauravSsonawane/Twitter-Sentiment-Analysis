# ─────────────────────────────────────────────────────────────
# Twitter Sentiment Analysis API — Production Dockerfile
# ─────────────────────────────────────────────────────────────
# Multi-stage build for a lean, production-ready image.
#
# Usage:
#   docker build -t sentiment-api .
#   docker run -p 8000:8000 sentiment-api
#
# Then open http://localhost:8000 in your browser.
# ─────────────────────────────────────────────────────────────

FROM python:3.11-slim AS base

# Prevent Python from writing .pyc files and enable unbuffered stdout
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# ── Install system dependencies ──────────────────────────────
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc && \
    rm -rf /var/lib/apt/lists/*

# ── Install Python dependencies ──────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Download NLTK data ───────────────────────────────────────
RUN python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet')"

# ── Copy application code ────────────────────────────────────
COPY preprocess.py .
COPY app.py .
COPY train.py .
COPY prepare_data.py .
COPY templates/ templates/

# ── Copy pre-trained models & artifacts ──────────────────────
COPY model.pkl .
COPY vectorizer.pkl .
COPY lstm_model.keras .
COPY lstm_tokenizer.pkl .
COPY label_encoder.pkl .

# ── Expose the API port ──────────────────────────────────────
EXPOSE 8000

# ── Health check ─────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# ── Start the API server ─────────────────────────────────────
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
