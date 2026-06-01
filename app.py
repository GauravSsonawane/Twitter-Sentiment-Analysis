"""
Twitter Sentiment Analysis - FastAPI Deployment

Endpoints:
  GET  /         → Web frontend (interactive demo)
  GET  /health   → Health check
  POST /predict  → Single tweet prediction
  POST /predict/batch → Batch tweet prediction
  GET  /docs     → Swagger API documentation
"""

import os
import time
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from typing import List
from preprocess import clean_text

# ─────────────────────────────────────────────
# App Setup
# ─────────────────────────────────────────────
app = FastAPI(
    title="Twitter Sentiment Analysis API",
    description="Classify tweets as positive, negative, neutral, or irrelevant using ML and Deep Learning models.",
    version="1.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# Load Models
# ─────────────────────────────────────────────
# Classical ML model
ml_model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# LSTM model (optional)
LSTM_AVAILABLE = False
try:
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    if os.path.exists("lstm_model.keras") and os.path.exists("lstm_tokenizer.pkl"):
        lstm_model = load_model("lstm_model.keras")
        lstm_tokenizer = joblib.load("lstm_tokenizer.pkl")
        label_encoder = joblib.load("label_encoder.pkl")
        LSTM_AVAILABLE = True
        print("✓ LSTM model loaded successfully")
except Exception as e:
    print(f"⚠ LSTM model not available: {e}")

print("✓ Classical ML model loaded successfully")


# ─────────────────────────────────────────────
# Request/Response Schemas
# ─────────────────────────────────────────────
class TweetRequest(BaseModel):
    tweet: str = Field(..., example="I absolutely love this product!")
    model: str = Field(default="ml", example="ml", description="Model to use: 'ml' (classical) or 'lstm' (deep learning)")

class BatchTweetRequest(BaseModel):
    tweets: List[str] = Field(..., example=["I love this!", "This is terrible", "It's okay I guess"])
    model: str = Field(default="ml", example="ml", description="Model to use: 'ml' or 'lstm'")

class PredictionResponse(BaseModel):
    tweet: str
    cleaned_tweet: str
    predicted_sentiment: str
    confidence: float
    probabilities: dict
    inference_time_ms: float
    model_used: str

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    total_inference_time_ms: float
    model_used: str


# ─────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────
def predict_ml(text: str) -> dict:
    """Predict sentiment using the classical ML model."""
    start_time = time.perf_counter()
    cleaned = clean_text(text)
    vectorized = vectorizer.transform([cleaned])
    prediction = ml_model.predict(vectorized)[0]

    # Get confidence if model supports predict_proba
    confidence = 0.0
    probabilities = {}
    classes = ml_model.classes_ if hasattr(ml_model, "classes_") else ["Irrelevant", "Negative", "Neutral", "Positive"]
    
    if hasattr(ml_model, "predict_proba"):
        proba = ml_model.predict_proba(vectorized)[0]
        confidence = float(max(proba))
        probabilities = {str(c): float(p) for c, p in zip(classes, proba)}
    elif hasattr(ml_model, "decision_function"):
        decisions = ml_model.decision_function(vectorized)[0]
        # Convert decision function to pseudo-probability via softmax
        exp_d = np.exp(decisions - np.max(decisions))
        proba = exp_d / exp_d.sum()
        confidence = float(max(proba))
        probabilities = {str(c): float(p) for c, p in zip(classes, proba)}
    
    inference_time = (time.perf_counter() - start_time) * 1000

    return {
        "tweet": text,
        "cleaned_tweet": cleaned,
        "predicted_sentiment": prediction,
        "confidence": round(confidence, 4),
        "probabilities": probabilities,
        "inference_time_ms": round(inference_time, 2),
        "model_used": "Classical ML",
    }

def predict_lstm(text: str) -> dict:
    """Predict sentiment using the LSTM model."""
    if not LSTM_AVAILABLE:
        raise HTTPException(status_code=503, detail="LSTM model is not available. Train it first using train.py.")

    start_time = time.perf_counter()
    cleaned = clean_text(text)
    seq = lstm_tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=150, padding="post")
    proba = lstm_model.predict(padded, verbose=0)[0]
    pred_idx = int(np.argmax(proba))
    prediction = label_encoder.inverse_transform([pred_idx])[0]
    confidence = float(proba[pred_idx])
    
    classes = label_encoder.classes_
    probabilities = {str(c): float(p) for c, p in zip(classes, proba)}
    inference_time = (time.perf_counter() - start_time) * 1000

    return {
        "tweet": text,
        "cleaned_tweet": cleaned,
        "predicted_sentiment": prediction,
        "confidence": round(confidence, 4),
        "probabilities": probabilities,
        "inference_time_ms": round(inference_time, 2),
        "model_used": "LSTM (Deep Learning)",
    }


# ─────────────────────────────────────────────
# API Endpoints
# ─────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def home():
    """Serve the interactive web frontend."""
    html_path = os.path.join(os.path.dirname(__file__), "templates", "index.html")
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        return HTMLResponse(
            content="<h1>Twitter Sentiment Analysis API</h1>"
            "<p>Visit <a href='/docs'>/docs</a> for the interactive API documentation.</p>"
        )

@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "models": {
            "classical_ml": True,
            "lstm": LSTM_AVAILABLE,
        },
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(request: TweetRequest):
    """Predict sentiment for a single tweet."""
    if not request.tweet.strip():
        raise HTTPException(status_code=400, detail="Tweet text cannot be empty.")

    if request.model == "lstm":
        return predict_lstm(request.tweet)
    else:
        return predict_ml(request.tweet)

@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchTweetRequest):
    """Predict sentiment for multiple tweets at once."""
    if not request.tweets:
        raise HTTPException(status_code=400, detail="Tweets list cannot be empty.")
    if len(request.tweets) > 100:
        raise HTTPException(status_code=400, detail="Maximum 100 tweets per batch.")

    start_time = time.perf_counter()
    predict_fn = predict_lstm if request.model == "lstm" else predict_ml
    predictions = [predict_fn(tweet) for tweet in request.tweets]
    total_time = (time.perf_counter() - start_time) * 1000

    return {
        "predictions": predictions,
        "total_inference_time_ms": round(total_time, 2),
        "model_used": "LSTM (Deep Learning)" if request.model == "lstm" else "Classical ML",
    }
