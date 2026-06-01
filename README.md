# 🐦 Twitter Sentiment Analysis

A complete end-to-end sentiment analysis pipeline that classifies tweets into **Positive**, **Negative**, **Neutral**, and **Irrelevant** categories using both classical Machine Learning and Deep Learning approaches.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn)
![TensorFlow](https://img.shields.io/badge/TensorFlow-LSTM-red?logo=tensorflow)
![FastAPI](https://img.shields.io/badge/FastAPI-Deployment-green?logo=fastapi)
![Docker](https://img.shields.io/badge/Docker-Containerized-blue?logo=docker)

---

## 📌 Project Overview

This project implements a full NLP pipeline for Twitter sentiment analysis:

1. **Data Collection** — Public dataset from Kaggle (Twitter Entity Sentiment Analysis)
2. **Data Preprocessing** — Text cleaning, tokenization, stopword removal, lemmatization
3. **Feature Extraction** — TF-IDF vectorization + word embeddings for LSTM
4. **Model Building** — 5 models compared (4 classical ML + 1 deep learning LSTM)
5. **Model Evaluation** — Accuracy, Precision, Recall, F1-Score, Confusion Matrices
6. **Deployment** — REST API with FastAPI + interactive web frontend

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         RAW TWEETS                              │
│                    (Twitter Dataset - Kaggle)                    │
└─────────────┬───────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    DATA PREPROCESSING                           │
│  Lowercase → URL Removal → Mention/Hashtag Removal →           │
│  Special Char Removal → Tokenization → Stopword Removal →      │
│  Lemmatization                                                  │
└──────┬──────────────────────────────────────────┬───────────────┘
       │                                          │
       ▼                                          ▼
┌──────────────────┐                  ┌──────────────────────────┐
│  TF-IDF Features │                  │  Tokenized Sequences     │
│  (5000 features) │                  │  (Padded to length 100)  │
└──────┬───────────┘                  └──────────┬───────────────┘
       │                                         │
       ▼                                         ▼
┌──────────────────┐                  ┌──────────────────────────┐
│  Classical ML    │                  │  LSTM Neural Network     │
│  • Log. Regr.    │                  │  Embedding → LSTM(64) →  │
│  • Naive Bayes   │                  │  Dense(32) → Softmax     │
│  • SVM           │                  │                          │
│  • Random Forest │                  │                          │
└──────┬───────────┘                  └──────────┬───────────────┘
       │                                         │
       └──────────────┬──────────────────────────┘
                      │
                      ▼
        ┌──────────────────────────┐
        │   Model Evaluation &     │
        │   Comparison             │
        │   (Best model selected)  │
        └──────────┬───────────────┘
                   │
                   ▼
        ┌──────────────────────────┐
        │   FastAPI Deployment     │
        │   + Web Frontend         │
        │   http://127.0.0.1:8000  │
        └──────────────────────────┘
```

---

## 📂 Project Structure

```
twitter-sentiment-analysis/
├── app.py                 # FastAPI deployment with web frontend
├── train.py               # Multi-model training & comparison pipeline
├── preprocess.py          # Text preprocessing with lemmatization
├── prepare_data.py        # Raw dataset conversion script
├── requirements.txt       # Python dependencies
├── Dockerfile             # Production container image
├── docker-compose.yml     # One-command container orchestration
├── .dockerignore          # Files excluded from Docker build
├── model.pkl              # Best classical ML model (auto-selected)
├── vectorizer.pkl         # TF-IDF vectorizer
├── lstm_model.keras       # Trained LSTM model
├── lstm_tokenizer.pkl     # LSTM word tokenizer
├── label_encoder.pkl      # Label encoder for LSTM
├── README.md              # This file
├── data/
│   └── twitter_training.csv
├── results/               # Evaluation outputs
│   ├── confusion_matrix_*.png
│   ├── model_comparison.png
│   └── classification_report.txt
└── templates/
    └── index.html         # Interactive web frontend
```

---

## 🚀 Quick Start

### Option A: Docker (Recommended)

The fastest way to run this project. Requires [Docker](https://www.docker.com/) installed.

```bash
# Clone the repository
git clone https://github.com/YourUsername/twitter-sentiment-analysis.git
cd twitter-sentiment-analysis

# Build and run with Docker Compose
docker-compose up --build
```

That's it. Open [http://localhost:8000](http://localhost:8000) in your browser.

### Option B: Manual Setup

#### 1. Install dependencies

```bash
pip install -r requirements.txt
```

#### 2. Prepare dataset

Download the [Twitter Entity Sentiment Analysis](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis) dataset from Kaggle and place `twitter_training.csv` in the `data/` folder, then run:

```bash
python prepare_data.py
```

#### 3. Train models

```bash
python train.py
```

This will:
- Train 5 models (Logistic Regression, Naive Bayes, SVM, Random Forest, LSTM)
- Compare their performance
- Auto-select and save the best model
- Generate confusion matrices and comparison charts in `results/`

#### 4. Run the API

```bash
python -m uvicorn app:app --reload
```

#### 5. Open the web frontend

Navigate to: [http://127.0.0.1:8000](http://127.0.0.1:8000)

Or use the interactive API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 📊 Model Comparison Results

| Model | Accuracy | F1-Score (Weighted) |
|-------|----------|---------------------|
| Logistic Regression | — | — |
| Naive Bayes | — | — |
| SVM (Linear) | — | — |
| Random Forest | — | — |
| LSTM (Deep Learning) | — | — |

> **Note:** Run `python train.py` to populate these results. The best model is automatically selected and saved.

Detailed confusion matrices and comparison charts are saved in the `results/` directory after training.

---

## 🔧 Data Preprocessing Pipeline

The preprocessing pipeline (`preprocess.py`) applies the following transformations:

| Step | Description | Example |
|------|-------------|---------|
| Lowercase | Convert to lowercase | `"GREAT Product"` → `"great product"` |
| URL Removal | Remove hyperlinks | `"Check https://t.co/abc"` → `"Check "` |
| Mention Removal | Remove @mentions | `"@user this is great"` → `" this is great"` |
| Hashtag Removal | Remove #hashtags | `"#awesome day"` → `" day"` |
| Special Chars | Remove non-alphabetic | `"Love it!!!"` → `"Love it"` |
| Tokenization | Split into words | `"love it"` → `["love", "it"]` |
| Stopword Removal | Remove common words | `["love", "it"]` → `["love"]` |
| Lemmatization | Reduce to base form | `"running"` → `"run"` |

---

## 🌐 API Documentation

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Interactive web frontend |
| `GET` | `/health` | Health check (model availability) |
| `POST` | `/predict` | Single tweet prediction |
| `POST` | `/predict/batch` | Batch prediction (up to 100 tweets) |
| `GET` | `/docs` | Swagger API documentation |

### Single Prediction

**Request:**
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"tweet": "I absolutely love this product!", "model": "ml"}'
```

**Response:**
```json
{
  "tweet": "I absolutely love this product!",
  "cleaned_tweet": "absolutely love product",
  "predicted_sentiment": "positive",
  "confidence": 0.8734,
  "model_used": "Classical ML"
}
```

### Batch Prediction

**Request:**
```bash
curl -X POST http://127.0.0.1:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"tweets": ["I love this!", "This is terrible", "The sky is blue"], "model": "ml"}'
```

---

## 🧠 Model Details

### Classical ML Models

All classical models use **TF-IDF** (Term Frequency-Inverse Document Frequency) for feature extraction with a vocabulary size of 5,000 features.

- **Logistic Regression** — Linear classifier, strong baseline for text classification
- **Multinomial Naive Bayes** — Probabilistic classifier, fast and effective for text
- **Linear SVM** — Maximum-margin classifier, excellent for high-dimensional text data
- **Random Forest** — Ensemble of decision trees, captures non-linear patterns

### Bidirectional LSTM (Deep Learning)

The LSTM model uses learned word embeddings and a bidirectional recurrent architecture:

```
Embedding(10000, 128) → SpatialDropout1D(0.2) → Bidirectional(LSTM(128)) → BatchNorm → Dense(64, ReLU) → Dropout(0.4) → Dense(32, ReLU) → Dropout(0.3) → Dense(4, Softmax)
```

- **Embedding layer** learns 128-dimensional word representations from a 10K vocabulary
- **Bidirectional LSTM** reads text in both forward and backward directions for richer context
- **BatchNormalization** stabilizes training and accelerates convergence
- **ReduceLROnPlateau** halves the learning rate when validation loss plateaus
- **Early stopping** prevents overfitting (patience=5, restores best weights)

---

## 🔮 Future Improvements

- **Fine-tune a pre-trained Transformer** (e.g., DistilBERT or RoBERTa) for higher accuracy (typically 90%+)
- **Implement cross-validation** for more robust model evaluation
- **Add data augmentation** (synonym replacement, back-translation)
- **Deploy to cloud** (AWS, GCP, or Azure) using the included Dockerfile
- **Add real-time Twitter streaming** using the Twitter API v2
- **CI/CD pipeline** with GitHub Actions for automated testing and deployment

---

## 📄 Dataset

**Source:** [Twitter Entity Sentiment Analysis](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis) (Kaggle)

The dataset contains labeled tweets with sentiment categories. It was preprocessed from the raw format (id, entity, sentiment, tweet) into a clean two-column format (tweet, sentiment) using `prepare_data.py`.

---

## ⚙️ Technologies Used

- **Python 3.11+**
- **pandas, NumPy** — Data manipulation
- **NLTK** — Text preprocessing (tokenization, stopwords, lemmatization)
- **scikit-learn** — Classical ML models, TF-IDF, evaluation metrics
- **TensorFlow/Keras** — Bidirectional LSTM deep learning model
- **FastAPI** — API deployment
- **Docker** — Containerization for reproducible deployment
- **matplotlib, seaborn** — Visualization
