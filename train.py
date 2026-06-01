"""
Twitter Sentiment Analysis - Multi-Model Training Pipeline

Trains and compares 5 models:
  - Classical ML: Logistic Regression, Naive Bayes, SVM, Random Forest
  - Deep Learning: LSTM (Keras)

Outputs:
  - Best model saved as model.pkl
  - TF-IDF vectorizer saved as vectorizer.pkl
  - LSTM model saved as lstm_model.keras
  - Confusion matrices and comparison charts in results/
  - Classification report in results/classification_report.txt
"""

import os
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.preprocessing import LabelEncoder

from preprocess import clean_text

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
RESULTS_DIR = "results"
RANDOM_STATE = 42
TEST_SIZE = 0.2
TFIDF_MAX_FEATURES = 5000

# LSTM Configuration
LSTM_EPOCHS = 25
LSTM_BATCH_SIZE = 32
LSTM_EMBEDDING_DIM = 128
LSTM_VOCAB_SIZE = 10000
LSTM_MAX_SEQUENCE_LENGTH = 150

os.makedirs(RESULTS_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# Step 1: Load and Preprocess Data
# ─────────────────────────────────────────────
print("=" * 60)
print("  TWITTER SENTIMENT ANALYSIS - MODEL TRAINING")
print("=" * 60)

print("\n[1/6] Loading dataset...")
df = pd.read_csv("data/twitter_training.csv")
print(f"  Raw dataset: {len(df)} samples")

# Remove missing values
df = df.dropna()
print(f"  After removing NaN: {len(df)} samples")

# Show class distribution
print(f"\n  Class distribution:")
class_counts = df["sentiment"].value_counts()
for label, count in class_counts.items():
    print(f"    {label}: {count} ({count/len(df)*100:.1f}%)")

print("\n[2/6] Preprocessing text (this may take a few minutes)...")
df["cleaned_tweet"] = df["tweet"].apply(clean_text)

# Remove empty cleaned tweets
df = df[df["cleaned_tweet"].str.strip().astype(bool)]
print(f"  After cleaning: {len(df)} samples")

# Features and labels
X = df["cleaned_tweet"]
y = df["sentiment"]


# ─────────────────────────────────────────────
# Step 2: TF-IDF Feature Extraction
# ─────────────────────────────────────────────
print("\n[3/6] Extracting TF-IDF features...")
vectorizer = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES)
X_tfidf = vectorizer.fit_transform(X)
print(f"  TF-IDF matrix shape: {X_tfidf.shape}")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print(f"  Training samples: {X_train.shape[0]}")
print(f"  Testing samples:  {X_test.shape[0]}")


# ─────────────────────────────────────────────
# Step 3: Train Classical ML Models
# ─────────────────────────────────────────────
print("\n[4/6] Training classical ML models...")

ml_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Naive Bayes": MultinomialNB(),
    "SVM (Linear)": LinearSVC(max_iter=2000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=50, random_state=RANDOM_STATE, n_jobs=-1
    ),
}

results = {}
all_reports = []

for name, model in ml_models.items():
    print(f"\n  Training {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")
    report = classification_report(y_test, y_pred)

    results[name] = {
        "model": model,
        "accuracy": acc,
        "f1_score": f1,
        "y_pred": y_pred,
        "report": report,
    }

    print(f"    Accuracy: {acc:.4f} | F1-Score: {f1:.4f}")

    # Save confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=y.unique())
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=y.unique(),
        yticklabels=y.unique(),
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {name}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    plt.tight_layout()
    filename = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    fig.savefig(f"{RESULTS_DIR}/confusion_matrix_{filename}.png", dpi=150)
    plt.close(fig)

    all_reports.append(f"\n{'='*50}\n{name}\n{'='*50}\nAccuracy: {acc:.4f}\nF1-Score (weighted): {f1:.4f}\n\n{report}")


# ─────────────────────────────────────────────
# Step 4: Train LSTM Deep Learning Model
# ─────────────────────────────────────────────
print("\n[5/6] Training LSTM deep learning model...")

try:
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # Suppress TF warnings
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (
        Embedding,
        SpatialDropout1D,
        LSTM as LSTMLayer,
        Bidirectional,
        Dense,
        Dropout,
        BatchNormalization,
    )
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.utils import to_categorical

    # Encode labels for LSTM
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    num_classes = len(label_encoder.classes_)

    # Split using the same indices (raw text for LSTM tokenizer)
    X_text = X.values
    X_train_text, X_test_text, y_train_lstm, y_test_lstm = train_test_split(
        X_text, y_encoded, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_encoded
    )

    # Tokenize for LSTM (separate vocab size from TF-IDF)
    lstm_tokenizer = Tokenizer(num_words=LSTM_VOCAB_SIZE, oov_token="<OOV>")
    lstm_tokenizer.fit_on_texts(X_train_text)

    X_train_seq = lstm_tokenizer.texts_to_sequences(X_train_text)
    X_test_seq = lstm_tokenizer.texts_to_sequences(X_test_text)

    X_train_pad = pad_sequences(X_train_seq, maxlen=LSTM_MAX_SEQUENCE_LENGTH, padding="post")
    X_test_pad = pad_sequences(X_test_seq, maxlen=LSTM_MAX_SEQUENCE_LENGTH, padding="post")

    y_train_cat = to_categorical(y_train_lstm, num_classes)

    # Build Bidirectional LSTM model
    lstm_model = Sequential([
        Embedding(
            input_dim=LSTM_VOCAB_SIZE,
            output_dim=LSTM_EMBEDDING_DIM,
            input_length=LSTM_MAX_SEQUENCE_LENGTH,
        ),
        SpatialDropout1D(0.2),
        Bidirectional(LSTMLayer(128, dropout=0.2, recurrent_dropout=0.2)),
        BatchNormalization(),
        Dense(64, activation="relu"),
        Dropout(0.4),
        Dense(32, activation="relu"),
        Dropout(0.3),
        Dense(num_classes, activation="softmax"),
    ])

    lstm_model.compile(
        loss="categorical_crossentropy",
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        metrics=["accuracy"],
    )

    print("  LSTM Architecture:")
    lstm_model.summary(print_fn=lambda x: print(f"    {x}"))

    # Train with early stopping and learning rate reduction
    early_stop = EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
    )
    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1
    )

    print("\n  Training Bidirectional LSTM...")
    history = lstm_model.fit(
        X_train_pad,
        y_train_cat,
        epochs=LSTM_EPOCHS,
        batch_size=LSTM_BATCH_SIZE,
        validation_split=0.1,
        callbacks=[early_stop, reduce_lr],
        verbose=1,
    )

    # Evaluate LSTM
    y_pred_lstm_probs = lstm_model.predict(X_test_pad, verbose=0)
    y_pred_lstm_encoded = np.argmax(y_pred_lstm_probs, axis=1)
    y_pred_lstm_labels = label_encoder.inverse_transform(y_pred_lstm_encoded)
    y_test_lstm_labels = label_encoder.inverse_transform(y_test_lstm)

    lstm_acc = accuracy_score(y_test_lstm_labels, y_pred_lstm_labels)
    lstm_f1 = f1_score(y_test_lstm_labels, y_pred_lstm_labels, average="weighted")
    lstm_report = classification_report(y_test_lstm_labels, y_pred_lstm_labels)

    results["LSTM"] = {
        "model": lstm_model,
        "accuracy": lstm_acc,
        "f1_score": lstm_f1,
        "y_pred": y_pred_lstm_labels,
        "report": lstm_report,
    }

    print(f"\n    LSTM Accuracy: {lstm_acc:.4f} | F1-Score: {lstm_f1:.4f}")

    # LSTM confusion matrix
    cm_lstm = confusion_matrix(
        y_test_lstm_labels, y_pred_lstm_labels, labels=label_encoder.classes_
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_lstm,
        annot=True,
        fmt="d",
        cmap="Purples",
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_,
        ax=ax,
    )
    ax.set_title("Confusion Matrix - LSTM", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    plt.tight_layout()
    fig.savefig(f"{RESULTS_DIR}/confusion_matrix_lstm.png", dpi=150)
    plt.close(fig)

    all_reports.append(
        f"\n{'='*50}\nLSTM (Deep Learning)\n{'='*50}\n"
        f"Accuracy: {lstm_acc:.4f}\nF1-Score (weighted): {lstm_f1:.4f}\n\n{lstm_report}"
    )

    # Save LSTM model and tokenizer
    lstm_model.save("lstm_model.keras")
    joblib.dump(lstm_tokenizer, "lstm_tokenizer.pkl")
    joblib.dump(label_encoder, "label_encoder.pkl")
    print("  LSTM model saved: lstm_model.keras")

    LSTM_TRAINED = True

except Exception as e:
    print(f"\n  [WARNING] LSTM training failed: {e}")
    print("  Continuing with classical ML models only.")
    LSTM_TRAINED = False


# ─────────────────────────────────────────────
# Step 5: Compare Models & Save Best
# ─────────────────────────────────────────────
print("\n[6/6] Comparing models and saving results...")

# Print comparison table
print("\n" + "=" * 60)
print("  MODEL COMPARISON RESULTS")
print("=" * 60)
print(f"  {'Model':<25} {'Accuracy':>10} {'F1-Score':>10}")
print("  " + "-" * 45)

best_model_name = None
best_f1 = 0

for name, res in results.items():
    marker = ""
    if res["f1_score"] > best_f1:
        best_f1 = res["f1_score"]
        best_model_name = name
    print(f"  {name:<25} {res['accuracy']:>10.4f} {res['f1_score']:>10.4f}")

print("  " + "-" * 45)
print(f"\n  🏆 Best Model: {best_model_name} (F1: {best_f1:.4f})")

# Save best classical ML model
best_classical_name = max(
    {k: v for k, v in results.items() if k != "LSTM"},
    key=lambda k: results[k]["f1_score"],
)
best_classical_model = results[best_classical_name]["model"]
joblib.dump(best_classical_model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
print(f"\n  Best classical model saved: model.pkl ({best_classical_name})")
print(f"  TF-IDF vectorizer saved: vectorizer.pkl")

# Model comparison bar chart
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

model_names = list(results.keys())
accuracies = [results[m]["accuracy"] for m in model_names]
f1_scores = [results[m]["f1_score"] for m in model_names]

# Color the bars - highlight best
colors = []
for name in model_names:
    if name == best_model_name:
        colors.append("#2ecc71")  # Green for best
    elif name == "LSTM":
        colors.append("#9b59b6")  # Purple for deep learning
    else:
        colors.append("#3498db")  # Blue for classical ML

# Accuracy chart
bars1 = axes[0].barh(model_names, accuracies, color=colors, edgecolor="white", height=0.6)
axes[0].set_xlabel("Accuracy", fontsize=12)
axes[0].set_title("Model Accuracy Comparison", fontsize=14, fontweight="bold")
axes[0].set_xlim(0, 1)
for bar, val in zip(bars1, accuracies):
    axes[0].text(val + 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=10)

# F1-Score chart
bars2 = axes[1].barh(model_names, f1_scores, color=colors, edgecolor="white", height=0.6)
axes[1].set_xlabel("F1-Score (Weighted)", fontsize=12)
axes[1].set_title("Model F1-Score Comparison", fontsize=14, fontweight="bold")
axes[1].set_xlim(0, 1)
for bar, val in zip(bars2, f1_scores):
    axes[1].text(val + 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=10)

plt.tight_layout()
fig.savefig(f"{RESULTS_DIR}/model_comparison.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"  Model comparison chart saved: {RESULTS_DIR}/model_comparison.png")

# Save classification reports
with open(f"{RESULTS_DIR}/classification_report.txt", "w") as f:
    f.write("TWITTER SENTIMENT ANALYSIS - CLASSIFICATION REPORTS\n")
    f.write("=" * 60 + "\n")
    for report in all_reports:
        f.write(report + "\n")
print(f"  Classification reports saved: {RESULTS_DIR}/classification_report.txt")

print("\n" + "=" * 60)
print("  TRAINING COMPLETE!")
print("=" * 60)
print(f"\n  Files generated:")
print(f"    model.pkl              - Best classical ML model ({best_classical_name})")
print(f"    vectorizer.pkl         - TF-IDF vectorizer")
if LSTM_TRAINED:
    print(f"    lstm_model.keras       - LSTM deep learning model")
    print(f"    lstm_tokenizer.pkl     - LSTM tokenizer")
    print(f"    label_encoder.pkl      - Label encoder")
print(f"    {RESULTS_DIR}/               - Confusion matrices & comparison charts")
print(f"\n  Next step: Run the API with 'python -m uvicorn app:app --reload'")
