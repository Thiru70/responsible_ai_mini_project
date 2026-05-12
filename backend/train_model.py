"""Train and evaluate complaint classification models, save best model."""
import os, pickle, warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re

warnings.filterwarnings("ignore")

# Download NLTK data
for pkg in ["stopwords", "wordnet", "omw-1.4"]:
    nltk.download(pkg, quiet=True)

DATASET_PATH = os.path.join(os.path.dirname(__file__), "..", "dataset", "complaints_dataset.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
STATIC_DIR = os.path.join(os.path.dirname(__file__), "..", "static")

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))


def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words and len(t) > 2]
    return " ".join(tokens)


def train():
    df = pd.read_csv(DATASET_PATH)
    df["clean_text"] = df["complaint_text"].apply(preprocess)

    le = LabelEncoder()
    df["label"] = le.fit_transform(df["category"])

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    models = {
        "Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
            ("clf", MultinomialNB()),
        ]),
        "Random Forest": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
            ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]),
        "SVM": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
            ("clf", LinearSVC(random_state=42, max_iter=2000)),
        ]),
    }

    results = {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        acc = accuracy_score(y_test, preds)
        results[name] = {"model": pipeline, "accuracy": acc}
        print(f"{name}: {acc:.4f}")
        print(classification_report(y_test, preds, target_names=le.classes_))

    # Pick best model
    best_name = max(results, key=lambda k: results[k]["accuracy"])
    best_model = results[best_name]["model"]
    print(f"\nBest model: {best_name} ({results[best_name]['accuracy']:.4f})")

    # Save model and encoder
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(os.path.join(MODEL_DIR, "classifier.pkl"), "wb") as f:
        pickle.dump(best_model, f)
    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "wb") as f:
        pickle.dump(le, f)
    with open(os.path.join(MODEL_DIR, "model_info.pkl"), "wb") as f:
        pickle.dump({"best_model": best_name, "accuracies": {k: v["accuracy"] for k, v in results.items()}}, f)

    # Save accuracy comparison chart
    os.makedirs(STATIC_DIR, exist_ok=True)
    names = list(results.keys())
    accs = [results[n]["accuracy"] for n in names]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, accs, color=["#4e73df", "#1cc88a", "#e74a3b"])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Accuracy Comparison")
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{acc:.2%}", ha="center", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, "accuracy_chart.png"))
    plt.close()
    print("Model and charts saved.")


if __name__ == "__main__":
    train()
