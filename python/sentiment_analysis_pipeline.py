"""
Customer Review Sentiment Analysis
Task: Classifying labeled text as Positive, Neutral, or Negative when present
Pipeline: Data Loading -> Preprocessing & Negation Tagging -> TF-IDF Vectorization ->
          Multi-Model Training (MNB, Complement NB, Logistic Regression, Linear SVM) ->
          Holdout Evaluation -> Optional 5-Fold Cross-Validation -> Interpretation
"""

import argparse
import re
import string
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from nltk.stem import PorterStemmer

# Preserve negation & contrast cues while filtering standard stopwords
STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "by", "could", "did", "do", "does", "doing", "down", "during",
    "each", "few", "for", "from", "further", "had", "has", "have", "having", "he",
    "her", "here", "hers", "herself", "him", "himself", "his", "how", "i", "if",
    "in", "into", "is", "it", "its", "itself", "just", "me", "more", "most", "my",
    "myself", "of", "off", "on", "once", "only", "or", "other", "our", "ours",
    "ourselves", "out", "over", "own", "same", "she", "should", "so", "some",
    "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then",
    "there", "these", "they", "this", "those", "through", "to", "too", "under",
    "until", "up", "very", "was", "we", "were", "what", "when", "where", "which",
    "while", "who", "whom", "why", "will", "with", "would", "you", "your", "yours",
}

NEGATION_CUES = {"not", "no", "never", "neither", "nor", "cannot", "hardly", "barely", "without"}

CONTRACTIONS = {
    r"\bwon't\b": "will not",
    r"\bcan't\b": "cannot",
    r"\bdon't\b": "do not",
    r"\bdoesn't\b": "does not",
    r"\bdidn't\b": "did not",
    r"\bisn't\b": "is not",
    r"\baren't\b": "are not",
    r"\bwasn't\b": "was not",
    r"\bweren't\b": "were not",
    r"\bwouldn't\b": "would not",
    r"\bcouldn't\b": "could not",
    r"\bshouldn't\b": "should not",
    r"\bit's\b": "it is",
    r"\bi'm\b": "i am",
}

stemmer = PorterStemmer()


def preprocess_review(text: str) -> str:
    """Clean, expand contractions, tag negation scope, remove stopwords, and stem."""
    s = str(text)
    s = re.sub(r":\)|:-\)|👍|😊", " emoji_pos ", s)
    s = re.sub(r":\(|:-\(|😤|😡", " emoji_neg ", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)
    s = s.lower()

    for pattern, repl in CONTRACTIONS.items():
        s = re.sub(pattern, repl, s)

    tokens = re.findall(r"[a-z_]+|[.!?;—]", s)
    out = []
    neg_window = 0

    for tok in tokens:
        if not re.match(r"^[a-z_]+$", tok):
            neg_window = 0
            continue
        if len(tok) <= 1:
            continue
        if tok in NEGATION_CUES:
            out.append(tok)
            neg_window = 2
            continue
        if tok in STOPWORDS:
            continue

        stemmed = tok if tok.startswith("emoji_") else stemmer.stem(tok)
        if neg_window > 0:
            stemmed = f"NOT_{stemmed}"
            neg_window -= 1
        out.append(stemmed)

    return " ".join(out)


def load_dataset(data_path: Path) -> pd.DataFrame:
    """Load project or common public sentiment CSV schemas and normalize labels."""
    df = pd.read_csv(data_path, encoding="utf-8", encoding_errors="replace")
    columns = {str(column).strip().lower(): column for column in df.columns}

    text_column = next(
        (columns[name] for name in ("review_text", "sentimenttext", "text", "review", "comment") if name in columns),
        None,
    )
    label_column = next(
        (columns[name] for name in ("sentiment", "label", "class", "target") if name in columns),
        None,
    )
    if text_column is None or label_column is None:
        raise ValueError("CSV must contain a text column (for example SentimentText) and a sentiment/label column.")

    data = df[[text_column, label_column]].copy()
    data.columns = ["review_text", "raw_sentiment"]
    data["review_text"] = data["review_text"].fillna("").astype(str)
    raw_labels = data["raw_sentiment"].fillna("").astype(str).str.strip().str.lower()

    if set(raw_labels.unique()) <= {"0", "1"}:
        label_map = {"0": "negative", "1": "positive"}
    else:
        label_map = {
            "positive": "positive",
            "neutral": "neutral",
            "negative": "negative",
            "-1": "negative",
            "0": "neutral",
            "1": "positive",
            "3": "neutral",
            "4": "positive",
            "5": "positive",
        }

    normalized = raw_labels.map(label_map)
    unknown = sorted(set(raw_labels[normalized.isna()].unique()))
    if unknown:
        raise ValueError(f"Unsupported sentiment labels in CSV: {unknown[:10]}")

    data["sentiment"] = normalized
    data = data.loc[data["review_text"].str.strip().ne(""), ["review_text", "sentiment"]].reset_index(drop=True)
    if data.empty:
        raise ValueError("CSV contains no usable text and sentiment rows.")
    return data


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate sentiment models from a CSV dataset.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "customer_reviews.csv",
        help="CSV file with a text column and a sentiment/label column.",
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        help="Optional path to save the best trained model and TF-IDF vectorizer.",
    )
    args = parser.parse_args()

    df = load_dataset(args.data)
    print(f"Loaded {len(df)} reviews. Class distribution:\n{df['sentiment'].value_counts()}\n")
    class_labels = [label for label in ("positive", "neutral", "negative") if label in set(df["sentiment"])]
    if "neutral" not in class_labels:
        print("This dataset has binary labels; no neutral examples are available for training.\n")

    # Preprocessing (using only review_text to avoid target leakage from rating)
    df["clean_text"] = df["review_text"].apply(preprocess_review)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df["clean_text"],
        df["sentiment"],
        test_size=0.20,
        random_state=42,
        stratify=df["sentiment"],
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=2500,
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(X_train_raw)
    X_test = vectorizer.transform(X_test_raw)
    print(f"TF-IDF Vocabulary Size: {len(vectorizer.vocabulary_)} terms\n")

    models = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=1.0),
        "Complement Naive Bayes": ComplementNB(alpha=0.8),
        "Logistic Regression (L2)": LogisticRegression(C=2.0, max_iter=1000, random_state=42),
        "Linear SVM (One-vs-Rest)": LinearSVC(C=1.0, random_state=42),
    }

    min_train_class_count = int(y_train.value_counts().min())
    run_cross_validation = len(y_train) <= 50_000 and min_train_class_count >= 5
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    if not run_cross_validation:
        print("Skipping 5-fold cross-validation for this dataset size; using the stratified holdout set for evaluation.\n")

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        macro_f1 = f1_score(y_test, preds, average="macro")
        cv_f1 = None
        if run_cross_validation:
            cv_scores = cross_validate(model, X_train, y_train, cv=cv, scoring="f1_macro")
            cv_f1 = float(cv_scores["test_score"].mean())

        print("=" * 65)
        print(f"Model: {name}")
        cv_result = f" | 5-Fold CV F1: {cv_f1:.4f}" if cv_f1 is not None else ""
        print(f"Test Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f}{cv_result}")
        print(f"Confusion Matrix (rows=True, cols=Pred {class_labels}):")
        print(confusion_matrix(y_test, preds, labels=class_labels))
        print("\nClassification Report:")
        print(classification_report(y_test, preds, labels=class_labels, target_names=class_labels, digits=4, zero_division=0))
        results.append({"name": name, "model": model, "accuracy": acc, "macro_f1": macro_f1})

    if args.model_output:
        best = max(results, key=lambda result: (result["macro_f1"], result["accuracy"]))
        args.model_output.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"model": best["model"], "vectorizer": vectorizer, "class_labels": class_labels},
            args.model_output,
        )
        print(f"\nSaved best model ({best['name']}) to {args.model_output}")


if __name__ == "__main__":
    main()
