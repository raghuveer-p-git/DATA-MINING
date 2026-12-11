"""Export a binary sklearn TF-IDF/logistic model for the static browser app."""

import argparse
import json
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression


def main():
    parser = argparse.ArgumentParser(description="Export a trained binary sentiment model for browser inference.")
    parser.add_argument("--model", type=Path, required=True, help="Joblib model bundle from sentiment_analysis_pipeline.py.")
    parser.add_argument("--output", type=Path, required=True, help="JavaScript output file.")
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    model = bundle["model"]
    vectorizer = bundle["vectorizer"]
    classes = [str(label) for label in model.classes_]
    if not isinstance(model, LogisticRegression) or classes != ["negative", "positive"] or model.coef_.shape[0] != 1:
        raise ValueError("Browser export currently requires a binary negative/positive logistic regression model.")

    terms = [None] * len(vectorizer.vocabulary_)
    for term, index in vectorizer.vocabulary_.items():
        terms[index] = term
    if any(term is None for term in terms):
        raise ValueError("The trained vectorizer contains an incomplete vocabulary.")

    payload = {
        "classes": classes,
        "terms": terms,
        "vocabulary": {term: int(index) for term, index in vectorizer.vocabulary_.items()},
        "idf": vectorizer.idf_.tolist(),
        "weights": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
        "preprocessing": {
            "removeStopwords": True,
            "useStemming": True,
            "useNegation": True,
            "useBigrams": True,
            "sublinearTf": True,
            "minDf": 2,
            "maxFeatures": len(terms),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    js = "window.PRETRAINED_SENTIMENT_MODEL = " + json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ) + ";\n"
    args.output.write_text(js, encoding="utf-8")
    print(f"Exported {len(terms)} features to {args.output}")


if __name__ == "__main__":
    main()
