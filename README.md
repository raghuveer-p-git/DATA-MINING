# LexiMine Studio — Customer Review Sentiment Analysis

Use text-mining techniques to classify customer reviews as **positive**, **negative**, or **neutral**. The project applies negation-aware NLP preprocessing, TF-IDF vectorization, and four supervised learning models, with an interactive dashboard and an equivalent Python (`scikit-learn`) pipeline.

---

## Project Structure

```
.
├── index.html                           # Animated interactive dashboard entry point
├── css/
│   └── styles.css                       # Light analytics theme, responsive layout & animations
├── js/
│   ├── dataset.js                       # Browser-ready dataset module (600 reviews)
│   ├── preprocessor.js                  # Noise removal, contractions, Porter Stemmer, NOT_ negation, TF-IDF
│   ├── models.js                        # Multinomial NB, Complement NB, Logistic Regression, Linear SVM + 5-Fold CV
│   ├── charts.js                        # Animated SVG charts (Donut, Monthly Bars, Category Cards, Confidence Gauge)
│   ├── pretrained_sentiment_model.js    # Browser inference weights trained from the supplied binary CSV
│   └── app.js                           # Dashboard controller, live analyzer & CSV upload
├── data/
│   └── customer_reviews.csv             # 600-row multi-category customer reviews dataset
└── python/
    ├── requirements.txt                 # Python dependencies (pandas, scikit-learn, nltk)
    ├── sentiment_analysis_pipeline.py   # CSV training, evaluation & optional model export
    └── export_browser_model.py          # Export a binary logistic model for browser inference
```

---

## Run the Project

### Option 1: Instant Browser Launch (Zero Dependencies)
Simply double-click `index.html` (or open it in Chrome/Edge/Firefox). All 600 reviews, NLP preprocessing, TF-IDF vectorization, model training, 5-fold cross-validation, and live inference run directly in your browser.

### Option 2: Run the Python (`scikit-learn`) Pipeline
```powershell
cd python
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe sentiment_analysis_pipeline.py
```

To train with another labeled CSV, pass its path. The pipeline accepts `review_text` or `SentimentText` with `sentiment` or `label`; binary `0`/`1` labels are interpreted as negative/positive. Large datasets use a stratified holdout evaluation instead of the slower 5-fold cross-validation. Binary datasets cannot train a neutral class.

```powershell
.\.venv\Scripts\python.exe sentiment_analysis_pipeline.py --data "path\to\Sentiment Analysis Dataset.csv" --model-output ".\sentiment_model.joblib"
.\.venv\Scripts\python.exe export_browser_model.py --model ".\sentiment_model.joblib" --output "..\js\pretrained_sentiment_model.js"
```

---

## Features

1. **Dataset (`data/customer_reviews.csv`)**: 600 reviews across 5 product categories (*Electronics, Audio, Home & Kitchen, Software & Apps, Travel & Gear*) with 210 Positive, 195 Neutral, and 195 Negative labels, plus realistic HTML tags, URLs, emojis, contractions, and mixed-polarity reviews.
2. **Target Leakage Prevention**: Star ratings (`rating`) are available for analysis but excluded from classifier inputs.
3. **Preprocessing Pipeline**: Noise/HTML/URL cleaning → Emoticon cue mapping → Contraction expansion → Negation-safe stopword filtering → Porter Stemming → Clause-bounded `NOT_` negation tagging → Sublinear L2-normalized TF-IDF (Unigrams + Bigrams).
4. **Models Compared**:
   - **Multinomial Naive Bayes**
   - **Complement Naive Bayes**
   - **Multinomial Logistic Regression (Softmax + L2)**
   - **Linear SVM (One-vs-Rest Hinge Loss)**
5. **Interactive Workbench Tabs**:
   - *Overview & Analytics*: KPIs, monthly sentiment bars, class distribution, category performance, rating matrix, and recent feedback.
   - *Live Analyzer*: Real-time scoring, token attribution, and a 6-stage preprocessing trace. It defaults to the CSV-trained positive/negative model and retains the three-class model as an option.
   - *Preprocessing Lab*: Toggle stemming, stopwords, negation tagging, bigrams, and retrain live.
   - *Model Arena*: Leaderboard, 5-Fold Stratified Cross-Validation, interactive Confusion Matrix (click cells to inspect reviews), and top learned features.
   - *Dataset Explorer*: Search/filter reviews, inspect misclassifications, or upload a CSV up to 25 MB. Larger datasets can be trained with the Python `--data` option.
