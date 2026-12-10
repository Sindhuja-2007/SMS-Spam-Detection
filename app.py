from functools import lru_cache
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "sms_spam_500_text_class_unclean.csv"
app = Flask(__name__)


@lru_cache(maxsize=1)
def load_model():
    """Train once per serverless instance and reuse the fitted pipeline."""
    if not DATASET.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET.name}")

    data = pd.read_csv(DATASET, on_bad_lines="skip")
    data.columns = [str(column).strip().lower() for column in data.columns]
    if not {"text", "class"}.issubset(data.columns):
        raise ValueError("The dataset must contain 'text' and 'class' columns.")

    data = data[["text", "class"]].dropna().copy()
    data["text"] = data["text"].astype(str).str.strip()
    data["class"] = data["class"].astype(str).str.strip().str.lower()
    data = data[data["class"].isin(["ham", "spam"]) & data["text"].ne("")]
    if data["class"].nunique() != 2 or len(data) < 4:
        raise ValueError("Not enough valid ham and spam examples to train the model.")

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
            ("classifier", MultinomialNB()),
        ]
    )
    pipeline.fit(data["text"], data["class"])
    return pipeline, len(data), int(data["class"].eq("spam").sum())


@app.get("/")
def home():
    try:
        _, training_rows, spam_rows = load_model()
    except Exception:
        app.logger.exception("Unable to load SMS classification model")
        return "The message checker is temporarily unavailable. Please try again later.", 500
    return render_template("index.html", training_rows=training_rows, spam_rows=spam_rows)


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send the message as JSON: {\"message\": \"...\"}."), 400

    message = payload.get("message")
    if not isinstance(message, str) or not message.strip():
        return jsonify(error="Please enter a message to check."), 400
    message = message.strip()
    if len(message) > 2000:
        return jsonify(error="Messages must be 2,000 characters or fewer."), 400

    try:
        model, _, _ = load_model()
        probabilities = model.predict_proba([message])[0]
        classes = model.named_steps["classifier"].classes_
        predicted = str(classes[probabilities.argmax()])
        confidence = float(probabilities.max())
    except Exception:
        app.logger.exception("SMS prediction failed")
        return jsonify(error="The message could not be checked right now. Please try again."), 500

    if confidence < 0.60:
        title = "Worth a closer look"
        detail = "The model is uncertain. Verify the sender before clicking links or sharing personal information."
    elif predicted == "spam":
        title = "Likely spam"
        detail = "This message resembles spam in the training examples. Be cautious with unexpected links."
    else:
        title = "Likely not spam"
        detail = "This resembles a regular message to the model, but still check the sender and context."

    return jsonify(
        label=predicted,
        title=title,
        detail=detail,
        confidence=round(confidence, 4),
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
