# Inbox Guard — SMS Spam Detection

A small ML-powered web app that classifies SMS text as likely **spam** or **ham**.

## Live demo

https://sms-spam-detection-jmc5ln90e-sindhu-ff9f.vercel.app

## Features

- Responsive SMS spam-checking interface
- TF-IDF + Multinomial Naive Bayes prediction
- Spam, ham, or uncertain result states
- Model confidence display
- Example messages for quick testing
- Flask API endpoint at `/api/predict`

## Technologies Used

- Python
- Flask
- Pandas
- Scikit-learn
- HTML, CSS, and JavaScript
- Vercel

## Deploy on Vercel

1. Push this repository to GitHub.
2. In [Vercel](https://vercel.com/), choose **Add New → Project** and import `sindhujanaragam/SMS-Spam-Detection`.
3. Keep the project root at the repository root.
4. Select **Other** as the framework preset and clear custom build or output directories.
5. Deploy.

Vercel uses `vercel.json` to run `app.py` as a Python function. The entrypoint exports the Flask WSGI application as `app`.

## Run locally

Python 3.9+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open [http://localhost:5000](http://localhost:5000). The app trains a TF-IDF + Multinomial Naive Bayes model from `sms_spam_500_text_class_unclean.csv` on first request and reuses it within each running process.

## Model and limitations

The model uses the repository's small SMS dataset. It includes repeated and synthetic examples, so its confidence is not a calibrated probability and performance may not generalize to real-world messages. Treat results as a learning/demo aid, not a security guarantee; verify senders and links independently.

Submitted messages are processed in memory and are not written to a database. Hosting providers may still maintain standard operational logs.

The original Jupyter notebook and datasets remain available in the repository.
