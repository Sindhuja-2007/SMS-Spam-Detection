# Inbox Guard — SMS Spam Detection

A small ML-powered web app that classifies SMS text as likely **spam** or **ham**. The project includes a responsive web UI and a Flask API, ready for Vercel deployment.

## Deploy on Vercel

1. Push this repository to GitHub.
2. In [Vercel](https://vercel.com/), choose **Add New → Project** and import `sindhujanaragam/SMS-Spam-Detection`.
3. Keep the project root at the repository root. Vercel uses `vercel.json` to build `app.py` as a Python function; do not set a separate build or output directory.
4. Click **Deploy**. The project includes the Python dependencies in `requirements.txt` and the training CSV in the repository.
5. Open the Vercel URL. The home page and `/api/predict` endpoint are served by the Flask app.

For an existing Vercel project, go to **Settings → General → Framework Preset**, select **Other**, clear any custom build/output directory overrides, and redeploy from the latest commit. The entrypoint `app.py` exports the Flask WSGI application as `app`, which is what Vercel's Python runtime needs. Don't configure the project as a Streamlit app.

## Run locally

Python 3.9+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python app.py
```

Then open [http://localhost:5000](http://localhost:5000). The app trains a TF-IDF + Multinomial Naive Bayes model from `sms_spam_500_text_class_unclean.csv` on first request and reuses it within each running process.

## Model and limitations

The model uses the repository's small SMS dataset. It includes repeated and synthetic examples, so its confidence is not a calibrated probability and performance may not generalize to real-world messages. Treat results as a learning/demo aid, not a security guarantee; verify senders and links independently. Submitted messages are processed in memory and are not written to a database. Hosting providers may still maintain standard operational logs.

The original Jupyter notebook and datasets remain available in the repository.
