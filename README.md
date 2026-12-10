# Inbox Guard — SMS Spam Detection

A small machine-learning demo that classifies SMS text as likely **spam** or **ham** (not spam). It turns the notebook experiment into a shareable Streamlit web app with a responsive interface, sample messages, confidence estimates, and privacy-conscious session-only processing.

## Run locally

Python 3.9+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. The app reads `sms_spam_500_text_class_unclean.csv` from the repository root and trains its TF-IDF + Multinomial Naive Bayes pipeline when it starts.

## Publish it on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) with GitHub and authorize repository access.
3. Choose **Create app**, select `sindhujanaragam/SMS-Spam-Detection`, branch `main`, and main file path `app.py`.
4. Deploy. Streamlit installs the dependencies from `requirements.txt`.
5. Share the generated `*.streamlit.app` URL.

The repository is prepared for deployment, but the app is not publicly hosted until an owner deploys it through a hosting provider account.

## Model and limitations

The app trains on the repository's `sms_spam_500_text_class_unclean.csv` using TF-IDF word features and Multinomial Naive Bayes. The data is small and contains repeated/simple examples, so the model's confidence is not a calibrated probability and results may not generalize to real-world messages. Treat results as a learning/demo aid, not a security guarantee; verify senders and links independently. The app does not save submitted messages to a database.

The original notebook, datasets, and experiment remain in the repository.
