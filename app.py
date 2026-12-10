from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).parent
DATASET = ROOT / "sms_spam_500_text_class_unclean.csv"
SAMPLES = {
    "Everyday message": "Hey, are we still meeting for dinner tonight?",
    "Prize notification": "Congratulations! You have won a gift card. Click here to claim now!",
    "Work update": "Please review the attached file and let me know.",
}

st.set_page_config(
    page_title="Inbox Guard · SMS checker",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
      :root { --ink:#17221e; --muted:#6d7b75; --green:#087f5b; --mint:#e7f6ef; }
      html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
      .stApp { background:linear-gradient(180deg,#f7faf8 0%,#f2f7f4 100%); color:var(--ink); }
      .block-container { max-width:1100px; padding-top:1.6rem; padding-bottom:3rem; }
      [data-testid="stHeader"] { background:transparent; }
      #MainMenu, footer { visibility:hidden; }
      .brand { display:flex; align-items:center; gap:11px; font-family:Manrope,sans-serif; font-weight:800; font-size:1.08rem; letter-spacing:-.04em; }
      .brand-mark { width:38px; height:38px; border-radius:13px; display:grid; place-items:center; background:#dff4e9; font-size:20px; }
      .eyebrow { color:#07805b; font-size:.75rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; margin:0 0 12px; }
      .hero-title { font-family:Manrope,sans-serif; font-size:clamp(2.4rem,5vw,4.35rem); line-height:1.04; letter-spacing:-.065em; color:#15221c; font-weight:800; margin:0; max-width:720px; }
      .hero-title span { color:#07805b; }
      .hero-copy { max-width:590px; color:#627169; font-size:1.05rem; line-height:1.7; margin-top:17px; }
      .panel { background:#fff; border:1px solid #e4ece7; border-radius:22px; padding:24px; box-shadow:0 12px 34px rgba(28,55,42,.045); }
      .panel-title { font-family:Manrope,sans-serif; font-weight:800; font-size:1.05rem; letter-spacing:-.03em; margin-bottom:5px; }
      .panel-subtitle { color:#75817b; font-size:.89rem; margin-bottom:18px; }
      .trust { color:#6f7e75; font-size:.82rem; padding:12px 15px; border-radius:12px; background:#f5f8f6; margin-top:14px; }
      .metric-card { background:#fff; border:1px solid #e4ece7; border-radius:18px; padding:18px 20px; min-height:100px; }
      .metric-label { color:#738078; font-size:.79rem; font-weight:600; }
      .metric-value { font-family:Manrope,sans-serif; color:#18251e; font-size:1.45rem; font-weight:800; margin-top:5px; letter-spacing:-.04em; }
      .result-card { border-radius:18px; padding:21px 23px; margin-top:18px; }
      .result-spam { background:#fff1ef; border:1px solid #ffd9d3; }
      .result-ham { background:#eaf7ef; border:1px solid #ccebd8; }
      .result-review { background:#fff8e8; border:1px solid #f3e2b4; }
      .result-label { font-family:Manrope,sans-serif; font-size:1.35rem; font-weight:800; letter-spacing:-.04em; }
      .result-note { color:#58665e; font-size:.9rem; margin-top:5px; }
      .stTextArea textarea { border-radius:14px; border:1px solid #dfe8e2; background:#fbfdfb; font-size:1rem; padding:14px; }
      .stTextArea textarea:focus { border-color:#07805b; box-shadow:0 0 0 2px #d4eee2; }
      .stButton button[kind="primary"] { border:0; border-radius:12px; font-weight:700; background:#087f5b; min-height:47px; }
      .stButton button[kind="primary"]:hover { background:#066c4d; }
      div[data-testid="stSelectbox"] > label { color:#55635b; font-weight:600; }
      .section-label { font-family:Manrope,sans-serif; font-weight:800; font-size:1.12rem; letter-spacing:-.04em; margin:24px 0 12px; }
      .footer { color:#89948e; text-align:center; font-size:.8rem; padding-top:30px; }
      @media (max-width: 700px) { .block-container { padding:1rem 1rem 2rem; } .panel { padding:18px; } }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Preparing the message checker…")
def load_model():
    if not DATASET.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET.name}")

    data = pd.read_csv(DATASET, on_bad_lines="skip")
    data.columns = [str(column).strip().lower() for column in data.columns]
    if not {"text", "class"}.issubset(data.columns):
        raise ValueError("The dataset must contain 'text' and 'class' columns.")

    data = data[["text", "class"]].dropna()
    data["text"] = data["text"].astype(str).str.strip()
    data["class"] = data["class"].astype(str).str.strip().str.lower()
    data = data[data["class"].isin(["ham", "spam"]) & data["text"].ne("")]
    if data["class"].nunique() != 2 or len(data) < 4:
        raise ValueError("Not enough valid ham and spam examples to train the model.")

    classifier = Pipeline(
        [
            ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
            ("model", MultinomialNB()),
        ]
    )
    classifier.fit(data["text"], data["class"])
    return classifier, len(data), int(data["class"].eq("spam").sum())


try:
    model, training_rows, spam_rows = load_model()
except Exception as error:
    st.error(f"The checker could not start: {error}")
    st.stop()

st.markdown(
    '<div class="brand"><div class="brand-mark">🛡️</div>Inbox Guard</div>',
    unsafe_allow_html=True,
)
st.write("")

hero_left, hero_right = st.columns([1.5, 1], vertical_alignment="center")
with hero_left:
    st.markdown('<div class="eyebrow">A calmer, safer inbox</div>', unsafe_allow_html=True)
    st.markdown(
        '<h1 class="hero-title">Know what’s in your <span>message.</span></h1>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="hero-copy">Paste an SMS and get a quick machine-learning signal on whether it looks like spam. Simple, private, and ready in a moment.</p>',
        unsafe_allow_html=True,
    )
with hero_right:
    st.markdown(
        '<div class="panel"><div class="panel-title">Built for a quick check</div>'
        '<div class="panel-subtitle">A lightweight text classifier, right in your browser.</div>'
        '<div style="font-size:.92rem;line-height:1.9;color:#526159">'
        '<div>✦ &nbsp;Instant message screening</div><div>✦ &nbsp;Clear confidence estimate</div>'
        '<div>✦ &nbsp;No account or message history</div></div></div>',
        unsafe_allow_html=True,
    )

st.write("")
left, right = st.columns([1.13, .87], gap="large")
with left:
    st.markdown('<div class="panel-title">Check a message</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-subtitle">Paste the text exactly as it appeared.</div>', unsafe_allow_html=True)
    sample_choice = st.selectbox("Try an example", ["Choose an example…", *SAMPLES.keys()])
    if sample_choice in SAMPLES and st.session_state.get("last_sample") != sample_choice:
        st.session_state["message_input"] = SAMPLES[sample_choice]
        st.session_state["last_sample"] = sample_choice
    st.session_state.setdefault("message_input", "")
    message = st.text_area(
        "SMS message",
        key="message_input",
        height=160,
        max_chars=2000,
        placeholder="Example: You have won a prize! Click here to claim…",
        label_visibility="collapsed",
    )
    st.caption(f"{len(message)} / 2,000 characters")
    check = st.button("Check message  →", type="primary", use_container_width=True)
    st.markdown(
        '<div class="trust">🔒 &nbsp;Your message is used for this check only; this app does not save it.</div>',
        unsafe_allow_html=True,
    )
    if check:
        if not message.strip():
            st.warning("Add a message first, then run the check.")
        else:
            predicted = model.predict([message.strip()])[0]
            probabilities = model.predict_proba([message.strip()])[0]
            confidence = float(max(probabilities))
            if confidence < 0.60:
                style, title = "result-review", "Worth a closer look"
                detail = "The model is uncertain. Avoid clicking links or sharing personal information until you verify the sender."
            elif predicted == "spam":
                style, title = "result-spam", "Likely spam"
                detail = "This message has patterns associated with spam in the training examples. Don’t follow unexpected links."
            else:
                style, title = "result-ham", "Likely not spam"
                detail = "This looks more like a regular message to the model, but still check the sender and context."
            st.session_state["classification"] = (style, title, detail, confidence)

    if "classification" in st.session_state:
        style, title, detail, confidence = st.session_state["classification"]
        st.markdown(
            f'<div class="result-card {style}"><div class="result-label">{title}</div>'
            f'<div class="result-note">{detail}</div>'
            f'<div class="result-note" style="margin-top:12px"><b>Model confidence:</b> {confidence:.0%}</div></div>',
            unsafe_allow_html=True,
        )

with right:
    st.markdown('<div class="section-label">Under the hood</div>', unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Training examples</div><div class="metric-value">{training_rows:,}</div></div>',
            unsafe_allow_html=True,
        )
    with b:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Spam examples</div><div class="metric-value">{spam_rows:,}</div></div>',
            unsafe_allow_html=True,
        )
    st.write("")
    st.markdown(
        '<div class="panel"><div class="panel-title">How it works</div>'
        '<div class="panel-subtitle">A transparent, small-footprint ML pipeline.</div>'
        '<div style="color:#526159;font-size:.9rem;line-height:1.8">'
        '<b>01</b> &nbsp;Message text is converted into TF-IDF features.<br>'
        '<b>02</b> &nbsp;Naive Bayes estimates spam vs. ham patterns.<br>'
        '<b>03</b> &nbsp;The result and confidence are shown here.</div>'
        '<div class="trust">This is an educational demo trained on a small dataset, not a security guarantee. Never rely on it alone to decide whether a message is safe.</div></div>',
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="footer">Inbox Guard · An educational SMS spam detection demo</div>',
    unsafe_allow_html=True,
)
