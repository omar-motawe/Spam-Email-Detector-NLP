import os
import re
import string
import time
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model

st.set_page_config(page_title="SpamShield Console", layout="wide")

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background-color: #f1f5f9; color: #0f172a; }
[data-testid="column"] { background-color: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 20px !important; }
.nav { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 14px 20px; margin-bottom: 18px; display: flex; justify-content: space-between; align-items: center; }
.card-spam { background: #fef2f2; border-left: 4px solid #dc2626; color: #991b1b; padding: 15px; border-radius: 8px; margin-bottom: 12px; }
.card-ham { background: #f0fdf4; border-left: 4px solid #16a34a; color: #166534; padding: 15px; border-radius: 8px; margin-bottom: 12px; }
.card-idle { background: #f8fafc; border-left: 4px solid #64748b; color: #334155; padding: 15px; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def preprocess_text(text):
    tokens = word_tokenize(text.lower())
    tokens = [t for t in tokens if t not in string.punctuation]
    stop_words = set(stopwords.words("english"))
    tokens = [t for t in tokens if t not in stop_words]
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(t) for t in tokens]
    cleaned = re.sub(r"http\S+|www\S+|\d+", "", " ".join(tokens))
    return cleaned

@st.cache_resource
def load_ai_models():
    model = load_model(os.path.join(BASE_DIR, "emails.keras"))
    vectorizer = joblib.load(os.path.join(BASE_DIR, "tfidf_vectorizer.pkl"))
    return model, vectorizer

model, tfidf_vectorizer = load_ai_models()

st.markdown('<div class="nav"><b>SpamShield Console</b><span style="color:#475569;font-size:13px;">TF-IDF + Neural Network</span></div>', unsafe_allow_html=True)

if "input_text" not in st.session_state:
    st.session_state.input_text = ""

left_col, right_col = st.columns([1.1, 1], gap="large")

with left_col:
    st.subheader("1. Message Input")
    b1, b2, b3 = st.columns(3)
    if b1.button("Spam Sample", use_container_width=True):
        st.session_state.input_text = "CONGRATULATIONS! You won a $1,000,000 cash grant. Reply with your bank details immediately at http://claim-now.com."
    if b2.button("Normal Sample", use_container_width=True):
        st.session_state.input_text = "Hi team, our weekly sync is moved to 11:00 AM tomorrow. Please review the pull request before joining."
    if b3.button("Clear", use_container_width=True):
        st.session_state.input_text = ""

    user_message = st.text_area("Message", value=st.session_state.input_text, height=190, label_visibility="collapsed", placeholder="Paste email or SMS text here...")
    analyze_btn = st.button("Analyze Message", type="primary", use_container_width=True)

with right_col:
    st.subheader("2. Classification Telemetry")
    if analyze_btn and user_message.strip():
        t0 = time.perf_counter()
        cleaned = preprocess_text(user_message)
        vec = tfidf_vectorizer.transform([cleaned]).toarray()
        prob = float(model.predict(vec, verbose=0)[0][0])
        ms = (time.perf_counter() - t0) * 1000

        is_spam = prob >= 0.5
        conf = prob if is_spam else (1.0 - prob)

        if is_spam:
            st.markdown('<div class="card-spam"><b>VERDICT: SPAM / MALICIOUS</b><br><small>High probability of unsolicited or phishing content.</small></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="card-ham"><b>VERDICT: LEGITIMATE (HAM)</b><br><small>Matches normal communication patterns.</small></div>', unsafe_allow_html=True)

        st.progress(min(max(conf, 0.0), 1.0))
        m1, m2, m3 = st.columns(3)
        m1.metric("Confidence", f"{conf * 100:.1f}%")
        m2.metric("Tokens", len(cleaned.split()))
        m3.metric("Latency", f"{ms:.0f} ms")
        st.code(cleaned if cleaned else "No valid tokens", language="text")
    elif analyze_btn:
        st.warning("Please enter text first.")
    else:
        st.markdown('<div class="card-idle"><b>Awaiting Input Payload</b><br><small>Load a sample or paste text on the left and click Analyze Message.</small></div>', unsafe_allow_html=True)

st.caption("Engineered by Omar Abdallh Motawe")
