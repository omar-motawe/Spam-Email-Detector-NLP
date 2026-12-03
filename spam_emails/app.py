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

st.set_page_config(page_title="Email Spam Classifier", layout="centered")

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background-color: #11161d;
    background-image: radial-gradient(#26303f 1.1px, transparent 1.1px);
    background-size: 22px 22px;
    color: #f1f5f9;
}
[data-testid="stHeader"] { background: transparent; }
.block-container {
    max-width: 720px;
    padding-top: 2.8rem;
    padding-bottom: 2.5rem;
}
.header-box {
    background: #18202c;
    border: 1px solid #2d3748;
    border-radius: 14px;
    padding: 24px 28px;
    margin-bottom: 18px;
    box-shadow: 0 6px 16px rgba(0, 0, 0, 0.25);
    text-align: center;
}
.pill {
    display: inline-block;
    background: rgba(59, 130, 246, 0.15);
    color: #60a5fa;
    border: 1px solid rgba(59, 130, 246, 0.35);
    font-size: 11.5px;
    font-weight: 600;
    padding: 3px 12px;
    border-radius: 999px;
    letter-spacing: 0.5px;
    margin-bottom: 8px;
}
.stTextArea textarea {
    background-color: #18202c !important;
    color: #f8fafc !important;
    border: 1.5px solid #334155 !important;
    border-radius: 10px !important;
    font-size: 14.5px !important;
}
.stTextArea textarea:focus {
    background-color: #1e293b !important;
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.2) !important;
}
div.stButton > button[kind="primary"] {
    background-color: #2563eb;
    color: #ffffff;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    padding: 0.55rem 1rem;
    box-shadow: 0 4px 10px rgba(37, 99, 235, 0.3);
}
div.stButton > button[kind="primary"]:hover {
    background-color: #1d4ed8;
}
div.stButton > button[kind="secondary"] {
    background-color: #18202c;
    color: #cbd5e1;
    border: 1px solid #334155;
    border-radius: 8px;
    font-weight: 500;
}
div.stButton > button[kind="secondary"]:hover {
    background-color: #243042;
    border-color: #475569;
    color: #ffffff;
}
.res-spam {
    background: rgba(220, 38, 38, 0.14);
    border: 1px solid rgba(248, 113, 113, 0.35);
    border-left: 5px solid #ef4444;
    color: #fecaca;
    padding: 16px 18px;
    border-radius: 10px;
}
.res-ham {
    background: rgba(22, 163, 74, 0.14);
    border: 1px solid rgba(74, 222, 128, 0.35);
    border-left: 5px solid #22c55e;
    color: #bbf7d0;
    padding: 16px 18px;
    border-radius: 10px;
}
.metrics-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-top: 14px;
}
.metric-card {
    background: #18202c;
    border: 1px solid #2d3748;
    border-radius: 10px;
    padding: 14px 16px;
    text-align: center;
}
.metric-title {
    font-size: 12.5px;
    font-weight: 600;
    color: #94a3b8;
    margin-bottom: 4px;
}
.metric-value {
    font-size: 22px;
    font-weight: 700;
    color: #f8fafc;
}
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
    return re.sub(r"http\S+|www\S+|\d+", "", " ".join(tokens))

@st.cache_resource
def load_ai_models():
    model = load_model(os.path.join(BASE_DIR, "emails.keras"))
    vectorizer = joblib.load(os.path.join(BASE_DIR, "tfidf_vectorizer.pkl"))
    return model, vectorizer

model, tfidf_vectorizer = load_ai_models()

st.markdown("""
<div class="header-box">
    <span class="pill">NLP & DEEP LEARNING MODEL</span>
    <h2 style="margin:2px 0 6px 0; font-weight:700; color:#f8fafc;">Email Spam Classifier</h2>
    <p style="color:#94a3b8; font-size:14.5px; margin:0;">
        Automated detection of spam and phishing messages using TF-IDF & Neural Networks
    </p>
</div>
""", unsafe_allow_html=True)

if "input_text" not in st.session_state:
    st.session_state.input_text = ""

c1, c2, c3 = st.columns([1, 1, 1])
if c1.button("Try Spam Sample", use_container_width=True):
    st.session_state.input_text = "URGENT: You won a $1,000,000 cash prize. Send your bank details now at http://claim-now.com."
if c2.button("Try Normal Sample", use_container_width=True):
    st.session_state.input_text = "Hi team, our weekly sync is moved to 11:00 AM tomorrow. Please review the code before joining."
if c3.button("Clear", use_container_width=True):
    st.session_state.input_text = ""

user_message = st.text_area(
    "Message",
    value=st.session_state.input_text,
    height=150,
    label_visibility="collapsed",
    placeholder="Paste any email or SMS text here to check if it is Spam or Safe..."
)

analyze_btn = st.button("Scan Message", type="primary", use_container_width=True)

if analyze_btn:
    if not user_message.strip():
        st.warning("Please enter or select a message first.")
    else:
        t0 = time.perf_counter()
        cleaned = preprocess_text(user_message)
        vec = tfidf_vectorizer.transform([cleaned]).toarray()
        prob = float(model.predict(vec, verbose=0)[0][0])
        ms = (time.perf_counter() - t0) * 1000

        is_spam = prob >= 0.5
        conf = prob if is_spam else (1.0 - prob)

        st.markdown("<br>", unsafe_allow_html=True)
        if is_spam:
            st.markdown('<div class="res-spam"><b>Spam Detected</b> — This message matches promotional spam or phishing patterns.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="res-ham"><b>Not Spam (Safe Message)</b> — No suspicious or spam indicators detected.</div>', unsafe_allow_html=True)

        st.progress(min(max(conf, 0.0), 1.0))

        st.markdown(f"""
        <div class="metrics-row">
            <div class="metric-card">
                <div class="metric-title">Confidence</div>
                <div class="metric-value">{conf * 100:.1f}%</div>
            </div>
            <div class="metric-card">
                <div class="metric-title">Tokens Analyzed</div>
                <div class="metric-value">{len(cleaned.split())}</div>
            </div>
            <div class="metric-card">
                <div class="metric-title">Scan Time</div>
                <div class="metric-value">{ms:.0f} ms</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

st.markdown('<p style="text-align:center; color:#64748b; font-size:12.5px; margin-top:36px;">Developed by Omar Abdallh Motawe</p>', unsafe_allow_html=True)
