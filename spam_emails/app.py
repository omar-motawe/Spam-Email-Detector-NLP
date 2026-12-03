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

# 1. Page Configuration
st.set_page_config(
    page_title="SpamShield | NLP Threat Classifier",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# 2. Clean Minimalist CSS (GitHub / Linear Dark Style)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    [data-testid="stAppViewContainer"] {
        background-color: #0d1117;
        color: #e6edf3;
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    .block-container {
        padding-top: 2.5rem;
        padding-bottom: 2.5rem;
        max-width: 760px;
    }
    .stTextArea textarea {
        background-color: #161b22 !important;
        color: #e6edf3 !important;
        border: 1px solid #30363d !important;
        border-radius: 8px !important;
        font-size: 14px !important;
        line-height: 1.6 !important;
    }
    .stTextArea textarea:focus {
        border-color: #58a6ff !important;
        box-shadow: 0 0 0 1px #58a6ff !important;
    }
    div.stButton > button[kind="primary"] {
        background-color: #238636;
        color: #ffffff;
        border: 1px solid rgba(240, 246, 252, 0.1);
        border-radius: 6px;
        font-weight: 500;
        padding: 0.5rem 1rem;
        transition: 0.15s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #2ea043;
    }
    div.stButton > button[kind="secondary"] {
        background-color: #21262d;
        color: #c9d1d9;
        border: 1px solid #30363d;
        border-radius: 6px;
        font-size: 13px;
    }
    div.stButton > button[kind="secondary"]:hover {
        background-color: #30363d;
        border-color: #8b949e;
    }
    .result-card {
        padding: 18px 20px;
        border-radius: 8px;
        margin-top: 16px;
        border: 1px solid;
    }
    .result-spam {
        background-color: rgba(248, 81, 73, 0.1);
        border-color: rgba(248, 81, 73, 0.4);
        color: #ff7b72;
    }
    .result-ham {
        background-color: rgba(46, 160, 67, 0.1);
        border-color: rgba(46, 160, 67, 0.4);
        color: #3fb950;
    }
    .subtitle {
        color: #8b949e;
        font-size: 15px;
        margin-top: -10px;
        margin-bottom: 24px;
    }
    .footer {
        margin-top: 48px;
        padding-top: 16px;
        border-top: 1px solid #21262d;
        color: #8b949e;
        font-size: 13px;
        display: flex;
        justify-content: space-between;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# 3. Load NLTK resources silently
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 4. Preprocessing pipeline
def preprocess_text(text):
    tokens = word_tokenize(text.lower())
    tokens = [token for token in tokens if token not in string.punctuation]
    stop_words = set(stopwords.words("english"))
    tokens = [token for token in tokens if token not in stop_words]
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(token) for token in tokens]
    cleaned = " ".join(tokens)
    cleaned = re.sub(r"http\S+|www\S+", "", cleaned)
    cleaned = re.sub(r"\d+", "", cleaned)
    return cleaned

# 5. Load model & vectorizer once
@st.cache_resource
def load_ai_models():
    model = load_model(os.path.join(BASE_DIR, "emails.keras"))
    vectorizer = joblib.load(os.path.join(BASE_DIR, "tfidf_vectorizer.pkl"))
    return model, vectorizer

model, tfidf_vectorizer = load_ai_models()

# --- Header ---
st.markdown("### SpamShield Classifier")
st.markdown(
    '<p class="subtitle">Deep Learning & TF-IDF NLP Engine for Email and SMS Threat Detection</p>',
    unsafe_allow_html=True,
)

# Session state for quick sample loading
if "input_text" not in st.session_state:
    st.session_state.input_text = ""

# Quick sample buttons
col_s1, col_s2, col_s3 = st.columns([1, 1, 2])
with col_s1:
    if st.button("Load Spam Sample", use_container_width=True):
        st.session_state.input_text = (
            "URGENT: Your account has been selected for a $5,000 cash reward. "
            "Verify your banking details now at http://claim-prize-now.com before offer expires."
        )
with col_s2:
    if st.button("Load Normal Sample", use_container_width=True):
        st.session_state.input_text = (
            "Hi team, please review the updated dataset and push your changes to the main repository "
            "before tomorrow's 10:00 AM sync."
        )

# Text input area
user_message = st.text_area(
    "Message Content",
    value=st.session_state.input_text,
    height=150,
    placeholder="Paste email body or SMS message here for classification...",
    label_visibility="collapsed",
)

# Action button
analyze_btn = st.button("Run Classification", type="primary", use_container_width=True)

# --- Inference & Results ---
if analyze_btn:
    if not user_message.strip():
        st.warning("Please enter or load a message before running classification.")
    else:
        start_time = time.perf_counter()
        cleaned_msg = preprocess_text(user_message)
        vectorized_msg = tfidf_vectorizer.transform([cleaned_msg]).toarray()
        prediction_prob = float(model.predict(vectorized_msg, verbose=0)[0][0])
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        is_spam = prediction_prob >= 0.5
        confidence = prediction_prob if is_spam else (1.0 - prediction_prob)

        if is_spam:
            st.markdown(
                f"""
                <div class="result-card result-spam">
                    <div style="font-weight: 600; font-size: 16px;">Spam Detected</div>
                    <div style="font-size: 13px; color: #c9d1d9; margin-top: 4px;">
                        This message exhibits linguistic patterns typical of unsolicited or phishing content.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-card result-ham">
                    <div style="font-weight: 600; font-size: 16px;">Legitimate Message (Ham)</div>
                    <div style="font-size: 13px; color: #c9d1d9; margin-top: 4px;">
                        No malicious or promotional spam indicators were detected in this text.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

        # Technical metrics row
        m1, m2, m3 = st.columns(3)
        m1.metric("Confidence Score", f"{confidence * 100:.1f}%")
        m2.metric("Extracted Tokens", f"{len(cleaned_msg.split())}")
        m3.metric("Inference Time", f"{elapsed_ms:.0f} ms")

        st.progress(min(max(confidence, 0.0), 1.0))

# --- Minimal Footer ---
st.markdown(
    """
    <div class="footer">
        <span>Built by Omar Abdallh Motawe</span>
        <span>Architecture: TF-IDF + Keras ANN</span>
    </div>
    """,
    unsafe_allow_html=True,
)
