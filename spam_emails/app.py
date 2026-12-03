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

st.set_page_config(page_title="SpamShield AI", layout="centered")

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at 50% 0%, #1e293b 0%, #0f172a 45%, #090d16 100%);
    color: #f8fafc;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 720px; padding-top: 3rem; }
.glass-box {
    background: rgba(30, 41, 59, 0.45);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-radius: 14px;
    padding: 24px;
    margin-bottom: 18px;
}
.stTextArea textarea {
    background: rgba(15, 23, 42, 0.7) !important;
    color: #f1f5f9 !important;
    border: 1px solid rgba(148, 163, 184, 0.25) !important;
    border-radius: 10px !important;
}
div.stButton > button[kind="primary"] {
    background: #f8fafc;
    color: #0f172a;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}
div.stButton > button[kind="primary"]:hover { background: #e2e8f0; }
div.stButton > button[kind="secondary"] {
    background: rgba(30, 41, 59, 0.6);
    color: #cbd5e1;
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 8px;
}
.res-spam { background: rgba(239, 68, 68, 0.12); border: 1px solid rgba(239, 68, 68, 0.35); color: #fca5a5; padding: 16px; border-radius: 10px; }
.res-ham { background: rgba(34, 197, 94, 0.12); border: 1px solid rgba(34, 197, 94, 0.35); color: #86efac; padding: 16px; border-radius: 10px; }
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
<div style="text-align:center; margin-bottom: 24px;">
    <span style="font-size:12px; letter-spacing:1.5px; color:#94a3b8; text-transform:uppercase;">NLP Threat Intelligence</span>
    <h2 style="margin:4px 0; font-weight:700; color:#f8fafc;">SpamShield Classifier</h2>
    <p style="color:#94a3b8; font-size:14px;">Deep Learning inspection engine for email and SMS payloads</p>
</div>
""", unsafe_allow_html=True)

if "input_text" not in st.session_state:
    st.session_state.input_text = ""
c1, c2, c3 = st.columns([1, 1, 1])
if c1.button("Test Spam", use_container_width=True):
    st.session_state.input_text = "URGENT: You won a $1,000,000 cash prize. Send your bank details now at http://claim-now.com."
if c2.button("Test Normal", use_container_width=True):
    st.session_state.input_text = "Hi team, our weekly sync is moved to 11:00 AM tomorrow. Please review the code before joining."
if c3.button("Clear", use_container_width=True):
    st.session_state.input_text = ""
