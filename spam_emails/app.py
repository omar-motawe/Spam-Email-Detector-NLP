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

# 1. Page Configuration (Wide layout for Split Dashboard)
st.set_page_config(
    page_title="SpamShield | Threat Intelligence Console",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# 2. Split Dashboard CSS (Clean Slate & Crisp White Panels)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    [data-testid="stAppViewContainer"] {
        background-color: #f1f5f9;
        color: #0f172a;
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2rem;
        max-width: 1180px;
    }
    /* Top Navbar */
    .top-nav {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 14px 22px;
        margin-bottom: 20px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .brand-title {
        font-size: 17px;
        font-weight: 700;
        color: #0f172a;
        letter-spacing: -0.01em;
    }
    .brand-badge {
        background-color: #e0f2fe;
        color: #0369a1;
        font-size: 12px;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 999px;
    }
    /* Column Containers */
    [data-testid="column"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 22px !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .panel-header {
        font-size: 14px;
        font-weight: 600;
        color: #334155;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 14px;
