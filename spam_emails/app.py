import os
import re
import string
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model

# 1. إعدادات الصفحة (أول أمر في Streamlit)
st.set_page_config(
    page_title="Spam Email Detector - Omar Motawe",
    page_icon="📧",
    layout="centered",
    initial_sidebar_state="expanded",
)

# 2. خلفية هادية وبسيطة مناسبة لمشروع الذكاء الاصطناعي (بدون صور خارجية)
page_style = """
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
}
[data-testid="stHeader"] {
    background: rgba(0, 0, 0, 0);
}
[data-testid="stMainBlockContainer"] {
    background-color: rgba(15, 23, 42, 0.75);
    padding: 30px;
    border-radius: 15px;
    margin-top: 25px;
    border: 1px solid rgba(255, 255, 255, 0.1);
}
</style>
"""
st.markdown(page_style, unsafe_allow_html=True)

# 3. تحميل ملفات NLTK المطلوبة
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 4. دالة تنظيف النصوص
def preprocess_text(text):
    tokens = word_tokenize(text.lower())
    tokens = [token for token in tokens if token not in string.punctuation]
    stop_words = stopwords.words("english")
    tokens = [token for token in tokens if token not in stop_words]
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(token) for token in tokens]
    preprocessed_text = " ".join(tokens)
    preprocessed_text = re.sub(r"http\S+|www\S+", "", preprocessed_text)
    preprocessed_text = re.sub(r"\d+", "", preprocessed_text)
    return preprocessed_text

# 5. تحميل النموذج والمحول النصي مرة واحدة بالمسار الصحيح
@st.cache_resource
def load_ai_models():
    model = load_model(os.path.join(BASE_DIR, "emails.keras"))
    vectorizer = joblib.load(os.path.join(BASE_DIR, "tfidf_vectorizer.pkl"))
    return model, vectorizer

model, tfidf_vectorizer = load_ai_models()

# --- القائمة الجانبية (Sidebar) ---
with st.sidebar:
    st.markdown("### 👨‍💻 مطور النظام (Developer)")
    st.markdown("#### **Omar Abdallh Motawe**")
    st.caption("AI & Deep Learning Developer 🚀")
    st.markdown("---")
    st.write("📌 **عن المشروع:**")
    st.write(
        "نظام ذكي لكشف البريد المزعج (Spam) مبني باستخدام الشبكات العصبية الاصطناعية (Deep Learning) بدقة تتعدى **95%**."
    )
    st.markdown("---")
    st.caption("© 2026 All Rights Reserved")

# --- الصفحة الرئيسية ---
st.title("📧 نظام كشف البريد المزعج (Spam Detector)")
st.markdown("#### *بدعم الشبكات العصبية الاصطناعية (Artificial Neural Networks)*")
st.write(
    "قم بكتابة أو لصق نص الرسالة بالأسفل لفحص ما إذا كانت رسالة عادية (Ham) أم مزعجة (Spam)."
)

# مربع كتابة الرسالة
user_message = st.text_area(
    "💬 نص الرسالة (Message Text):",
    height=140,
    placeholder="ex: Call now to get your free prize of one million dollars...",
)

# زرار الفحص
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    check_btn = st.button("🔍 فحص الرسالة بالذكاء الاصطناعي", use_container_width=True)

if check_btn:
    if user_message.strip() == "":
        st.warning("⚠️ الرجاء إدخال نص الرسالة أولاً!")
    else:
        with st.spinner("⚡ جاري تحليل الأنماط اللغوية للرسالة..."):
            cleaned_msg = preprocess_text(user_message)
            vectorized_msg = tfidf_vectorizer.transform([cleaned_msg]).toarray()

            prediction_prob = model.predict(vectorized_msg, verbose=0)[0][0]
            prediction_class = np.round(prediction_prob)

            st.markdown("---")
            if prediction_class == 1:
                st.error("🚨 **تنبيه: هذه الرسالة مزعجة (Spam Email / SMS)**")
                st.write(
                    f"**نسبة التأكد:** `{prediction_prob * 100:.1f}%` أن الرسالة مزعجة."
                )
            else:
                st.success("✅ **هذه الرسالة عادية وآمنة (Ham / Normal Message)**")
                st.write(
                    f"**نسبة التأكد:** `{(1 - prediction_prob) * 100:.1f}%` أن الرسالة
