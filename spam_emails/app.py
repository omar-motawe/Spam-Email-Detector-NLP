import base64
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
import os
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# مثال للتحميل من نفس فولدر app.py
model = joblib.load(os.path.join(BASE_DIR, 'اسم_ملف_الموديل.pkl'))
vectorizer = joblib.load(os.path.join(BASE_DIR, 'اسم_ملف_الفيكتورايزر.pkl'))

# 1. إعدادات الصفحة (لازم تفضل أول أمر بيترسم في Streamlit)
st.set_page_config(
    page_title="Spam Email Detector - Omar Motawe",
    page_icon="📧",
    layout="centered",
    initial_sidebar_state="expanded",
)

# تحميل ملفات NLTK المطلوبة لتنظيف النصوص
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)


# 2. دالة سحرية لفرش الصورة في خلفية الموقع كله
def set_full_background(image_file):
    if os.path.exists(image_file):
        with open(image_file, "rb") as f:
            img_data = f.read()
        b64_encoded = base64.b64encode(img_data).decode()
        style = f"""
            <style>
            .stApp {{
                background-image: url(data:image/png;base64,{b64_encoded});
                background-size: cover;
                background-position: center;
                background-repeat: no-repeat;
                background-attachment: fixed;
            }}
            </style>
        """
        st.markdown(style, unsafe_allow_html=True)


# تشغيل الخلفية بصورة omar.jpg
set_full_background("omar.jpg")


# 3. نفس دالة تنظيف النصوص اللي استخدمتها في التدريب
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


# 4. تحميل النموذج والمحول النصي
@st.cache_resource
def load_ai_models():
    model = load_model("emails.keras")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer


model, tfidf_vectorizer = load_ai_models()

# --- القائمة الجانبية (Sidebar) ---
with st.sidebar:
    st.markdown("### 👨‍💻 مطور النظام (Developer)")

    # التحقق من وجود صورة omar.jpg لعرضها في القائمة الجانبية
    if os.path.exists("omar.jpg"):
        st.image("omar.jpg", width=180)

    st.markdown("#### **Omar Abdallh Motawe**")
    st.caption("AI & Deep Learning Developer 🚀")
    st.markdown("---")
    st.write("📌 **عن المشروع:**")
    st.write(
        "نظام ذكي لكشف البريد المزعج (Spam) مبني باستخدام شبكات عميقة (Neural Networks) بدقة تتعدى **95%**."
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
            # تنظيف وتحويل النص
            cleaned_msg = preprocess_text(user_message)
            vectorized_msg = tfidf_vectorizer.transform([cleaned_msg]).toarray()

            # التوقع بالنموذج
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
                    f"**نسبة التأكد:** `{(1 - prediction_prob) * 100:.1f}%` أن الرسالة آمنة."
                )

# --- فوتر سفلي احترافي (Footer) ---
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray; font-size: 14px;'>
        Developed with ❤️ by <b>Omar Abdallh Motawe</b> | Deep Learning & NLP Project
    </div>
    """,
    unsafe_allow_html=True,
)
