import streamlit as st
import pandas as pd
import os
import re
from datetime import datetime

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

from utils.loader import load_aspek_model, load_sentimen_model
from utils.predictor import predict_aspek, predict_sentimen


# =========================================================
# STREAMLIT CONFIG
# =========================================================
st.set_page_config(
    page_title="Aspect-Based Sentiment Analysis",
    layout="wide"
)

RESULT_DIR = "results"
RESULT_FILE = os.path.join(RESULT_DIR, "hasil_analisis.csv")
os.makedirs(RESULT_DIR, exist_ok=True)

if "page" not in st.session_state:
    st.session_state.page = "input"


# =========================================================
# LOAD MODELS
# =========================================================
@st.cache_resource
def load_all_models():
    aspek_model, aspek_tok, aspek_le = load_aspek_model()
    sent_model, sent_tok, sent_labels = load_sentimen_model()
    return aspek_model, aspek_tok, aspek_le, sent_model, sent_tok, sent_labels


aspek_model, aspek_tok, aspek_le, sent_model, sent_tok, sent_labels = load_all_models()


# =========================================================
# PREPROCESSING
# =========================================================
stemmer = StemmerFactory().create_stemmer()
stopwords = set(StopWordRemoverFactory().get_stop_words())

def preprocess_text(text: str) -> str:
    # Case folding
    text = text.lower()

    # Hapus URL
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Hapus angka & tanda baca
    text = re.sub(r"[^a-z\s]", " ", text)

    # Normalisasi spasi
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenisasi
    tokens = text.split()

    # Stopword removal
    tokens = [t for t in tokens if t not in stopwords]

    # Stemming
    tokens = [stemmer.stem(t) for t in tokens]

    return " ".join(tokens)


# =========================================================
# UTIL FUNCTIONS
# =========================================================
def save_result(text, aspek, conf_aspek, sentimen, conf_sentimen):
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "content": text,
        "aspek": aspek,
        "confidence_aspek": round(conf_aspek, 3),
        "sentimen": sentimen,
        "confidence_sentimen": round(conf_sentimen, 3),
    }

    df_row = pd.DataFrame([row])
    if os.path.exists(RESULT_FILE):
        df_row.to_csv(RESULT_FILE, mode="a", header=False, index=False)
    else:
        df_row.to_csv(RESULT_FILE, index=False)


def analyze_text(text):
    clean_text = preprocess_text(text)

    aspek, conf_a = predict_aspek(
        clean_text, aspek_model, aspek_tok, aspek_le
    )
    sent, conf_s = predict_sentimen(
        clean_text, sent_model, sent_tok, sent_labels
    )

    save_result(text, aspek, conf_a, sent, conf_s)

    return {
        "content": text,
        "content_preprocessed": clean_text,
        "aspek": aspek,
        "confidence_aspek": round(conf_a, 3),
        "sentimen": sent,
        "confidence_sentimen": round(conf_s, 3),
    }


# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("## 🔍 ABSA Dashboard")
    st.caption("Aspect-Based Sentiment Analysis")

    st.markdown("---")

    if st.button("📝 Input Analisis", use_container_width=True):
        st.session_state.page = "input"

    if st.button("📊 Riwayat Analisis", use_container_width=True):
        st.session_state.page = "history"

    st.markdown("---")
    st.caption("CNN + FastText Model")


# =========================================================
# PAGE: INPUT
# =========================================================
if st.session_state.page == "input":
    st.title("Aspect-Based Sentiment Analysis")
    st.write("Prediksi **aspek** dan **sentimen** ulasan pengguna")

    tab1, tab2 = st.tabs(["📝 Input Teks", "📂 Upload File"])

    # -----------------------------
    # TAB 1 — INPUT TEKS
    # -----------------------------
    with tab1:
        text = st.text_area(
            "Masukkan ulasan:",
            height=150,
            placeholder="Contoh: Pengiriman lama tapi aplikasi mudah digunakan",
        )

        if st.button("🔍 Analisis Teks"):
            if text.strip() == "":
                st.warning("Teks tidak boleh kosong")
            else:
                result = analyze_text(text)

                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("Aspek")
                    st.success(result["aspek"])
                    st.caption(f"Confidence: {result['confidence_aspek']:.2f}")

                with col2:
                    st.subheader("Sentimen")
                    st.success(result["sentimen"])
                    st.caption(f"Confidence: {result['confidence_sentimen']:.2f}")

                st.markdown("**Teks Setelah Preprocessing:**")
                st.code(result["content_preprocessed"])

                if result["confidence_aspek"] < 0.6 or result["confidence_sentimen"] < 0.6:
                    st.info("Confidence rendah → teks ambigu atau kompleks.")

                st.download_button(
                    "⬇️ Download Hasil (CSV)",
                    pd.DataFrame([result]).to_csv(index=False).encode("utf-8-sig"),
                    "hasil_analisis.csv",
                    "text/csv",
                )

    # -----------------------------
    # TAB 2 — UPLOAD FILE
    # -----------------------------
    with tab2:
        uploaded_file = st.file_uploader(
            "Upload file CSV atau TXT",
            type=["csv", "txt"],
        )

        texts = []

        if uploaded_file is not None:
            if uploaded_file.name.endswith(".csv"):
                df_input = pd.read_csv(uploaded_file)

                if "content" not in df_input.columns:
                    st.error("CSV harus memiliki kolom bernama 'content'")
                else:
                    texts = df_input["content"].dropna().astype(str).tolist()

            elif uploaded_file.name.endswith(".txt"):
                texts = uploaded_file.read().decode("utf-8").splitlines()
                texts = [t.strip() for t in texts if t.strip()]

        if st.button("🔍 Analisis File"):
            if len(texts) == 0:
                st.warning("File kosong atau format tidak sesuai")
            else:
                results = []
                with st.spinner("Memproses data..."):
                    for t in texts:
                        results.append(analyze_text(t))

                df_result = pd.DataFrame(results)

                st.success(f"Selesai memproses {len(df_result)} data")
                st.dataframe(df_result, use_container_width=True)

                st.download_button(
                    "⬇️ Download Hasil Analisis (CSV)",
                    df_result.to_csv(index=False).encode("utf-8-sig"),
                    "hasil_analisis_batch.csv",
                    "text/csv",
                )


# =========================================================
# PAGE: HISTORY
# =========================================================
elif st.session_state.page == "history":
    st.title("📊 Riwayat Analisis")

    if not os.path.exists(RESULT_FILE):
        st.info("Belum ada riwayat analisis.")
    else:
        df_hist = pd.read_csv(RESULT_FILE)
        st.write(f"Total data tersimpan: **{len(df_hist)}**")
        st.dataframe(df_hist, use_container_width=True)

        st.download_button(
            "⬇️ Download Semua Riwayat (CSV)",
            df_hist.to_csv(index=False).encode("utf-8-sig"),
            "riwayat_analisis_absa.csv",
            "text/csv",
        )
