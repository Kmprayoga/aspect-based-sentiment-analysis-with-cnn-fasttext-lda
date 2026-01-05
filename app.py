import streamlit as st
import pandas as pd
import os
from datetime import datetime

from utils.loader import load_aspek_model, load_sentimen_model
from utils.predictor import predict_aspek, predict_sentimen

st.set_page_config(
    page_title="Aspect-Based Sentiment Analysis",
    layout="wide"
)

if "page" not in st.session_state:
    st.session_state.page = "input"

RESULT_DIR = "results"
RESULT_FILE = os.path.join(RESULT_DIR, "hasil_analisis.csv")
os.makedirs(RESULT_DIR, exist_ok=True)

@st.cache_resource
def load_all():
    aspek_model, aspek_tok, aspek_le = load_aspek_model()
    sent_model, sent_tok, sent_labels = load_sentimen_model()
    return aspek_model, aspek_tok, aspek_le, sent_model, sent_tok, sent_labels

aspek_model, aspek_tok, aspek_le, sent_model, sent_tok, sent_labels = load_all()

def save_result(text, aspek, conf_aspek, sentimen, conf_sentimen):
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "content": text,
        "aspek": aspek,
        "confidence_aspek": round(conf_aspek, 3),
        "sentimen": sentimen,
        "confidence_sentimen": round(conf_sentimen, 3)
    }

    df = pd.DataFrame([row])
    if os.path.exists(RESULT_FILE):
        df.to_csv(RESULT_FILE, mode="a", header=False, index=False)
    else:
        df.to_csv(RESULT_FILE, index=False)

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

if st.session_state.page == "input":
    st.title("Aspect-Based Sentiment Analysis")
    st.write("Prediksi **aspek** dan **sentimen** ulasan pengguna")

    text = st.text_area(
        "Masukkan ulasan:",
        height=150,
        placeholder="Contoh: Pengiriman lama tapi aplikasi mudah digunakan"
    )

    if st.button("🔍 Analisis Teks"):
        if text.strip() == "":
            st.warning("Teks tidak boleh kosong")
        else:
            aspek, conf_a = predict_aspek(
                text, aspek_model, aspek_tok, aspek_le
            )
            sent, conf_s = predict_sentimen(
                text, sent_model, sent_tok, sent_labels
            )

            save_result(text, aspek, conf_a, sent, conf_s)

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Aspek")
                st.success(aspek)
                st.caption(f"Confidence: {conf_a:.2f}")

            with col2:
                st.subheader("Sentimen")
                st.success(sent)
                st.caption(f"Confidence: {conf_s:.2f}")

            if conf_a < 0.6 or conf_s < 0.6:
                st.info("Confidence rendah → teks ambigu atau kompleks.")

            df_out = pd.DataFrame([{
                "content": text,
                "aspek": aspek,
                "confidence_aspek": round(conf_a, 3),
                "sentimen": sent,
                "confidence_sentimen": round(conf_s, 3)
            }])

            st.download_button(
                "⬇️ Download Hasil (CSV)",
                df_out.to_csv(index=False).encode("utf-8-sig"),
                "hasil_analisis.csv",
                "text/csv"
            )

elif st.session_state.page == "history":
    st.title("📊 Riwayat Analisis")

    if not os.path.exists(RESULT_FILE):
        st.info("Belum ada riwayat analisis.")
    else:
        df = pd.read_csv(RESULT_FILE)
        st.write(f"Total data tersimpan: **{len(df)}**")
        st.dataframe(df, use_container_width=True)

        st.download_button(
            "⬇️ Download Semua Riwayat (CSV)",
            df.to_csv(index=False).encode("utf-8-sig"),
            "riwayat_analisis_absa.csv",
            "text/csv"
        )
