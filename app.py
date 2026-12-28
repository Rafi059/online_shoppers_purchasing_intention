import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

st.set_page_config(page_title="Segmentasi Pengunjung E-Commerce", page_icon="🛒", layout="wide")
DATA_PATH = Path(__file__).parent / "online_shoppers_intention.csv"
MODEL_PATH = Path(__file__).parent / "model_segmentasi.joblib"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

st.title("🛒 Segmentasi Perilaku Pengunjung E-Commerce")
st.caption("UAS Data Mining | Online Shoppers Purchasing Intention Dataset")

try:
    df = load_data()
except Exception as e:
    st.error(f"Dataset tidak dapat dibaca: {e}")
    st.stop()

page = st.sidebar.radio("Navigasi", ["Ringkasan", "Exploratory Data Analysis", "Segmentasi Data", "Coba Sesi Baru"])
num_cols = ['Administrative', 'Administrative_Duration', 'Informational', 'Informational_Duration', 'ProductRelated', 'ProductRelated_Duration', 'BounceRates', 'ExitRates', 'PageValues', 'SpecialDay']
cat_cols = ['Month', 'OperatingSystems', 'Browser', 'Region', 'TrafficType', 'VisitorType', 'Weekend']
features = num_cols + cat_cols

if page == "Ringkasan":
    st.subheader("Gambaran Dataset")
    c1,c2,c3 = st.columns(3)
    c1.metric("Jumlah sesi", f"{len(df):,}")
    c2.metric("Jumlah atribut", len(df.columns))
    c3.metric("Missing value", int(df.isna().sum().sum()))
    st.write("Dataset mencatat aktivitas pengunjung selama sesi penjelajahan situs e-commerce.")
    st.info("Revenue tidak digunakan sebagai fitur clustering. Pengelompokan dibentuk dari perilaku dan karakteristik sesi.")
    st.subheader("Contoh data")
    st.dataframe(df.head(10), use_container_width=True)

elif page == "Exploratory Data Analysis":
    st.header("Exploratory Data Analysis")
    st.subheader("Struktur dan kualitas data")
    st.write("Ukuran data:", df.shape)
    st.dataframe(df.dtypes.astype(str).rename("Tipe Data").to_frame(), use_container_width=True)
    st.dataframe(df.isna().sum().rename("Missing Value").to_frame(), use_container_width=True)
    st.subheader("Distribusi Revenue")
    st.bar_chart(df["Revenue"].value_counts().rename(index={False:"Tidak membeli", True:"Membeli"}))
    st.subheader("Distribusi kategori")
    col = st.selectbox("Pilih atribut", ["Month","VisitorType","Weekend","TrafficType","Region"])
    st.bar_chart(df[col].value_counts())
    st.subheader("Korelasi fitur numerik")
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(10,6))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
    st.pyplot(fig)
    st.subheader("Statistik deskriptif")
    st.dataframe(df[num_cols].describe().T, use_container_width=True)

elif page == "Segmentasi Data":
    st.header("Hasil Segmentasi")
    try:
        model = load_model()
        result = df.copy()
        result["Cluster"] = model.predict(df[features])
        counts = result["Cluster"].value_counts().sort_index()
        c1,c2 = st.columns(2)
        c1.metric("Jumlah cluster", len(counts))
        c2.metric("Total sesi tersegmentasi", f"{len(result):,}")
        st.subheader("Jumlah anggota tiap cluster")
        st.bar_chart(counts)
        st.subheader("Profil rata-rata cluster")
        st.dataframe(result.groupby("Cluster")[num_cols].mean().round(3), use_container_width=True)
        st.subheader("Data hasil segmentasi")
        st.dataframe(result[features + ["Cluster"]].head(100), use_container_width=True)
        st.download_button("Unduh hasil segmentasi CSV", result.to_csv(index=False).encode("utf-8"), "hasil_segmentasi.csv", "text/csv")
    except Exception as e:
        st.error(f"Model tidak dapat dimuat atau prediksi gagal: {e}")

elif page == "Coba Sesi Baru":
    st.header("Coba Segmentasi Sesi Pengunjung Baru")
    st.write("Masukkan karakteristik sesi. Nilai harus mengikuti rentang dan tipe atribut dataset.")
    with st.form("input_session"):
        c1,c2 = st.columns(2)
        values = {}
        for i, col in enumerate(num_cols):
            with (c1 if i % 2 == 0 else c2):
                lo=float(df[col].min()); hi=float(df[col].max()); mid=float(df[col].median())
                values[col] = st.number_input(col, min_value=lo, max_value=hi, value=mid)
        for col in cat_cols:
            opts = sorted(df[col].dropna().unique().tolist(), key=str)
            values[col] = st.selectbox(col, opts)
        submitted = st.form_submit_button("Tentukan Cluster")
    if submitted:
        try:
            model = load_model()
            row = pd.DataFrame([values], columns=features)
            cluster = int(model.predict(row)[0])
            st.success(f"Sesi pengunjung termasuk Cluster {cluster}.")
        except Exception as e:
            st.error(f"Prediksi gagal: {e}")
