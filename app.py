import json

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Klasifikasi Gym", page_icon="🏋️", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


@st.cache_data
def load_data():
    return pd.read_csv("megaGymDataset.csv")


@st.cache_data
def load_metrics():
    with open("metrics.json") as f:
        return json.load(f)


def siapkan(data):
    """Samakan format input dengan saat training."""
    return pd.DataFrame({
        "text": data["Title"].fillna("").astype(str) + " " + data["Desc"].fillna("").astype(str),
        "Equipment": data["Equipment"].fillna("None").astype(str),
    })


try:
    model, df, metrics = load_model(), load_data(), load_metrics()
except FileNotFoundError as e:
    st.error(f"File {e.filename} belum ada. Jalankan notebook dulu dan taruh hasilnya satu folder dengan app.py.")
    st.stop()

daftar_alat = sorted(df["Equipment"].fillna("None").unique())

st.sidebar.title("🏋️ Menu")
menu = st.sidebar.selectbox(
    "Opsi menu",
    ["Beranda", "Eksplorasi Data", "Prediksi Satu Latihan", "Prediksi dari CSV", "Evaluasi Model"],
)

if menu == "Beranda":
    st.title("Klasifikasi Otot yang Dilatih")
    st.write("Aplikasi ini memprediksi BodyPart dari nama latihan, deskripsi, dan alat.")
    a, b, c = st.columns(3)
    a.metric("Jumlah data", len(df))
    b.metric("Jumlah kelas", df["BodyPart"].nunique())
    c.metric("Akurasi test", f"{metrics['akurasi']:.1%}")

elif menu == "Eksplorasi Data":
    st.title("Eksplorasi Data")
    kolom = st.selectbox("Distribusi berdasarkan", ["BodyPart", "Type", "Equipment", "Level"])
    st.bar_chart(df[kolom].value_counts())
    bagian = st.multiselect("Filter BodyPart", sorted(df["BodyPart"].unique()))
    tampil = df[df["BodyPart"].isin(bagian)] if bagian else df
    st.dataframe(tampil.drop(columns="Unnamed: 0", errors="ignore"))

elif menu == "Prediksi Satu Latihan":
    st.title("Prediksi Satu Latihan")
    st.caption("Data latih berbahasa Inggris, jadi isi dalam bahasa Inggris.")
    title = st.text_input("Nama latihan", placeholder="Incline dumbbell curl")
    desc = st.text_area("Deskripsi (opsional)")
    alat = st.selectbox("Alat", daftar_alat)
    if st.button("Prediksi", type="primary"):
        if not title.strip():
            st.warning("Isi nama latihan dulu.")
        else:
            x = siapkan(pd.DataFrame([{"Title": title, "Desc": desc, "Equipment": alat}]))
            proba = pd.Series(model.predict_proba(x)[0], index=model.classes_).nlargest(5)
            st.success(f"Prediksi BodyPart: **{proba.index[0]}**")
            st.bar_chart(proba)

elif menu == "Prediksi dari CSV":
    st.title("Prediksi dari CSV")
    st.write("Kolom wajib: `Title`, `Desc`, `Equipment`.")
    file = st.file_uploader("Upload CSV", type="csv")
    if file:
        data = pd.read_csv(file)
        kurang = {"Title", "Desc", "Equipment"} - set(data.columns)
        if kurang:
            st.error(f"Kolom tidak ditemukan: {', '.join(sorted(kurang))}")
        elif data.empty:
            st.warning("File CSV kosong.")
        else:
            data["Prediksi_BodyPart"] = model.predict(siapkan(data))
            st.dataframe(data)
            st.download_button("Unduh hasil", data.to_csv(index=False), "hasil_prediksi.csv", "text/csv")

else:
    st.title("Evaluasi Model")
    st.write(f"Model terpilih: **{metrics['model']}**")
    a, b = st.columns(2)
    a.metric("Akurasi", f"{metrics['akurasi']:.1%}")
    b.metric("F1 macro", f"{metrics['f1_macro']:.1%}")
    st.subheader("Perbandingan model (F1 macro, cross validation)")
    st.bar_chart(pd.Series(metrics["cv"]))
    st.subheader("Laporan per kelas")
    laporan = {k: v for k, v in metrics["laporan"].items() if k != "accuracy"}
    st.dataframe(pd.DataFrame(laporan).T)
