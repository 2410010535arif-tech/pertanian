import joblib, numpy as np, pandas as pd, streamlit as st
from streamlit_option_menu import option_menu

st.set_page_config(page_title="Prediksi Harga Pertanian", layout="wide")

@st.cache_resource
def muat():
    a = joblib.load("model_harga.pkl")
    df = pd.read_csv("data_bersih.csv", parse_dates=["periode"])
    return a, df, pd.read_csv("metrics.csv"), pd.read_csv("evaluasi_test.csv", parse_dates=["periode"])

try:
    art, df, metrik, ev = muat()
except FileNotFoundError as e:
    st.error(f"File belum ada: {e.filename}. Jalankan notebook dulu, lalu taruh outputnya di folder ini.")
    st.stop()

with st.sidebar:
    menu = option_menu("Menu KDD",
        ["Beranda", "Selection", "Preprocessing", "Transformation", "Data Mining", "Evaluation", "Prediksi"],
        icons=["house", "filter", "brush", "sliders", "cpu", "bar-chart", "graph-up"])

st.title(menu)
if menu == "Beranda":
    st.write("Regresi deret waktu: memprediksi harga komoditas (Rp/kg) di Jawa Timur.")
    a, b, c = st.columns(3)
    a.metric("Baris data", f"{len(df):,}")
    b.metric("Kabupaten/Kota", df.kabupaten.nunique())
    c.metric("Komoditas", df.kategori.nunique())
elif menu == "Selection":
    st.write("Atribut terpilih: kabupaten, kategori, periode, dan harga.")
    st.dataframe(df[["kabupaten", "kategori", "periode", "harga_asli"]])
elif menu == "Preprocessing":
    st.write("Harga 0 dan harga di luar 0,5–2 kali median bulanan dijadikan data kosong. Data ganda digabung per wilayah, komoditas, dan bulan.")
    a, b = st.columns(2)
    a.metric("Harga nol", int((df.harga_asli == 0).sum()))
    b.metric("Outlier", int(((df.harga_asli > 0) & df.harga.isna()).sum()))
    st.subheader("Persentase kosong per komoditas")
    st.bar_chart(df.harga.isna().groupby(df.kategori).mean() * 100)
    st.dataframe(df[["kabupaten", "kategori", "periode", "harga_asli", "harga"]])
elif menu == "Transformation":
    st.write("Fitur model: " + ", ".join(art["fitur"]))
    st.write("lag1–lag3 adalah harga 1–3 bulan sebelumnya. Target: selisih terhadap lag1.")
elif menu == "Data Mining":
    st.write(f"Model yang dibandingkan: Linear Regression, Random Forest, Gradient Boosting. Dipakai: **{art['nama']}**.")
elif menu == "Evaluation":
    st.write("Data uji: 12 bulan terakhir, prediksi satu bulan ke depan.")
    st.dataframe(metrik.round(3), hide_index=True)
    kat = st.selectbox("Komoditas", art["kat"])
    st.line_chart(ev[ev.kategori == kat].groupby("periode")[["harga", "prediksi"]].mean())
else:
    kab = st.selectbox("Kabupaten/Kota", art["kab"])
    kat = st.selectbox("Komoditas", art["kat"])
    n = st.slider("Jumlah bulan ke depan", 1, 6, 1)
    s = df[(df.kabupaten == kab) & (df.kategori == kat)].sort_values("periode")
    hist = list(s.isi)
    if pd.isna(hist[-1]):
        st.warning("Data terbaru untuk pilihan ini kosong, sehingga tidak bisa diprediksi.")
        st.stop()
    tgl, out = s.periode.max(), []
    for _ in range(n):
        tgl += pd.DateOffset(months=1)
        lag1 = hist[-1]
        lag2, lag3 = [lag1 if pd.isna(v) else v for v in (hist[-2], hist[-3])]
        x = pd.DataFrame([[art["kab"].index(kab), art["kat"].index(kat), tgl.month, tgl.year, lag1, lag2, lag3]],
                         columns=art["fitur"])
        p = lag1 + art["model"].predict(x)[0]
        hist.append(p)
        out.append({"periode": tgl, "prediksi": round(p)})
    out = pd.DataFrame(out)
    st.metric(f"Prediksi {out.periode.iloc[0]:%Y-%m}", f"Rp {out.prediksi.iloc[0]:,.0f}/kg")
    st.dataframe(out, hide_index=True)
    st.line_chart(pd.concat([s.set_index("periode").harga, out.set_index("periode").prediksi], axis=1))