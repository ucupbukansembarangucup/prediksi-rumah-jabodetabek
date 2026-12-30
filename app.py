import json, joblib, pandas as pd, streamlit as st
from pathlib import Path

B = Path(__file__).parent
st.set_page_config(page_title="Prediksi Harga Rumah", layout="wide")

@st.cache_resource
def muat_model():
    return joblib.load(B / "model.joblib")

def rupiah(x):
    return "Rp " + f"{x:,.0f}".replace(",", ".")

df = pd.read_csv(B / "data/rumah_jabodetabek.csv")
info = json.loads((B / "hasil.json").read_text())
terbaik = info["terbaik"]

st.sidebar.header("Data rumah")
kota = st.sidebar.selectbox("Kota", sorted(df.city.dropna().unique()))
daerah = df[df.city == kota]
nilai = {"city": kota, "district": st.sidebar.selectbox("Kecamatan / daerah", sorted(daerah.district.dropna().unique()))}
label = {"land_size_m2": "Luas tanah (m²)", "building_size_m2": "Luas bangunan (m²)",
         "bedrooms": "Kamar tidur", "bathrooms": "Kamar mandi", "floors": "Jumlah lantai",
         "carports": "Carport", "garages": "Garasi"}
for k, v in label.items():
    nilai[k] = st.sidebar.number_input(v, int(df[k].min()), int(df[k].max()), int(df[k].median()))

st.title("Prediksi Harga Rumah Jabodetabek")
st.write("Mini Project End-to-End Machine Learning dengan siklus CRISP-DM.")
tab1, tab2, tab3 = st.tabs(["Prediksi", "Komparasi Model", "Dataset"])

with tab1:
    harga = muat_model().predict(pd.DataFrame([nilai]))[0]
    a, b, c = st.columns(3)
    a.metric("Perkiraan harga", rupiah(harga))
    b.metric("Model terpilih", terbaik)
    c.metric("R² data uji", f"{info['hasil'][terbaik]['Test_R2']:.3f}")
    st.caption("Berdasarkan harga penawaran iklan rumah, bukan harga transaksi.")

with tab2:
    tabel = pd.DataFrame([{"Algoritma": n, "RMSE CV (Rp juta)": h["CV_RMSE"] / 1e6,
        "RMSE uji (Rp juta)": h["Test_RMSE"] / 1e6, "MAE uji (Rp juta)": h["Test_MAE"] / 1e6,
        "R² uji": h["Test_R2"], "Status": "Terpilih" if n == terbaik else ""}
        for n, h in info["hasil"].items()]).round(3)
    st.dataframe(tabel, hide_index=True)
    st.image(str(B / "grafik_perbandingan.png"))
    st.image(str(B / "evaluasi_model_terbaik.png"))

with tab3:
    st.write(f"Data rumah Jabodetabek: {len(df):,} baris. Harga dalam Rupiah.")
    st.dataframe(df, hide_index=True)
