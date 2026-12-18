"""Simulasi dan Pemodelan: Prediksi penjualan harian Kedai Kopi Senja."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

st.set_page_config(
    page_title="Prediksi Penjualan Harian - Kedai Kopi Senja",
    layout="wide",
)

DATA_PATH = Path(__file__).with_name("data_umkm.csv")


def format_rupiah(nilai: float) -> str:
    """Format angka menjadi rupiah dengan pemisah ribuan ala Indonesia."""
    return f"Rp {nilai:,.0f}".replace(",", ".")


@st.cache_data
def muat_data(path: str) -> pd.DataFrame:
    data = pd.read_csv(path)
    data["Tanggal"] = pd.to_datetime(data["Tanggal"])
    return data


df = muat_data(str(DATA_PATH))

st.title("Prediksi Penjualan Harian UMKM - Kedai Kopi Senja")
st.markdown(
    "Aplikasi ini mensimulasikan penjualan harian kedai kopi selama 30 hari dan memprediksi "
    "jumlah **Total_Cup** untuk hari-hari berikutnya. Data ilustrasi dibuat dengan seed NumPy 42 "
    "serta tren kenaikan ringan, lalu dipelajari dengan regresi linear sederhana."
)
st.caption("Tugas kuliah Simulasi dan Pemodelan - data bersifat ilustratif.")
st.divider()

st.header("1. Data Penjualan 30 Hari")
st.subheader("Preview data")

tampil = df.copy()
tampil["Tanggal"] = tampil["Tanggal"].dt.strftime("%Y-%m-%d")
tampil["Total_Omzet"] = tampil["Total_Omzet"].map(format_rupiah)
st.dataframe(tampil, width="stretch", hide_index=True, height=420)

st.subheader("Ringkasan statistik deskriptif")
rata = float(df["Total_Cup"].mean())
minimum = int(df["Total_Cup"].min())
maksimum = int(df["Total_Cup"].max())
total_omzet = int(df["Total_Omzet"].sum())

k1, k2, k3, k4 = st.columns(4)
k1.metric("Rata-rata Total_Cup per hari", f"{rata:,.1f}")
k2.metric("Total_Cup terendah", f"{minimum} cup")
k3.metric("Total_Cup tertinggi", f"{maksimum} cup")
k4.metric("Total omzet 30 hari", format_rupiah(total_omzet))

kolom_stat = ["Terjual_Kopi_Susu", "Terjual_Americano", "Total_Cup"]
nama_stat = ["Kopi Susu", "Americano", "Total Cup"]
ringkasan = pd.DataFrame(
    {
        "Rata-rata": [df[kolom].mean() for kolom in kolom_stat],
        "Minimum": [df[kolom].min() for kolom in kolom_stat],
        "Maksimum": [df[kolom].max() for kolom in kolom_stat],
    },
    index=nama_stat,
).map(lambda nilai: f"{nilai:,.1f}")
st.dataframe(ringkasan, width="stretch")
st.divider()

st.header("2. Visualisasi Data")
tab_tren, tab_hist = st.columns(2)

with tab_tren:
    st.subheader("Tren penjualan harian")
    fig_tren, ax_tren = plt.subplots(figsize=(7, 4))
    ax_tren.plot(
        df["Tanggal"],
        df["Total_Cup"],
        marker="o",
        linewidth=2,
        color="#2563eb",
        label="Data aktual",
    )
    ax_tren.axhline(rata, linestyle="--", color="#64748b", label=f"Rata-rata ({rata:,.1f})")
    ax_tren.set_title("Total cup terjual per hari")
    ax_tren.set_xlabel("Tanggal")
    ax_tren.set_ylabel("Jumlah cup")
    ax_tren.grid(alpha=0.25)
    ax_tren.legend()
    fig_tren.autofmt_xdate()
    fig_tren.tight_layout()
    st.pyplot(fig_tren)
    plt.close(fig_tren)

with tab_hist:
    st.subheader("Distribusi penjualan")
    fig_hist, ax_hist = plt.subplots(figsize=(7, 4))
    ax_hist.hist(df["Total_Cup"], bins=8, color="#0ea5e9", edgecolor="white")
    ax_hist.axvline(
        rata, linestyle="--", color="#64748b", label=f"Rata-rata ({rata:,.1f})"
    )
    ax_hist.set_title("Histogram Total_Cup harian")
    ax_hist.set_xlabel("Jumlah cup")
    ax_hist.set_ylabel("Jumlah hari")
    ax_hist.grid(axis="y", alpha=0.25)
    ax_hist.legend()
    fig_hist.tight_layout()
    st.pyplot(fig_hist)
    plt.close(fig_hist)

st.divider()

st.header("3. Model Regresi Linear dan Prediksi")
st.markdown(
    "Model regresi linear sederhana dipakai dengan **Hari_Ke** sebagai variabel prediktor (X) "
    "dan **Total_Cup** sebagai target (y)."
)

X = df[["Hari_Ke"]]
y = df["Total_Cup"]
model = LinearRegression()
model.fit(X, y)
y_prediksi_latih = model.predict(X)
skor_r2 = float(r2_score(y, y_prediksi_latih))
koefisien = float(model.coef_[0])
intercept = float(model.intercept_)

m1, m2, m3 = st.columns(3)
m1.metric("Penambahan cup per hari", f"{koefisien:,.2f}")
m2.metric("Intercept", f"{intercept:,.2f}")
m3.metric("R-squared (data latih)", f"{skor_r2:,.3f}")
st.caption(f"Persamaan model: Total_Cup = {intercept:,.2f} + {koefisien:,.2f} x Hari_Ke")

st.subheader("Atur horizon prediksi")
n_hari = st.slider(
    "Pilih berapa hari ke depan yang ingin diprediksi",
    min_value=1,
    max_value=30,
    value=7,
    step=1,
)

hari_terakhir = int(df["Hari_Ke"].max())
tanggal_terakhir = df["Tanggal"].max()
hari_future = np.arange(hari_terakhir + 1, hari_terakhir + n_hari + 1)
tanggal_future = pd.date_range(
    start=tanggal_terakhir + pd.Timedelta(days=1),
    periods=n_hari,
    freq="D",
)
X_future = pd.DataFrame({"Hari_Ke": hari_future})
prediksi_cup = np.rint(model.predict(X_future)).astype(int)

prediksi = pd.DataFrame(
    {
        "Tanggal": tanggal_future.strftime("%Y-%m-%d"),
        "Hari_Ke": hari_future,
        "Prediksi_Total_Cup": prediksi_cup,
    }
)
st.dataframe(prediksi, width="stretch", hide_index=True)

st.subheader("Grafik gabungan: aktual, tren regresi, dan prediksi")
total_hari = hari_terakhir + n_hari
ticks = sorted(set(list(range(1, total_hari + 1, 5)) + [total_hari]))

fig_gabungan, ax = plt.subplots(figsize=(10, 5))
ax.plot(
    df["Hari_Ke"],
    df["Total_Cup"],
    marker="o",
    color="#2563eb",
    label="Data aktual",
)
ax.plot(
    df["Hari_Ke"],
    y_prediksi_latih,
    color="#16a34a",
    linewidth=2,
    label="Garis tren regresi",
)
ax.plot(
    hari_future,
    prediksi_cup,
    linestyle="--",
    color="#16a34a",
    label="Lanjutan tren",
)
ax.scatter(
    hari_future,
    prediksi_cup,
    marker="*",
    s=140,
    color="#dc2626",
    zorder=5,
    label="Hasil prediksi",
)
ax.axvline(hari_terakhir, color="#94a3b8", linestyle=":", label="Batas data historis")
ax.set_title("Penjualan aktual dan prediksi Total_Cup")
ax.set_xlabel("Hari ke-")
ax.set_ylabel("Jumlah cup")
ax.set_xticks(ticks)
ax.grid(alpha=0.25)
ax.legend(loc="best")
fig_gabungan.tight_layout()
st.pyplot(fig_gabungan)
plt.close(fig_gabungan)

st.divider()

st.header("4. Kesimpulan untuk Pemilik Kedai")
rata_prediksi = float(prediksi["Prediksi_Total_Cup"].mean())
selisih = rata_prediksi - rata
total_prediksi = int(prediksi["Prediksi_Total_Cup"].sum())
omzet_per_cup = total_omzet / int(df["Total_Cup"].sum())
estimasi_omzet = total_prediksi * omzet_per_cup
arah = "meningkat" if koefisien > 0 else "menurun"

st.markdown(
    f"""
- Selama **{n_hari} hari** ke depan, model memprediksi rata-rata **{rata_prediksi:,.1f} cup per hari**
  ({selisih:+,.1f} cup dibanding rata-rata historis {rata:,.1f} cup).
- Total penjualan yang diprediksi sekitar **{total_prediksi:,} cup**. Dengan asumsi omzet rata-rata
  {format_rupiah(omzet_per_cup)} per cup, perkiraan omzet tambahan adalah **{format_rupiah(estimasi_omzet)}**.
- Tren historis menunjukkan penjualan {arah} sekitar **{abs(koefisien):,.2f} cup per hari**.
- Catatan: prediksi ini hanya memakai tren waktu dari data ilustrasi 30 hari. Untuk keputusan nyata,
  perbarui data dengan penjualan terkini dan pertimbangkan faktor lain seperti cuaca, promosi, dan hari libur.
"""
)
st.success("Simulasi selesai. Ubah slider horizon prediksi untuk melihat skenario lain.")
