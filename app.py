"""Simulasi dan Pemodelan: Prediksi & Monte Carlo penjualan Kedai Kopi Senja."""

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
SKALA_ACAK = 10_000


def format_rupiah(nilai: float) -> str:
    """Format angka menjadi rupiah dengan pemisah ribuan ala Indonesia."""
    return f"Rp {nilai:,.0f}".replace(",", ".")


@st.cache_data
def muat_data(path: str) -> pd.DataFrame:
    """Muat dataset penjualan harian dan parsing kolom tanggal."""
    data = pd.read_csv(path)
    data["Tanggal"] = pd.to_datetime(data["Tanggal"])
    return data


def _susun_interval_distribusi(
    label_kolom: str,
    labels: list,
    nilai_prediksi: np.ndarray,
    frekuensi: np.ndarray,
    nilai_tengah: np.ndarray | None = None,
) -> pd.DataFrame:
    """Bangun tabel distribusi probabilitas beserta interval bilangan acak 0.0001-1.0000."""
    total = int(frekuensi.sum())
    prob = frekuensi / total
    cum = np.cumsum(prob)

    atas = np.rint(cum * SKALA_ACAK).astype(int)
    atas[-1] = SKALA_ACAK
    bawah = np.concatenate(([1], atas[:-1] + 1))

    data = {label_kolom: labels}
    if nilai_tengah is not None:
        data["Nilai Tengah"] = nilai_tengah
    data["Frekuensi"] = frekuensi.astype(int)
    data["Probabilitas"] = prob
    data["Probabilitas Kumulatif"] = cum
    data["Interval Bilangan Acak"] = [
        f"{b / SKALA_ACAK:.4f} - {a / SKALA_ACAK:.4f}" for b, a in zip(bawah, atas)
    ]
    data["_batas_bawah"] = bawah
    data["_batas_atas"] = atas
    data["_nilai_prediksi"] = nilai_prediksi.astype(int)
    return pd.DataFrame(data)


def buat_distribusi_probabilitas(series: pd.Series, mode: str) -> pd.DataFrame:
    """Hitung distribusi probabilitas Total_Cup berdasar nilai unik atau kelas interval."""
    if mode == "Nilai Unik":
        vc = series.value_counts().sort_index()
        nilai = vc.index.to_numpy()
        return _susun_interval_distribusi(
            label_kolom="Nilai Total_Cup",
            labels=nilai.tolist(),
            nilai_prediksi=nilai,
            frekuensi=vc.to_numpy(),
        )

    min_val = int(series.min())
    max_val = int(series.max())
    jumlah_kelas = max(1, round(1 + np.log2(len(series))))
    lebar = max(1, int(np.ceil((max_val - min_val + 1) / jumlah_kelas)))
    edges = np.arange(min_val, min_val + lebar * jumlah_kelas + 1, lebar)
    if edges[-1] <= max_val:
        edges = np.append(edges, edges[-1] + lebar)

    labels = [f"{int(edges[i])} - {int(edges[i + 1] - 1)}" for i in range(len(edges) - 1)]
    tengah = np.array([(edges[i] + edges[i + 1] - 1) / 2 for i in range(len(edges) - 1)])
    counts = (
        pd.cut(series, bins=edges, right=False, labels=labels)
        .value_counts(sort=False)
        .to_numpy()
    )
    return _susun_interval_distribusi(
        label_kolom="Kelas Total_Cup",
        labels=labels,
        nilai_prediksi=np.rint(tengah).astype(int),
        frekuensi=counts,
        nilai_tengah=tengah,
    )


def jalankan_simulasi_monte_carlo(dist_df: pd.DataFrame, u_ints: np.ndarray) -> pd.DataFrame:
    """Petakan bilangan acak diskrit (1..10000) ke hasil prediksi cup per hari."""
    indeks = np.searchsorted(dist_df["_batas_atas"].to_numpy(), u_ints, side="left")
    hasil_cup = dist_df["_nilai_prediksi"].to_numpy()[indeks]
    return pd.DataFrame(
        {
            "Hari Ke-": np.arange(1, len(u_ints) + 1),
            "Bilangan Acak": u_ints / SKALA_ACAK,
            "Hasil Prediksi Cup Terjual": hasil_cup,
        }
    )


def render_tab_regresi(df: pd.DataFrame) -> None:
    """Render Tab 1: Eksplorasi data 30 hari dan prediksi regresi linear."""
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
    col_tren, col_hist = st.columns(2)

    with col_tren:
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

    with col_hist:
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
        key="slider_regresi_hari",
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


def render_tab_monte_carlo(df: pd.DataFrame) -> None:
    """Render Tab 2: Tabel distribui probabilitas dan simulasi Monte Carlo (versi interaktif kalkulator)."""
    st.header("1. Tabel Distribusi Probabilitas Total_Cup")
    mode_distribusi = st.radio(
        "Pengelompokan data Total_Cup",
        options=["Nilai Unik", "Kelas Interval"],
        horizontal=True,
        key="radio_distribusi_mc",
    )

    dist_df = buat_distribusi_probabilitas(df["Total_Cup"], mode_distribusi)
    kolom_tampil = [kol for kol in dist_df.columns if not kol.startswith("_")]
    config_dist = {
        "Probabilitas": st.column_config.NumberColumn("Probabilitas", format="%.4f"),
        "Probabilitas Kumulatif": st.column_config.NumberColumn(
            "Probabilitas Kumulatif", format="%.4f"
        ),
    }
    if "Nilai Tengah" in kolom_tampil:
        config_dist["Nilai Tengah"] = st.column_config.NumberColumn(
            "Nilai Tengah", format="%.1f"
        )

    st.dataframe(
        dist_df[kolom_tampil],
        width="stretch",
        hide_index=True,
        column_config=config_dist,
    )
    st.caption(
        f"Total observasi: {int(dist_df['Frekuensi'].sum())} hari | "
        f"Total probabilitas: {dist_df['Probabilitas'].sum():.4f}. "
        "Setiap bilangan acak pada [0.0001, 1.0000] dipetakan tepat ke satu interval."
    )
    st.divider()

    st.header("2. Parameter Simulasi Monte Carlo")
    col_slider1, col_slider2 = st.columns(2, vertical_alignment="bottom")
    with col_slider1:
        n_sim_hari = st.slider(
            "Jumlah hari simulasi Monte Carlo",
            min_value=7,
            max_value=30,
            value=14,
            step=1,
            key="slider_mc_hari",
        )
    with col_slider2:
        n_iterasi = st.slider(
            "Jumlah Iterasi/Percobaan",
            min_value=1,
            max_value=1000,
            value=10,
            step=1,
            key="slider_mc_iterasi",
        )

    col_btn = st.columns([1], gap="small")[0]
    with col_btn:
        jalankan = st.button("Jalankan Simulasi", type="primary", key="btn_jalankan_mc")

    if "mc_rng" not in st.session_state:
        st.session_state["mc_rng"] = np.random.default_rng(42)
    if "mc_u_ints" not in st.session_state or jalankan:
        st.session_state["mc_u_ints"] = st.session_state["mc_rng"].integers(
            1, SKALA_ACAK + 1, size=n_sim_hari
        )
        st.session_state["mc_n_hari"] = n_sim_hari
        st.session_state["mc_n_iterasi"] = n_iterasi

    n_aktif = st.session_state["mc_n_hari"]
    n_iter = st.session_state["mc_n_iterasi"]
    if n_sim_hari != n_aktif or n_iterasi != n_aktif:
        st.info(
            f"Parameter diatur ke {n_sim_hari} hari dan {n_iterasi} iterasi. "
            "Klik **Jalankan Simulasi** untuk menjalankan simulasi dengan parameter baru."
        )

    hasil_df = jalankan_simulasi_monte_carlo(dist_df, st.session_state["mc_u_ints"])
    st.divider()

    st.header("3. Tabel Hasil Simulasi Harian")
    st.dataframe(
        hasil_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Bilangan Acak": st.column_config.NumberColumn("Bilangan Acak", format="%.4f")
        },
    )
    st.divider()

    st.header("4. Hasil Simulasi Monte Carlo")
    rata_simulasi = float(hasil_df["Hasil Prediksi Cup Terjual"].mean())
    min_simulasi = int(hasil_df["Hasil Prediksi Cup Terjual"].min())
    max_simulasi = int(hasil_df["Hasil Prediksi Cup Terjual"].max())
    total_simulasi = int(hasil_df["Hasil Prediksi Cup Terjual"].sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rata-rata Simulasi", f"{rata_simulasi:,.2f} cup/hari")
    c2.metric("Min Simulasi", f"{min_simulasi} cup")
    c3.metric("Max Simulasi", f"{max_simulasi} cup")
    c4.metric("Total Cup Simulasi", f"{total_simulasi:,} cup")

    st.subheader("Probabilitas Penjualan Melebihi Target")
    target_cup = st.number_input(
        "Target Total_Cup",
        min_value=int(df["Total_Cup"].min()),
        max_value=int(df["Total_Cup"].max()),
        value=int(rata_simulasi),
        step=1,
        key="input_target_cup",
    )

    # Hitung probabilitas dari iterasi sebelumnya (atau hitung ulang jika perlu)
    if "mc_target_prob" not in st.session_state or "mc_u_ints" in st.session_state and st.session_state.get("mc_n_iterasi") != n_iter:
        # Kalkulasi probabilitas berdasarkan distribusi yang sudah dibangun
        # Gunakan distribusi frekuensi dari Total_Cup
        frekuensi_total = int(dist_df["Frekuensi"].sum())
        # Probabilitas cup >= target berdasarkan histogram nilai unik/kelas
        if mode_distribusi == "Nilai Unik":
            # Hit probabilitas dari distribusi nilai unik
            target_vals = dist_df[dist_df["Nilai Total_Cup"] >= target_cup]
            prob_melebihi = float(target_vals["Probabilitas"].sum()) if len(target_vals) > 0 else 0.0
        else:
            # Dari kelas interval
            target_vals = dist_df[dist_df["Kelas Total_Cup"].apply(
                lambda x: int(x.split(" - ")[1]) >= target_cup
            )]
            prob_melebihi = float(target_vals["Probabilitas"].sum()) if len(target_vals) > 0 else 0.0

        st.session_state["mc_target_prob"] = prob_melebihi
    else:
        prob_melebihi = float(st.session_state["mc_target_prob"])

    c5, c6 = st.columns(2)
    c5.metric(f"Prob({target_cup} cup terjual)", f"{prob_melebihi:.2%}")
    c6.metric("Iterasi terajut", f"{n_iter} kali")

    # Histogram distribusi hasil simulasi
    st.subheader("Distribusi Hasil Simulasi Monte Carlo")
    fig_hist, ax_hist = plt.subplots(figsize=(8, 4))
    ax_hist.hist(
        hasil_df["Hasil Prediksi Cup Terjual"],
        bins=max(1, int(np.sqrt(len(hasil_df)))),
        color="#0ea5e9",
        edgecolor="white",
        alpha=0.8,
    )
    ax_hist.axvline(
        rata_simulasi,
        linestyle="--",
        color="#dc2626",
        linewidth=2,
        label=f"Rata-rata: {rata_simulasi:,.2f}",
    )
    ax_hist.axvline(
        target_cup,
        linestyle=":",
        color="#f59e0b",
        linewidth=2,
        label=f"Target: {target_cup}",
    )
    ax_hist.set_title(f"Distribusi {n_iter} Iterasi - {n_aktif} Hari Simulasi")
    ax_hist.set_xlabel("Jumlah cup terjual")
    ax_hist.set_ylabel("Frekuensi hari")
    ax_hist.grid(axis="y", alpha=0.25)
    ax_hist.legend()
    fig_hist.tight_layout()
    st.pyplot(fig_hist)
    plt.close(fig_hist)

    # Perbandingan rata-rata data asli vs simulasi
    st.header("5. Perbandingan Data Asli vs Simulasi Monte Carlo")
    rata_asli = float(df["Total_Cup"].mean())
    selisih = rata_simulasi - rata_asli

    c1, c2, c3 = st.columns(3)
    c1.metric("Rata-rata Data Asli (30 hari)", f"{rata_asli:,.2f} cup/hari")
    c2.metric(
        f"Rata-rata Simulasi ({n_aktif} hari)",
        f"{rata_simulasi:,.2f} cup/hari",
        delta=f"{selisih:+.2f} cup vs asli",
    )
    c3.metric(f"Total Cup Simulasi ({n_aktif} hari)", f"{total_simulasi:,} cup")

    fig_mc, (ax_bar, ax_line) = plt.subplots(1, 2, figsize=(11, 4.5))

    kategori = ["Data Asli\n(30 Hari)", f"Simulasi Monte Carlo\n({n_aktif} Hari)"]
    nilai_rata = [rata_asli, rata_simulasi]
    batang = ax_bar.bar(kategori, nilai_rata, color=["#2563eb", "#0ea5e9"], width=0.5)
    ax_bar.axhline(rata_asli, linestyle="--", color="#64748b", linewidth=1)
    ax_bar.set_ylim(0, max(nilai_rata) * 1.22)
    ax_bar.set_title("Perbandingan Rata-rata Penjualan Harian")
    ax_bar.set_ylabel("Rata-rata cup per hari")
    ax_bar.grid(axis="y", alpha=0.25)
    for bar, val in zip(batang, nilai_rata):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(nilai_rata) * 0.03,
            f"{val:.2f} cup",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    ax_line.plot(
        hasil_df["Hari Ke-"],
        hasil_df["Hasil Prediksi Cup Terjual"],
        marker="o",
        color="#0ea5e9",
        linewidth=2,
        label="Simulasi harian",
    )
    ax_line.axhline(
        rata_asli,
        linestyle="--",
        color="#2563eb",
        label=f"Rata-rata asli ({rata_asli:.2f})",
    )
    ax_line.axhline(
        rata_simulasi,
        linestyle="-.",
        color="#f59e0b",
        label=f"Rata-rata simulasi ({rata_simulasi:.2f})",
    )
    ax_line.set_title(f"Fluktuasi Simulasi Monte Carlo ({n_aktif} Hari)")
    ax_line.set_xlabel("Hari ke-")
    ax_line.set_ylabel("Cup terjual")
    ax_line.grid(alpha=0.25)
    ax_line.legend(loc="best")

    fig_mc.tight_layout()
    st.pyplot(fig_mc)
    plt.close(fig_mc)

    st.markdown(
        f"""
- Simulasi Monte Carlo selama **{n_aktif} hari** dengan **{n_iter} iterasi** menghasilkan rata-rata **{rata_simulasi:,.2f} cup per hari**,
  berselisih **{selisih:+,.2f} cup** dibanding rata-rata data historis 30 hari (**{rata_asli:,.2f} cup per hari**).
- Probabilitas penjualan melebihi **{target_cup} cup**: **{prob_melebihi:.2%}** dari distribusi historis.
- Berbeda dengan regresi linear di Tab 1 yang mengikuti garis tren naik, Monte Carlo memodelkan variasi
  permintaan harian secara acak sesuai distribusi probabilitas historis.
"""
    )


def render_tab_upload_data() -> None:
    st.header("1. Upload File Data UMKM")

    uploaded_file = st.file_uploader(
        "Upload file data penjualan (.csv atau .xlsx)",
        type=["csv", "xlsx"],
        help="Unupload file harus memiliki kolom 'Total_Cup' atau kolom numerik lain untuk disimulasikan.",
    )

    if uploaded_file is not None:
        # Baca file sesuai ekstensi
        if uploaded_file.name.endswith(".csv"):
            uploaded_df = pd.read_csv(uploaded_file)
        else:
            uploaded_df = pd.read_excel(uploaded_file, engine="openpyxl")

        st.success("File berhasil di-upload!")

        # 2. Preview 5 baris pertama
        st.subheader("2. Preview Data (5 bar pertama)")
        st.dataframe(uploaded_df.head(), width="stretch", hide_index=True)

        # 3. Dropdown pilihan kolom numerik
        numeric_cols = uploaded_df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            st.error("Tidak ditemukan kolom numerik di file yang di-upload. Pastikan file berisi data angka.")
            return

        selected_col = st.selectbox(
            "Pilih kolom angka yang ingin dianalisis dan disimulasikan",
            options=numeric_cols,
            index=numeric_cols.index("Total_Cup") if "Total_Cup" in numeric_cols else 0,
            help="Pilih kolom yang akan digunakan untuk distribusi probabilitas dan simulasi Monte Carlo.",
        )

        series_selected = uploaded_df[selected_col]

        # 4. Ringkasan statistik deskriptif
        st.subheader("3. Ringkasan Statistik Deskriptif")
        rata = float(series_selected.mean())
        minimum = float(series_selected.min())
        maksimum = float(series_selected.max())
        std_dev = float(series_selected.std())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rata-rata", f"{rata:,.2f}")
        c2.metric("Minimum", f"{minimum:,.2f}")
        c3.metric("Maksimum", f"{maksimum:,.2f}")
        c4.metric("Standar Deviasi", f"{std_dev:,.2f}")

        st.divider()

        # 5. Grafik histogram dari kolom yang dipilih
        st.subheader("4. Histogram Distribusi Kolom Terpilih")
        fig_hist, ax_hist = plt.subplots(figsize=(8, 4))
        ax_hist.hist(series_selected, bins=max(1, int(np.sqrt(len(series_selected)))), color="#0ea5e9", edgecolor="white")
        ax_hist.set_title(f"Histogram: {selected_col}")
        ax_hist.set_xlabel(selected_col)
        ax_hist.set_ylabel("Frekuensi")
        ax_hist.grid(axis="y", alpha=0.25)
        fig_hist.tight_layout()
        st.pyplot(fig_hist)
        plt.close(fig_hist)

        st.divider()

        # Simulasi Monte Carlo sederhana
        st.subheader("5. Simulasi Monte Carlo")

        # Hitung distribusi probabilitas menggunakan fungsi yang sudah ada
        from streamlit.runtime.state import SessionState

        # Gunakan mode "Nilai Unik" untuk data yang tidak terlalu banyak nilai unik
        dist_df = buat_distribusi_probabilitas(series_selected, "Nilai Unik")
        kolom_tampil = [kol for kol in dist_df.columns if not kol.startswith("_")]
        config_dist = {
            "Probabilitas": st.column_config.NumberColumn("Probabilitas", format="%.4f"),
            "Probabilitas Kumulatif": st.column_config.NumberColumn("Probabilitas Kumulatif", format="%.4f"),
        }
        if "Nilai Tengah" in kolom_tampil:
            config_dist["Nilai Tengah"] = st.column_config.NumberColumn("Nilai Tengah", format="%.1f")

        st.write("**Tabel Distribusi Probabilitas**")
        st.dataframe(
            dist_df[kolom_tampil],
            width="stretch",
            hide_index=True,
            column_config=config_dist,
        )

        # Slider jumlah hari simulasi
        n_sim_hari = st.slider(
            "Jumlah hari simulasi Monte Carlo",
            min_value=7,
            max_value=30,
            value=14,
            step=1,
            key="slider_mc_upload_hari",
        )

        # Tombol jalankan simulasi
        if "mc_rng_upload" not in st.session_state:
            st.session_state["mc_rng_upload"] = np.random.default_rng(42)
        if "mc_u_ints_upload" not in st.session_state:
            st.session_state["mc_u_ints_upload"] = st.session_state["mc_rng_upload"].integers(
                1, SKALA_ACAK + 1, size=n_sim_hari
            )

        jalankan_upload = st.button("Jalankan Simulasi Monte Carlo", type="primary", key="btn_jalankan_upload")

        if jalankan_upload:
            st.session_state["mc_u_ints_upload"] = st.session_state["mc_rng_upload"].integers(
                1, SKALA_ACAK + 1, size=n_sim_hari
            )

        # Ambil bilangan acak yang sudah disimpan
        u_ints = st.session_state["mc_u_ints_upload"]

        # Jalankan simulasi
        hasil_df = jalankan_simulasi_monte_carlo(dist_df, u_ints)

        st.divider()

        st.header("6. Tabel Hasil Simulasi Harian")
        st.dataframe(
            hasil_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Bilangan Acak": st.column_config.NumberColumn("Bilangan Acak", format="%.4f")
            },
        )

        st.divider()

        st.header("7. Hasil Simulasi Monte Carlo")
        rata_simulasi = float(hasil_df["Hasil Prediksi Cup Terjual"].mean())
        min_simulasi = int(hasil_df["Hasil Prediksi Cup Terjual"].min())
        max_simulasi = int(hasil_df["Hasil Prediksi Cup Terjual"].max())
        total_simulasi = int(hasil_df["Hasil Prediksi Cup Terjual"].sum())

        c1, c2, c3 = st.columns(3)
        c1.metric("Rata-rata Simulasi", f"{rata_simulasi:,.2f} {selected_col}/hari")
        c2.metric("Min Simulasi", f"{min_simulasi} {selected_col}")
        c3.metric("Max Simulasi", f"{max_simulasi} {selected_col}")

        # Metrik total
        c4 = st.columns([1])[0]
        c4.metric("Total Simulasi", f"{total_simulasi:,} {selected_col}")

        # Histogram hasil simulasi
        st.subheader("Distribusi Hasil Simulasi Monte Carlo")
        fig_sim, ax_sim = plt.subplots(figsize=(8, 4))
        ax_sim.hist(
            hasil_df["Hasil Prediksi Cup Terjual"],
            bins=max(1, int(np.sqrt(len(hasil_df)))),
            color="#0ea5e9",
            edgecolor="white",
            alpha=0.8,
        )
        ax_sim.axvline(
            rata_simulasi,
            linestyle="--",
            color="#dc2626",
            linewidth=2,
            label=f"Rata-rata: {rata_simulasi:,.2f}",
        )
        ax_sim.set_title(f"Distribusi {n_sim_hari} Iterasi Simulasi Monte Carlo")
        ax_sim.set_xlabel(f"Jumlah {selected_col} terjual")
        ax_sim.set_ylabel("Frekuensi hari")
        ax_sim.grid(axis="y", alpha=0.25)
        ax_sim.legend()
        fig_sim.tight_layout()
        st.pyplot(fig_sim)
        plt.close(fig_sim)

        # Perbandingan rata-rata data unggah vs rata-rata historis 30 hari
        st.subheader("Perbandingan Data Asli (30 hari) vs Simulasi Monte Carlo")
        rata_asli_30 = float(df["Total_Cup"].mean())  # masih pakai data original untuk reference

        c1, c2 = st.columns(2)
        c1.metric("Rata-rata Data Asli 30 hari", f"{rata_asli_30:,.2f} cup/hari")
        c2.metric(
            f"Rata-rata Simulasi ({n_sim_hari} hari)",
            f"{rata_simulasi:,.2f} {selected_col}/hari",
            delta=f"{rata_simulasi - rata_asli_30:+.2f} cup/hari",
        )

        st.markdown(
            f"""
- Simulasi Monte Carlo selama **{n_sim_hari} hari** menghasilkan rata-rata **{rata_simulasi:,.2f} {selected_col} per hari**.
- Distribusi hasil didasarkan pada probabilitas historis dari kolom **{selected_col}** yang di-upload.
- Gunakan hasil ini untuk merencanakan persediaan stok dan estimasi penjualan masa depan.
"""
        )
    else:
        # Jika belum ada file di-upload, tampilkan petunjuk
        st.info("Silakan upload file .csv atau .xlsx di bagian atas untuk memulai analisis.")


df = muat_data(str(DATA_PATH))

st.title("Prediksi Penjualan Harian UMKM - Kedai Kopi Senja")
st.markdown(
    "Aplikasi ini mensimulasikan penjualan harian kedai kopi selama 30 hari dan memprediksi "
    "jumlah **Total_Cup** menggunakan Regresi Linear (Tab 1) serta Simulasi Monte Carlo (Tab 2)."
)
st.caption("Tugas kuliah Simulasi dan Pemodelan - data bersifat ilustratif.")

tab1, tab2, tab3 = st.tabs(
    [
        "Tugas 1: Eksplorasi & Prediksi (Regresi)",
        "Tugas 2: Probabilitas & Monte Carlo",
        "Tab 3: Upload Data UMKM Lain",
    ]
)

with tab1:
    render_tab_regresi(df)

with tab2:
    render_tab_monte_carlo(df)

with tab3:
    render_tab_upload_data()
