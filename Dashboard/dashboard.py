import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Beijing Air Quality Dashboard (2013–2017)",
    page_icon="🌫️",
    layout="wide"
)

sns.set_theme(style="whitegrid")

# ==========================================
# LOAD & PREPROCESS DATA
# ==========================================
@st.cache_data
def load_data():
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "main_data.csv"
    df = pd.read_csv(data_path)
    df['datetime'] = pd.to_datetime(df['datetime'])

    # Definisi Musim sesuai Pertanyaan 1
    df['season'] = np.where(
        df['month'].isin([12, 1, 2]),
        'Musim Dingin (Des–Feb)',
        'Non-Musim Dingin (Mar–Nov)'
    )

    # Tahun Observasi (1 Mar - 28 Feb agar tepat 4 tahun penuh)
    df['obs_year'] = np.where(df['month'] >= 3, df['year'], df['year'] - 1)
    year_map = {
        2013: '2013/2014',
        2014: '2014/2015',
        2015: '2015/2016',
        2016: '2016/2017'
    }
    df['period_year'] = df['obs_year'].map(year_map)

    # Indikator Lonjakan PM2.5 > 75 ug/m3
    df['pm25_spike'] = (df['PM2.5'] > 75).astype(int)

    return df

@st.cache_data
def compute_weather_adjusted_yoy(df_input):
    """
    Menghitung persentase perubahan rata-rata tahun ke tahun (YoY %)
    setelah mengontrol variabel meteorologi (TEMP, PRES, DEWP, RAIN, WSPM)
    menggunakan Ordinary Least Squares (OLS) Weather Normalization
    berdasarkan data yang sudah difilter (stasiun, musim, dan rentang tanggal).
    """
    pollutants = ['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3']
    meteo_cols = ['TEMP', 'PRES', 'DEWP', 'RAIN', 'WSPM']
    results = []

    for station, g in df_input.groupby('station'):
        g = g.sort_values('datetime').copy()
        # Lewati jika data kurang dari 2 tahun observasi atau terlalu sedikit untuk regresi
        if g['obs_year'].nunique() < 2 or len(g) < len(meteo_cols) + 2:
            continue

        X_meteo = g[meteo_cols].values
        X_mean = X_meteo.mean(axis=0)
        X_std = X_meteo.std(axis=0)
        X_std[X_std == 0] = 1
        X_scaled = (X_meteo - X_mean) / X_std
        X_design = np.column_stack([np.ones(len(g)), X_scaled])

        row = {'station': station}
        for pol in pollutants:
            y = g[pol].values
            beta, _, _, _ = np.linalg.lstsq(X_design, y, rcond=None)
            y_pred_meteo = X_design @ beta
            g[f'{pol}_adj'] = (y - y_pred_meteo) + y.mean()

            yearly_mean = g.groupby('obs_year')[f'{pol}_adj'].mean().sort_index()
            yoy_pct = yearly_mean.pct_change().dropna().mean() * 100
            row[pol] = round(yoy_pct, 2) if pd.notna(yoy_pct) else np.nan
        results.append(row)

    return pd.DataFrame(results)

try:
    df = load_data()
except FileNotFoundError:
    st.error("File `main_data.csv` tidak ditemukan. Pastikan Anda sudah mengekspor data bersih dari notebook dan meletakkannya satu folder dengan `dashboard.py`.")
    st.stop()

# ==========================================
# SIDEBAR FILTER INTERAKTIF
# ==========================================
st.sidebar.title("🔍 Filter Eksplorasi")
st.sidebar.markdown("Sesuaikan parameter di bawah ini untuk mengeksplorasi data secara dinamis.")

all_stations = sorted(df['station'].unique())
selected_stations = st.sidebar.multiselect(
    "Pilih Stasiun Pemantauan (12 Stasiun):",
    options=all_stations,
    default=all_stations
)

selected_seasons = st.sidebar.multiselect(
    "Pilih Musim:",
    options=['Musim Dingin (Des–Feb)', 'Non-Musim Dingin (Mar–Nov)'],
    default=['Musim Dingin (Des–Feb)', 'Non-Musim Dingin (Mar–Nov)']
)

min_date = df['datetime'].min().date()
max_date = df['datetime'].max().date()
date_range = st.sidebar.date_input(
    "Rentang Tanggal (1 Mar 2013 – 28 Feb 2017):",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

# Terapkan filter
if len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

filtered_df = df[
    (df['station'].isin(selected_stations)) &
    (df['season'].isin(selected_seasons)) &
    (df['datetime'].dt.date >= start_date) &
    (df['datetime'].dt.date <= end_date)
].copy()

if filtered_df.empty:
    st.warning("Tidak ada data yang sesuai dengan filter yang dipilih. Silakan perluas filter Anda.")
    st.stop()

# ==========================================
# HEADER UTAMA & KPI SUMMARY
# ==========================================
st.title("🌫️ Dashboard Analisis Kualitas Udara Beijing (2013–2017)")
st.markdown(
    "Analisis interaktif terhadap **12 stasiun pemantauan** periode **1 Maret 2013 – 28 Februari 2017** "
    "untuk menjawab pertanyaan bisnis terkait faktor pemicu lonjakan $\\text{PM}_{2.5}$ dan evaluasi tren emisi terkontrol cuaca."
)

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Observasi (Jam)", f"{len(filtered_df):,}")
with col2:
    total_spikes = int(filtered_df['pm25_spike'].sum())
    st.metric("Frekuensi Lonjakan PM2.5 (>75 µg/m³)", f"{total_spikes:,} jam")
with col3:
    pct_spikes = filtered_df['pm25_spike'].mean() * 100
    st.metric("Persentase Jam Lonjakan PM2.5", f"{pct_spikes:.2f}%")
with col4:
    avg_pm25 = filtered_df['PM2.5'].mean()
    st.metric("Rata-rata PM2.5", f"{avg_pm25:.2f} µg/m³")

st.markdown("---")

# ==========================================
# TABS UNTUK MENJAWAB PERTANYAAN 1 & 2
# ==========================================
tab1, tab2 = st.tabs([
    "📌 Pertanyaan 1: Lonjakan PM2.5 & Faktor Korelasi",
    "📈 Pertanyaan 2: Tren YoY Terkontrol Cuaca"
])

# ------------------------------------------
# TAB 1: PERTANYAAN 1
# ------------------------------------------
with tab1:
    st.header("Pertanyaan 1: Faktor Pemicu Lonjakan PM2.5 (> 75 µg/m³)")
    st.markdown(
        "**Pertanyaan:** Faktor meteorologi (`TEMP`, `PRES`, `DEWP`, `RAIN`, `wd`, `WSPM`) dan polutan "
        "(`SO2`, `NO2`, `CO`, `O3`) manakah yang memiliki korelasi tertinggi terhadap frekuensi serta persentase "
        "jam lonjakan $\\text{PM}_{2.5} > 75\\ \\mu\\text{g/m}^3$ pada 12 stasiun antara musim dingin dan non-musim dingin?"
    )

    spike_summary = (
        filtered_df.groupby(['station', 'season'])['pm25_spike']
        .agg(frekuensi_jam='sum', persentase_jam=lambda x: x.mean() * 100)
        .reset_index()
    )

    metric_choice = st.radio(
        "Pilih Metrik Lonjakan PM2.5 (>75 µg/m³) per Stasiun:",
        options=["Persentase Jam Lonjakan (%)", "Frekuensi Jam Lonjakan (Jam)"],
        horizontal=True
    )

    fig1, ax1 = plt.subplots(figsize=(12, 5))
    y_col = 'persentase_jam' if "Persentase" in metric_choice else 'frekuensi_jam'
    sns.barplot(
        data=spike_summary, x='station', y=y_col, hue='season',
        palette={'Musim Dingin (Des–Feb)': '#d9534f', 'Non-Musim Dingin (Mar–Nov)': '#5bc0de'},
        ax=ax1
    )
    ax1.set_title(f"{metric_choice} per Stasiun berdasarkan Musim", fontsize=13, fontweight='bold')
    ax1.set_xlabel("Stasiun Pemantauan")
    ax1.set_ylabel(metric_choice)
    ax1.tick_params(axis='x', rotation=30)
    ax1.legend(title="Musim")
    st.pyplot(fig1)

    st.markdown("### 🔗 Korelasi Faktor Meteorologi & Polutan terhadap Lonjakan PM2.5")
    num_features = ['CO', 'NO2', 'SO2', 'O3', 'TEMP', 'PRES', 'DEWP', 'RAIN', 'WSPM']

    corr_rows = []
    for st_name in sorted(filtered_df['station'].unique()):
        for s_name in sorted(filtered_df['season'].unique()):
            sub = filtered_df[(filtered_df['station'] == st_name) & (filtered_df['season'] == s_name)]
            if len(sub) > 10:
                corrs = sub[num_features].corrwith(sub['pm25_spike'])
                corrs['station'] = st_name
                corrs['season'] = s_name
                corr_rows.append(corrs)

    if corr_rows:
        corr_df = pd.DataFrame(corr_rows)
        season_view = st.selectbox(
            "Tampilkan Heatmap Korelasi untuk Musim:",
            options=sorted(corr_df['season'].unique())
        )
        heatmap_data = corr_df[corr_df['season'] == season_view].set_index('station')[num_features]

        fig2, ax2 = plt.subplots(figsize=(12, 6))
        sns.heatmap(
            heatmap_data, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            vmin=-1, vmax=1, linewidths=0.5, ax=ax2
        )
        ax2.set_title(f"Korelasi Pearson terhadap Lonjakan PM2.5 (>75 µg/m³) — {season_view}", fontsize=13, fontweight='bold')
        ax2.set_xlabel("Faktor Polutan & Meteorologi")
        ax2.set_ylabel("Stasiun")
        st.pyplot(fig2)

    st.markdown("### 🧭 Persentase Jam Lonjakan PM2.5 Berdasarkan Arah Angin (`wd`)")
    wd_summary = (
        filtered_df.groupby(['wd', 'season'])['pm25_spike']
        .mean().mul(100).reset_index(name='persentase_lonjakan')
    )
    fig3, ax3 = plt.subplots(figsize=(12, 4))
    sns.barplot(
        data=wd_summary, x='wd', y='persentase_lonjakan', hue='season',
        palette={'Musim Dingin (Des–Feb)': '#d9534f', 'Non-Musim Dingin (Mar–Nov)': '#5bc0de'},
        ax=ax3
    )
    ax3.set_title("Persentase Jam Lonjakan PM2.5 (>75 µg/m³) per Arah Angin (wd)", fontsize=12, fontweight='bold')
    ax3.set_xlabel("Arah Angin (wd)")
    ax3.set_ylabel("Persentase Jam Lonjakan (%)")
    ax3.legend(title="Musim")
    st.pyplot(fig3)

    st.info(
        "**Rekomendasi Aksi (Pertanyaan 1):** Prioritaskan peringatan dini berbasis cuaca dan kontrol emisi lokal "
        "ketika terjadi peningkatan **CO/NO2/SO2** yang disertai **kecepatan angin rendah (`WSPM` rendah)** dan "
        "arah angin tertentu (`wd`) yang memicu akumulasi polutan, terutama pada **Musim Dingin (Des–Feb)**."
    )

# ------------------------------------------
# TAB 2: PERTANYAAN 2
# ------------------------------------------
with tab2:
    st.header("Pertanyaan 2: Perubahan Rata-rata YoY Polutan (Terkontrol Cuaca)")
    st.markdown(
        "**Pertanyaan:** Berapa persentase perubahan rata-rata tahun ke tahun (YoY %) konsentrasi polutan "
        "berbasis pembakaran (`SO2`, `NO2`, `CO`, `O3`) dan partikulat (`PM2.5`, `PM10`) di masing-masing dari "
        "12 stasiun selama 1 Maret 2013 – 28 Februari 2017 **setelah mengontrol variabel meteorologi** "
        "(`TEMP`, `PRES`, `DEWP`, `RAIN`, `WSPM`)?"
    )

    # Menggunakan filtered_df agar filter Stasiun, Musim, & Rentang Tanggal ikut diterapkan
    yoy_filtered = compute_weather_adjusted_yoy(filtered_df)
    pollutants = ['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3']

    if yoy_filtered.empty:
        st.warning(
            "Perhitungan perubahan tahun ke tahun (YoY %) membutuhkan data minimal dari **2 tahun observasi berbeda** "
            "untuk filter yang dipilih. Silakan perluas **Rentang Tanggal** di sidebar."
        )
    else:
        st.caption(
            f"Menampilkan hasil untuk **{len(yoy_filtered)} stasiun** | "
            f"Musim: **{', '.join(selected_seasons)}** | "
            f"Rentang: **{start_date.strftime('%d %b %Y')} – {end_date.strftime('%d %b %Y')}**"
        )

        # Heatmap YoY % seluruh stasiun & polutan
        fig4, ax4 = plt.subplots(figsize=(11, 6))
        sns.heatmap(
            yoy_filtered.set_index('station')[pollutants],
            annot=True, fmt=".2f", cmap="RdYlGn_r", center=0, linewidths=0.5, ax=ax4
        )
        ax4.set_title("Rata-rata Perubahan Tahunan (YoY %) Setelah Kontrol Cuaca", fontsize=13, fontweight='bold')
        ax4.set_xlabel("Polutan / Partikulat")
        ax4.set_ylabel("Stasiun")
        st.pyplot(fig4)

        # Ranking stasiun untuk polutan pilihan
        selected_pol = st.selectbox("Pilih Polutan untuk Melihat Peringkat Tren Penurunan:", pollutants)
        ranked = yoy_filtered.dropna(subset=[selected_pol]).sort_values(by=selected_pol, ascending=False)

        fig5, ax5 = plt.subplots(figsize=(10, 4.5))
        colors = ['#d9534f' if val >= 0 else '#5cb85c' for val in ranked[selected_pol]]
        ax5.barh(ranked['station'], ranked[selected_pol], color=colors)
        ax5.axvline(0, color='black', linewidth=0.8)
        ax5.set_title(f"Peringkat Perubahan YoY % {selected_pol} (Terkontrol Cuaca) per Stasiun", fontsize=12, fontweight='bold')
        ax5.set_xlabel("Rata-rata Perubahan YoY (%) — Negatif = Membaik / Menurun")
        ax5.set_ylabel("Stasiun")
        for idx, val in enumerate(ranked[selected_pol]):
            ax5.text(val + (0.2 if val >= 0 else -0.2), idx, f"{val:.2f}%", va='center',
                     ha='left' if val >= 0 else 'right', fontsize=9)
        st.pyplot(fig5)

        with st.expander("📋 Lihat Tabel Data Persentase Perubahan YoY (%)"):
            st.dataframe(yoy_filtered.set_index('station'), use_container_width=True)

        st.info(
            "**Rekomendasi Aksi (Pertanyaan 2):** Stasiun dengan nilai YoY % paling tinggi (atau paling kecil penurunannya / "
            "berwarna merah) merupakan prioritas utama untuk **pengetatan pengawasan regulasi pengurangan emisi lokal**."
        )

st.caption("Dashboard dibuat oleh Aquila Putra Njatakoesoema (ID Dicoding: quillywilly) | Dataset: Beijing Multi-Site Air-Quality (2013–2017)")