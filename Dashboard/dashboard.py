import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# ---------------------------------------------------------
# 1. PAGE CONFIG & STYLING
# ---------------------------------------------------------
st.set_page_config(
    page_title="Beijing Air Quality Dashboard (2013–2017)",
    page_icon="🌫️",
    layout="wide",
)

# Warm/neutral editorial palette (no blue)
PALETTE_MAIN = "#C05621"      # Burnt orange / terracotta
PALETTE_SECONDARY = "#2F855A" # Sage / forest green
PALETTE_ACCENT = "#D69E2E"    # Amber
PALETTE_DARK = "#2D3748"      # Charcoal
sns.set_theme(style="whitegrid", font_scale=1.0)

# ---------------------------------------------------------
# 2. LOAD DATA
# ---------------------------------------------------------
@st.cache_data
def load_data():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    possible_paths = [
        os.path.join(base_dir, "main_data.csv"),
        "dashboard/main_data.csv",
        "main_data.csv",
    ]
    for path in possible_paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            break
    else:
        st.error("File `main_data.csv` not found. Please place it inside the `dashboard/` folder.")
        st.stop()

    # Ensure datetime column exists
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"])
    elif {"year", "month", "day"}.issubset(df.columns):
        hour_col = df["hour"] if "hour" in df.columns else 0
        df["datetime"] = pd.to_datetime(
            dict(year=df["year"], month=df["month"], day=df["day"], hour=hour_col),
            errors="coerce",
        )

    if "year" not in df.columns and "datetime" in df.columns:
        df["year"] = df["datetime"].dt.year
    if "month" not in df.columns and "datetime" in df.columns:
        df["month"] = df["datetime"].dt.month
    if "hour" not in df.columns and "datetime" in df.columns:
        df["hour"] = df["datetime"].dt.hour

    return df

df = load_data()

# ---------------------------------------------------------
# 3. SIDEBAR FILTERS
# ---------------------------------------------------------
st.sidebar.title("Filters")
st.sidebar.markdown("Filter the Beijing Air Quality dataset (2013–2017).")

all_stations = sorted(df["station"].dropna().unique()) if "station" in df.columns else []
selected_stations = st.sidebar.multiselect(
    "Monitoring Station",
    options=all_stations,
    default=all_stations,
)

all_years = sorted(df["year"].dropna().astype(int).unique()) if "year" in df.columns else []
selected_years = st.sidebar.multiselect(
    "Year",
    options=all_years,
    default=all_years,
)

filtered_df = df.copy()
if selected_stations and "station" in filtered_df.columns:
    filtered_df = filtered_df[filtered_df["station"].isin(selected_stations)]
if selected_years and "year" in filtered_df.columns:
    filtered_df = filtered_df[filtered_df["year"].isin(selected_years)]

if filtered_df.empty:
    st.warning("No data matches your selected filters. Please adjust the sidebar.")
    st.stop()

# ---------------------------------------------------------
# 4. HEADER & KPI METRICS
# ---------------------------------------------------------
st.title("Beijing Air Quality Dashboard (2013–2017)")
st.markdown(
    "Interactive overview of **PM2.5** and major air pollutants across Beijing monitoring stations."
)

col1, col2, col3, col4 = st.columns(4)
with col1:
    avg_pm25 = filtered_df["PM2.5"].mean() if "PM2.5" in filtered_df.columns else float("nan")
    st.metric("Average PM2.5 (µg/m³)", f"{avg_pm25:.1f}")
with col2:
    max_pm25 = filtered_df["PM2.5"].max() if "PM2.5" in filtered_df.columns else float("nan")
    st.metric("Peak PM2.5 (µg/m³)", f"{max_pm25:.0f}")
with col3:
    avg_pm10 = filtered_df["PM10"].mean() if "PM10" in filtered_df.columns else float("nan")
    st.metric("Average PM10 (µg/m³)", f"{avg_pm10:.1f}")
with col4:
    avg_temp = filtered_df["TEMP"].mean() if "TEMP" in filtered_df.columns else float("nan")
    st.metric("Average Temp (°C)", f"{avg_temp:.1f}")

st.divider()

# ---------------------------------------------------------
# 5. VISUALIZATIONS
# ---------------------------------------------------------
row1_left, row1_right = st.columns(2)

# Chart 1: Monthly PM2.5 Trend
with row1_left:
    st.subheader("Monthly Average PM2.5 Trend")
    if {"year", "month", "PM2.5"}.issubset(filtered_df.columns):
        monthly = (
            filtered_df.groupby(["year", "month"], as_index=False)["PM2.5"]
            .mean()
            .sort_values(["year", "month"])
        )
        monthly["period"] = pd.to_datetime(
            monthly["year"].astype(str) + "-" + monthly["month"].astype(str) + "-01"
        )
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(monthly["period"], monthly["PM2.5"], color=PALETTE_MAIN, linewidth=2.2)
        ax.fill_between(monthly["period"], monthly["PM2.5"], color=PALETTE_MAIN, alpha=0.12)
        ax.set_xlabel("Date")
        ax.set_ylabel("PM2.5 (µg/m³)")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        sns.despine()
        st.pyplot(fig)
        plt.close(fig)

# Chart 2: Average PM2.5 by Station
with row1_right:
    st.subheader("Average PM2.5 by Station")
    if {"station", "PM2.5"}.issubset(filtered_df.columns):
        station_avg = (
            filtered_df.groupby("station", as_index=False)["PM2.5"]
            .mean()
            .sort_values("PM2.5", ascending=True)
        )
        colors = [
            PALETTE_MAIN if val == station_avg["PM2.5"].max() else PALETTE_SECONDARY
            for val in station_avg["PM2.5"]
        ]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh(station_avg["station"], station_avg["PM2.5"], color=colors)
        ax.set_xlabel("Average PM2.5 (µg/m³)")
        ax.set_ylabel("")
        ax.grid(axis="x", linestyle="--", alpha=0.5)
        sns.despine()
        st.pyplot(fig)
        plt.close(fig)

row2_left, row2_right = st.columns(2)

# Chart 3: Hourly PM2.5 Pattern
with row2_left:
    st.subheader("Hourly PM2.5 Pattern")
    if {"hour", "PM2.5"}.issubset(filtered_df.columns):
        hourly = filtered_df.groupby("hour", as_index=False)["PM2.5"].mean()
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(hourly["hour"], hourly["PM2.5"], color=PALETTE_ACCENT, marker="o", linewidth=2.2)
        ax.set_xticks(range(0, 24, 2))
        ax.set_xlabel("Hour of Day")
        ax.set_ylabel("Average PM2.5 (µg/m³)")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        sns.despine()
        st.pyplot(fig)
        plt.close(fig)

# Chart 4: Pollutant Correlation Heatmap
with row2_right:
    st.subheader("Pollutant & Weather Correlation")
    candidate_cols = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "WSPM"]
    avail_cols = [c for c in candidate_cols if c in filtered_df.columns]
    if len(avail_cols) >= 2:
        corr = filtered_df[avail_cols].corr()
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.heatmap(
            corr,
            annot=True,
            fmt=".2f",
            cmap="YlOrBr",
            linewidths=0.5,
            ax=ax,
        )
        st.pyplot(fig)
        plt.close(fig)

st.caption("Source: Beijing Multi-Site Air Quality Dataset (2013–2017)")