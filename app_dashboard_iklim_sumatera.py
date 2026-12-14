import datetime
import math
import re
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import requests
import base64
import json

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# ============================================================
# KONFIGURASI HALAMAN & SESSION STATE
# ============================================================

if "results" not in st.session_state:
    st.session_state["results"] = {}

if "github_checked" not in st.session_state:
    st.session_state["github_checked"] = set()

st.set_page_config(
    page_title="Dashboard Iklim Sumatera",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CSS (TERMASUK PERBAIKAN KONTRAS DARK MODE)
# ============================================================

st.markdown("""
<style>
.stApp {
    background:#ffffff;
    color:#173b60;
}

section[data-testid="stSidebar"] {
    background:linear-gradient(180deg,#f4f8fc 0%,#edf4fa 100%);
    border-right:1px solid #dce7f2;
}

section[data-testid="stSidebar"] * {
    color:#173b60;
}

[data-testid="stMetricValue"] {
    color:#123d72 !important;
    font-weight:800 !important;
}

[data-testid="stMetricLabel"] p {
    color:#3f5872 !important;
    font-weight:600 !important;
}

[data-testid="stWidgetLabel"] p {
    color:#173b60 !important;
    font-weight:600 !important;
}

.main-title {
    text-align:center;
    color:#12467a;
    font-size:30px;
    font-weight:800;
    line-height:1.25;
    margin-bottom:4px;
}

.subtitle {
    text-align:center;
    color:#58718b;
    font-size:15px;
    margin-bottom:18px;
}

.blue-line {
    height:2px;
    background:#d5e7f8;
    margin:14px 0 22px;
}

.section-title {
    color:#123f72;
    font-size:21px;
    font-weight:750;
    margin:18px 0 10px;
}

.profile-box {
    background:linear-gradient(135deg,#f2f8ff,#eaf4fd);
    border:1px solid #cfe3f6;
    border-radius:10px;
    padding:17px 21px;
    margin-bottom:18px;
}

.profile-item {
    font-size:14px;
    color:#173b60;
    line-height:1.9;
}

.metric-card {
    border-radius:10px;
    padding:15px 19px;
    min-height:105px;
    border:1px solid #dce8f4;
    margin-bottom:10px;
}

.metric-blue { background:#edf6ff; }
.metric-green { background:#eefaf3; }
.metric-yellow { background:#fff9e9; }
.metric-red { background:#fff0f1; }

.metric-label {
    color:#3f5872;
    font-size:13px;
}

.metric-value {
    color:#123d72;
    font-size:25px;
    font-weight:800;
}

.metric-unit {
    color:#71849a;
    font-size:12px;
}

.wave-card {
    border-radius:12px;
    padding:18px 22px;
    margin-top:10px;
    margin-bottom:16px;
}

.wave-title {
    font-size:18px;
    font-weight:800;
    margin-bottom:6px;
}

.wave-subtitle {
    font-size:14px;
    font-weight:600;
    margin-bottom:10px;
}

.wave-list {
    font-size:14px;
    line-height:1.7;
    margin:0;
    padding-left:20px;
}

.footer-box {
    background:#edf6ff;
    border:1px solid #d0e5fa;
    border-radius:9px;
    padding:12px 17px;
    color:#285581;
    font-size:13px;
    margin-top:20px;
}

.stButton > button {
    width:100%;
    border-radius:8px;
    border:none;
    background:#147de5;
    color:white !important;
    font-weight:700;
}

.stButton > button:hover {
    background:#0d69c7;
    color:white !important;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# KONSTANTA PENELITIAN (KONSISTEN DENGAN COLAB)
# ============================================================

DATASETS = {
    "Stasiun Minangkabau": "minang kabau data FIX.xlsx",
    "Stasiun Pesawaran": "pesawaran data FIX.xlsx",
    "Stasiun Maritim Panjang": "Maritim panjang data FIX.xlsx"
}

# Stasiun pesisir barat yang menghadap langsung Samudra Hindia (Wilayah Kerja Stamar Teluk Bayur)
SAMUDRA_HINDIA_STATIONS = {
    "Stasiun Minangkabau"
}

# Klimatologi tinggi gelombang alun (Swell) dasar Samudra Hindia Barat Sumatera per bulan (meter)
# Berdasarkan pola angin monsun (DJF = Monsun Barat, MAM = Peralihan I, JJA = Monsun Timur/Swell Selatan, SON = Peralihan II)
SWELL_SAMUDRA_HINDIA_BULANAN = {
    1: 1.25, 2: 1.15, 3: 0.90,
    4: 0.85, 5: 1.05, 6: 1.25,
    7: 1.40, 8: 1.35, 9: 1.15,
    10: 1.05, 11: 1.15, 12: 1.25,
}

TARGET_VAR = "RR"
CLIMATE_PREDICTORS = ["TN", "TX", "TAVG", "RH_AVG", "FF_X", "FF_AVG"]
REQUIRED_COLUMNS = ["YEAR", "DOY", "TN", "TX", "TAVG", "RH_AVG", "RR", "SS", "FF_X", "FF_AVG"]
USE_SS = False

PARAMETER_INFO = {
    "RR": "Curah Hujan (Target Utama)",
    "TN": "Temperatur Minimum",
    "TX": "Temperatur Maksimum",
    "TAVG": "Temperatur Rata-rata",
    "RH_AVG": "Kelembapan Relatif Rata-rata",
    "FF_X": "Kecepatan Angin Maksimum",
    "FF_AVG": "Kecepatan Angin Rata-rata",
    "SS": "Lama Penyinaran Matahari (Audit Data)"
}

LAGS = (1, 2, 3)
TRAIN_RATIO = 0.70
N_SPLITS = 5
FORECAST_MONTHS = 360
MS_TO_KNOT = 1.94384

RF_PARAMS = {
    "n_estimators": 200,
    "random_state": 42,
    "min_samples_leaf": 2,
    "max_features": 1.0,
    "n_jobs": -1
}


# ============================================================
# FUNGSI POLA HARIAN (DOY) & ANALISIS GELOMBANG AIR LAUT
# ============================================================

def build_daily_doy_profiles(daily_df, monthly_df):
    d = daily_df.copy()
    d["DOY_NUM"] = d["DATE"].dt.dayofyear
    d["MONTH_NUM"] = d["DATE"].dt.month

    m_clim = monthly_df.copy()
    m_clim["MONTH_NUM"] = m_clim["MONTH"].dt.month
    month_means = m_clim.groupby("MONTH_NUM")[["RR", "FF_AVG", "FF_X"]].mean()

    doy_group = d.groupby("DOY_NUM").agg(
        MONTH_NUM=("MONTH_NUM", "first"),
        rr_doy_mean=("RR", "mean"),
        ff_avg_doy_mean=("FF_AVG", "mean"),
        ff_x_doy_mean=("FF_X", "mean"),
        ff_x_doy_p90=("FF_X", lambda s: float(np.nanpercentile(s, 90)) if s.notna().any() else np.nan)
    ).reset_index()

    profiles = {}
    for _, row in doy_group.iterrows():
        doy_i = int(row["DOY_NUM"])
        m_i = int(row["MONTH_NUM"])
        m_rr = float(month_means.loc[m_i, "RR"]) if m_i in month_means.index else 1.0
        m_ff_avg = float(month_means.loc[m_i, "FF_AVG"]) if m_i in month_means.index else 1.0
        m_ff_x = float(month_means.loc[m_i, "FF_X"]) if m_i in month_means.index else 1.0

        rr_ratio = float(row["rr_doy_mean"]) / m_rr if (pd.notna(row["rr_doy_mean"]) and m_rr > 0) else (1.0 / 30.0)
        ff_avg_ratio = float(row["ff_avg_doy_mean"]) / m_ff_avg if (pd.notna(row["ff_avg_doy_mean"]) and m_ff_avg > 0) else 1.0
        ff_x_ratio = float(row["ff_x_doy_mean"]) / m_ff_x if (pd.notna(row["ff_x_doy_mean"]) and m_ff_x > 0) else 1.0
        gust_ratio = float(row["ff_x_doy_p90"]) / m_ff_x if (pd.notna(row["ff_x_doy_p90"]) and m_ff_x > 0) else ff_x_ratio

        profiles[doy_i] = {
            "rr_ratio": rr_ratio,
            "ff_avg_ratio": ff_avg_ratio,
            "ff_x_ratio": ff_x_ratio,
            "gust_ratio": gust_ratio
        }
    return profiles


def estimate_daily_from_monthly(target_date, rr_monthly, ff_avg_monthly, ff_x_monthly, doy_profiles):
    doy_i = pd.Timestamp(target_date).dayofyear
    default_prof = {
        "rr_ratio": 1.0 / 30.0,
        "ff_avg_ratio": 1.0,
        "ff_x_ratio": 1.0,
        "gust_ratio": 1.15
    }
    prof = doy_profiles.get(doy_i) or doy_profiles.get(min(doy_i, 365), default_prof)
    rr_daily = max(0.0, float(rr_monthly) * prof["rr_ratio"])
    ff_avg_daily = max(0.0, float(ff_avg_monthly) * prof["ff_avg_ratio"])
    ff_x_daily = max(ff_avg_daily, float(ff_x_monthly) * prof["ff_x_ratio"])
    ff_gust_daily = max(ff_x_daily, float(ff_x_monthly) * prof["gust_ratio"])
    return rr_daily, ff_avg_daily, ff_x_daily, ff_gust_daily


def classify_daily_rainfall(rr_daily_mm):
    if rr_daily_mm < 0.5:
        return "Berawan / Tidak Hujan (< 0,5 mm/hari)"
    elif rr_daily_mm <= 20.0:
        return "Hujan Ringan (0,5–20 mm/hari)"
    elif rr_daily_mm <= 50.0:
        return "Hujan Sedang (20–50 mm/hari)"
    elif rr_daily_mm <= 100.0:
        return "Hujan Lebat (50–100 mm/hari)"
    else:
        return "Hujan Sangat Lebat (> 100 mm/hari)"


def evaluate_sea_wave_advisory(
    rr_daily,
    ff_avg_ms,
    ff_x_ms,
    ff_gust_ms=None,
    rr_monthly=None,
    station_name="",
    date_label="",
    month_num=1
):
    ff_avg_knot = float(ff_avg_ms) * MS_TO_KNOT
    ff_x_knot = float(ff_x_ms) * MS_TO_KNOT
    ff_gust_val = float(ff_gust_ms) if ff_gust_ms is not None else float(ff_x_ms)
    rain_status = classify_daily_rainfall(rr_daily)
    rr_m_val = float(rr_monthly) if rr_monthly is not None else float(rr_daily) * 30.0
    hadap_samudra = station_name in SAMUDRA_HINDIA_STATIONS

    # 1. Koreksi kecepatan angin stasiun darat (bandara/pesisir) ke permukaan laut lepas (Hsu, 1981)
    # Stasiun Minangkabau (bandara darat menghadap Samudra Hindia terbuka): faktor 1.65
    # Stasiun Pesawaran & Maritim Panjang (perairan semi-tertutup Teluk Lampung): faktor 1.25
    k_sea = 1.65 if hadap_samudra else 1.25

    u_avg_ms = float(ff_avg_ms) * k_sea
    u_max_ms = float(ff_x_ms) * k_sea
    u_gust_ms = ff_gust_val * k_sea
    u_max_knot = u_max_ms * MS_TO_KNOT
    u_gust_knot = u_gust_ms * MS_TO_KNOT

    # 2. Gelombang bangkitan angin lokal (Wind Sea) berdasarkan WMO / Pierson-Moskowitz
    hs_wind_min = 0.0246 * (u_avg_ms ** 2)
    hs_wind_max = 0.0246 * (u_max_ms ** 2)
    hs_wind_p90 = 0.0246 * (u_gust_ms ** 2)

    # 3. Superposisi dengan Gelombang Alun (Swell) Klimatologis Regional
    # Di perairan barat Sumatera (Samudra Hindia), swell samudra mendominasi gelombang dasar (0.85 - 1.40 m)
    # Di perairan Teluk Lampung (Pesawaran & Panjang), teluk terlindung dari swell samudra terbuka (~0.20 m)
    if hadap_samudra:
        h_swell = SWELL_SAMUDRA_HINDIA_BULANAN.get(int(month_num), 1.15)
    else:
        h_swell = 0.20

    # 4. Koreksi konvektif curah hujan harian & akumulasi bulanan
    koreksi_hujan = 0.18 if rr_daily >= 50.0 else (0.10 if rr_daily >= 20.0 else (0.04 if rr_daily >= 3.0 else 0.0))
    if rr_m_val >= 350.0:
        koreksi_hujan += 0.05

    hs_min = math.sqrt(hs_wind_min ** 2 + (0.95 * h_swell) ** 2) + koreksi_hujan
    hs_max = math.sqrt(hs_wind_max ** 2 + (1.05 * h_swell) ** 2) + koreksi_hujan
    hs_peak_p90 = math.sqrt(hs_wind_p90 ** 2 + (1.15 * h_swell) ** 2) + koreksi_hujan

    hs_min = round(max(0.10, hs_min), 2)
    hs_max = round(max(hs_min + 0.05, hs_max), 2)
    hs_peak_p90 = round(max(hs_max, hs_peak_p90), 2)

    hs_range_text = f"{hs_min:.2f} – {hs_max:.2f} m".replace(".", ",")
    hs_p90_text = f"{hs_peak_p90:.2f} m".replace(".", ",")

    # 5. Klasifikasi kategori gelombang resmi maritim BMKG berdasarkan Hs_max
    if hs_max > 4.00 or u_max_knot >= 27.0:
        level = 4
    elif hs_max >= 2.50 or u_max_knot >= 21.0:
        level = 3
    elif hs_max >= 1.25 or u_max_knot >= 15.0:
        level = 2
    else:
        level = 1

    header_ctx = f"pada **{date_label}** " if date_label else ""
    zona_ket = "pesisir barat Samudra Hindia (Wilayah Kerja Stamar Teluk Bayur)" if hadap_samudra else "perairan Teluk Lampung"
    detail_empiris = (
        f"Angin laut terkoreksi {u_max_knot:.1f} knot + Swell Samudra {h_swell:.2f} m "
        f"(potensi puncak P90 hingga {hs_p90_text})"
    ) if hadap_samudra else (
        f"Angin laut terkoreksi {u_max_knot:.1f} knot (potensi puncak P90 {u_gust_knot:.1f} knot "
        f"dengan gelombang hingga {hs_p90_text})"
    )

    if level == 4:
        ringkasan = (
            f"Berbahaya bagi seluruh aktivitas pelayaran {header_ctx}di {zona_ket} ({station_name}). "
            f"Estimasi tinggi gelombang mencapai {hs_range_text} ({detail_empiris})."
        )
        return {
            "level": 4,
            "kategori": "GELOMBANG SANGAT TINGGI – EKSTREM (> 4,00 m)",
            "tinggi_gelombang": hs_range_text,
            "hs_p90_text": hs_p90_text,
            "status_hujan": rain_status,
            "ff_avg_knot": ff_avg_knot,
            "ff_x_knot": ff_x_knot,
            "bg_color": "#fff0f1",
            "border_color": "#e53935",
            "text_color": "#8e1919",
            "icon": "🚨",
            "ringkasan": ringkasan,
            "saran_list": [
                "<b>Seluruh Armada Kapal (Nelayan, Tongkang, Ferry, Kargo):</b> Tunda keberangkatan dan berlindung di pelabuhan terdekat hingga cuaca mereda.",
                "<b>Aktivitas Pesisir & Wisata Bahari:</b> Dilarang beraktivitas di bibir pantai karena risiko gelombang pasang tinggi dan arus balik (rip current) kuat.",
                f"<b>Pengaruh Curah Hujan ({rr_daily:.1f} mm/hari | {rr_m_val:.1f} mm/bln):</b> {rain_status} memperburuk jarak pandang di laut dan memicu badai lokal (squall)."
            ]
        }

    elif level == 3:
        ringkasan = (
            f"Siaga gelombang tinggi {header_ctx}di {zona_ket} ({station_name}). "
            f"Estimasi tinggi gelombang mencapai {hs_range_text} ({detail_empiris}) berisiko tinggi bagi transportasi laut."
        )
        return {
            "level": 3,
            "kategori": "GELOMBANG TINGGI (2,50 – 4,00 m)",
            "tinggi_gelombang": hs_range_text,
            "hs_p90_text": hs_p90_text,
            "status_hujan": rain_status,
            "ff_avg_knot": ff_avg_knot,
            "ff_x_knot": ff_x_knot,
            "bg_color": "#fff5eb",
            "border_color": "#fb8c00",
            "text_color": "#8a4200",
            "icon": "⚠️",
            "ringkasan": ringkasan,
            "saran_list": [
                "<b>Perahu Nelayan & Kapal Tongkang:</b> Sangat tidak disarankan melaut karena kecepatan angin dan alun gelombang melampaui batas aman kapal kecil.",
                "<b>Kapal Ferry / Penyeberangan:</b> Harap waspada tinggi terhadap gelombang di atas 2,5 m saat melintasi perairan terbuka.",
                "<b>Kapal Kargo / Ukuran Besar:</b> Pantau pembaruan cuaca maritim secara berkala dan sesuaikan kecepatan olah gerak kapal.",
                f"<b>Pengaruh Curah Hujan ({rr_daily:.1f} mm/hari | {rr_m_val:.1f} mm/bln):</b> {rain_status} berpotensi memicu hembusan angin kencang sesaat (squall) dan gelombang pecah di muara pesisir."
            ]
        }

    elif level == 2:
        ringkasan = (
            f"Waspada gelombang kategori sedang {header_ctx}di {zona_ket} ({station_name}). "
            f"Estimasi tinggi gelombang mencapai {hs_range_text} ({detail_empiris}) disertai hujan {rr_daily:.1f} mm/hari ({rr_m_val:.1f} mm/bln)."
        )
        return {
            "level": 2,
            "kategori": "GELOMBANG SEDANG – WASPADA (1,25 – 2,50 m)",
            "tinggi_gelombang": hs_range_text,
            "hs_p90_text": hs_p90_text,
            "status_hujan": rain_status,
            "ff_avg_knot": ff_avg_knot,
            "ff_x_knot": ff_x_knot,
            "bg_color": "#fff9e6",
            "border_color": "#fbc02d",
            "text_color": "#735600",
            "icon": "🌊",
            "ringkasan": ringkasan,
            "saran_list": [
                "<b>Perahu Nelayan Tradisional:</b> Harap berhati-hati, batasi jarak melaut di sekitar perairan dangkal/teluk, dan waspadai perubahan arah angin mendadak.",
                "<b>Kapal Tongkang:</b> Perhatikan keseimbangan dan pengikatan muatan karena gelombang 1,25 – 2,50 m mulai memengaruhi oleng kapal.",
                "<b>Kapal Ferry & Kapal Besar:</b> Relatif aman beroperasi dengan tetap memperhatikan jarak pandang saat turun hujan.",
                f"<b>Pengaruh Curah Hujan ({rr_daily:.1f} mm/hari | {rr_m_val:.1f} mm/bln):</b> {rain_status} dapat menurunkan jarak pandang perairan serta memicu peningkatan tinggi gelombang lokal saat awan hujan melintas."
            ]
        }

    else:
        if rr_m_val > 280.0:
            rain_note = f"{rain_status} dengan akumulasi bulanan tinggi ({rr_m_val:.1f} mm/bln), sehingga nelayan tetap perlu mewaspadai hujan lokal pada sore/malam hari."
        else:
            rain_note = f"{rain_status} tergolong kondusif dengan jarak pandang perairan yang cerah."

        ringkasan = (
            f"Kondisi perairan {zona_ket} ({station_name}) {header_ctx}relatif tenang hingga rendah "
            f"dengan estimasi tinggi gelombang {hs_range_text} ({detail_empiris})."
        )
        return {
            "level": 1,
            "kategori": "GELOMBANG TENANG – RENDAH (0,15 – 1,25 m)",
            "tinggi_gelombang": hs_range_text,
            "hs_p90_text": hs_p90_text,
            "status_hujan": rain_status,
            "ff_avg_knot": ff_avg_knot,
            "ff_x_knot": ff_x_knot,
            "bg_color": "#eefaf3",
            "border_color": "#2e7d32",
            "text_color": "#1b5e20",
            "icon": "✅",
            "ringkasan": ringkasan,
            "saran_list": [
                "<b>Perahu Nelayan & Kapal Tongkang:</b> Aman untuk melaut dan melakukan aktivitas penangkapan ikan maupun bongkar muat di pelabuhan.",
                "<b>Kapal Ferry & Kapal Besar:</b> Kondisi pelayaran normal, stabil, dan kondusif.",
                f"<b>Pengaruh Curah Hujan ({rr_daily:.1f} mm/hari | {rr_m_val:.1f} mm/bln):</b> {rain_note}"
            ]
        }


# ============================================================
# PENYIMPANAN HASIL PERMANEN KE GITHUB (TERPISAH PER STASIUN)
# ============================================================

def github_config():
    try:
        token = st.secrets["GITHUB_TOKEN"]
        owner = st.secrets["GITHUB_OWNER"]
        repo = st.secrets["GITHUB_REPO"]
        branch = st.secrets.get("GITHUB_BRANCH", "main")
    except Exception:
        return None

    if not token or not owner or not repo:
        return None

    return {
        "token": str(token),
        "owner": str(owner),
        "repo": str(repo),
        "branch": str(branch)
    }


def github_headers(token):
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json"
    }


def github_result_path(station):
    station_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", station.strip()).strip("_")
    return f"hasil_model/{station_slug}/RR/hasil.json"


def _df_to_records(df):
    data = df.copy()
    for col in data.columns:
        if pd.api.types.is_datetime64_any_dtype(data[col]):
            data[col] = data[col].dt.strftime("%Y-%m-%d")
    return data.where(pd.notna(data), None).to_dict(orient="records")


def _records_to_df(records, date_cols=("MONTH",)):
    df = pd.DataFrame(records)
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def normalize_result_dict(res, monthly_ref=None):
    if res is None:
        return None

    tm = res.setdefault("test_metrics", {})
    if "MBE" not in tm or tm["MBE"] is None:
        ev = res.get("evaluation")
        if ev is not None and "Prediksi" in ev.columns and "Aktual" in ev.columns:
            tm["MBE"] = float(np.mean(ev["Prediksi"] - ev["Aktual"]))
        else:
            tm["MBE"] = 0.0

    fc = res.get("forecast")
    if fc is not None and not fc.empty and monthly_ref is not None:
        if "FF_AVG" not in fc.columns or "FF_X" not in fc.columns:
            clim_month = monthly_ref.assign(_m=monthly_ref["MONTH"].dt.month).groupby("_m")[["FF_AVG", "FF_X"]].mean()
            fc = fc.copy()
            m_series = pd.to_datetime(fc["MONTH"]).dt.month
            if "FF_AVG" not in fc.columns:
                fc["FF_AVG"] = m_series.map(clim_month["FF_AVG"]).values
            if "FF_X" not in fc.columns:
                fc["FF_X"] = m_series.map(clim_month["FF_X"]).values
            res["forecast"] = fc

    return res


def github_get_result(station):
    cfg = github_config()
    if cfg is None:
        return None, "Secrets GitHub belum tersedia."

    path = github_result_path(station)
    url = f"https://api.github.com/repos/{cfg['owner']}/{cfg['repo']}/contents/{path}"

    try:
        response = requests.get(
            url,
            headers=github_headers(cfg["token"]),
            params={"ref": cfg["branch"]},
            timeout=20
        )
    except Exception as e:
        return None, f"Gagal terhubung ke GitHub: {e}"

    if response.status_code == 404:
        return None, None

    if response.status_code != 200:
        return None, f"GitHub mengembalikan HTTP {response.status_code}: {response.text[:300]}"

    try:
        payload = response.json()
        content = payload["content"].replace("\n", "")
        decoded = base64.b64decode(content).decode("utf-8")
        saved = json.loads(decoded)

        evaluation_df = _records_to_df(saved["evaluation"], date_cols=("MONTH",))
        saved_metrics = saved["test_metrics"]

        if "MBE" in saved_metrics and saved_metrics["MBE"] is not None:
            mbe_value = float(saved_metrics["MBE"])
        else:
            mbe_value = float(np.mean(evaluation_df["Prediksi"] - evaluation_df["Aktual"]))

        result = {
            "station": saved["station"],
            "target": saved.get("target", TARGET_VAR),
            "audit": saved["audit"],
            "tss_folds": _records_to_df(saved["tss_folds"], date_cols=()),
            "tss_summary": _records_to_df(saved["tss_summary"], date_cols=()),
            "test_metrics": {
                "RMSE": float(saved_metrics["RMSE"]),
                "MAE": float(saved_metrics["MAE"]),
                "MBE": mbe_value,
                "R2": float(saved_metrics["R2"])
            },
            "evaluation": evaluation_df,
            "feature_importance": _records_to_df(saved["feature_importance"], date_cols=()),
            "forecast": _records_to_df(saved["forecast"], date_cols=("MONTH",)),
            "annual": _records_to_df(saved["annual"], date_cols=()),
            "five_year": _records_to_df(saved["five_year"], date_cols=()),
            "ten_year": _records_to_df(saved["ten_year"], date_cols=()),
            "horizon_summary": _records_to_df(saved["horizon_summary"], date_cols=()),
            "features_aux": saved.get("features_aux", []),
            "features_main": saved.get("features_main", [])
        }
        return normalize_result_dict(result), None
    except Exception as e:
        return None, f"Gagal membaca hasil dari GitHub: {e}"


def github_save_result(result):
    cfg = github_config()
    if cfg is None:
        return False, "Secrets GitHub belum tersedia. Pastikan GITHUB_TOKEN, GITHUB_OWNER, GITHUB_REPO, dan GITHUB_BRANCH sudah diisi."

    result = normalize_result_dict(result)
    saved = {
        "station": result["station"],
        "target": result["target"],
        "audit": result["audit"],
        "tss_folds": _df_to_records(result["tss_folds"]),
        "tss_summary": _df_to_records(result["tss_summary"]),
        "test_metrics": {
            "RMSE": float(result["test_metrics"]["RMSE"]),
            "MAE": float(result["test_metrics"]["MAE"]),
            "MBE": float(result["test_metrics"].get("MBE", 0.0)),
            "R2": float(result["test_metrics"]["R2"])
        },
        "evaluation": _df_to_records(result["evaluation"]),
        "feature_importance": _df_to_records(result["feature_importance"]),
        "forecast": _df_to_records(result["forecast"]),
        "annual": _df_to_records(result["annual"]),
        "five_year": _df_to_records(result["five_year"]),
        "ten_year": _df_to_records(result["ten_year"]),
        "horizon_summary": _df_to_records(result["horizon_summary"]),
        "features_aux": list(result["features_aux"]),
        "features_main": list(result["features_main"])
    }

    content = json.dumps(saved, ensure_ascii=False, indent=2)
    encoded = base64.b64encode(content.encode("utf-8")).decode("utf-8")

    path = github_result_path(result["station"])
    url = f"https://api.github.com/repos/{cfg['owner']}/{cfg['repo']}/contents/{path}"
    headers = github_headers(cfg["token"])

    sha = None
    try:
        check = requests.get(
            url,
            headers=headers,
            params={"ref": cfg["branch"]},
            timeout=20
        )
    except Exception as e:
        return False, f"Gagal terhubung ke GitHub: {e}"

    if check.status_code == 200:
        try:
            sha = check.json().get("sha")
        except Exception:
            sha = None
    elif check.status_code != 404:
        return False, f"Gagal memeriksa file GitHub (HTTP {check.status_code}): {check.text[:300]}"

    payload = {
        "message": f"Simpan hasil Random Forest 2-Tahap - {result['station']} - RR",
        "content": encoded,
        "branch": cfg["branch"]
    }
    if sha:
        payload["sha"] = sha

    try:
        response = requests.put(url, headers=headers, json=payload, timeout=30)
    except Exception as e:
        return False, f"Gagal mengirim hasil ke GitHub: {e}"

    if response.status_code in (200, 201):
        return True, None

    return False, f"Gagal menyimpan ke GitHub (HTTP {response.status_code}): {response.text[:500]}"


# ============================================================
# LOAD, PEMBENTUKAN TANGGAL, CLEANING & AGREGASI BULANAN
# ============================================================

@st.cache_data
def load_excel(file_path):
    raw = pd.read_excel(file_path, header=None)

    header_row = None
    for i in range(min(40, len(raw))):
        row = raw.iloc[i].astype(str).str.strip().str.upper().tolist()
        if sum(col in row for col in REQUIRED_COLUMNS) >= 5:
            header_row = i
            break

    df = pd.read_excel(
        file_path,
        header=header_row if header_row is not None else 0
    )
    df.columns = df.columns.astype(str).str.strip().str.upper()
    return df


def create_date(df):
    df = df.copy()

    if "DATE" in df.columns:
        df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce")
        return df

    if "TANGGAL" in df.columns:
        df["DATE"] = pd.to_datetime(df["TANGGAL"], errors="coerce")
        return df

    if "YEAR" in df.columns and "DOY" in df.columns:
        year = pd.to_numeric(df["YEAR"], errors="coerce")
        doy = pd.to_numeric(df["DOY"], errors="coerce")
        df["DATE"] = pd.NaT
        valid = year.notna() & doy.notna()
        base_year = pd.to_datetime(year.loc[valid].astype(int).astype(str), format="%Y", errors="coerce")
        df.loc[valid, "DATE"] = base_year + pd.to_timedelta(doy.loc[valid] - 1, unit="D")
    else:
        df["DATE"] = pd.NaT

    return df


def clean_data(df):
    df = create_date(df)
    numeric_cols = [TARGET_VAR] + CLIMATE_PREDICTORS + ["SS"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    cleaned = df.dropna(subset=["DATE"]).sort_values("DATE").reset_index(drop=True)
    return cleaned


def monthly_data(df):
    df = df.copy()
    df["MONTH"] = df["DATE"].dt.to_period("M").dt.to_timestamp()

    aggregation = {}
    for col in CLIMATE_PREDICTORS:
        if col in df.columns:
            aggregation[col] = "mean"

    if TARGET_VAR in df.columns:
        aggregation[TARGET_VAR] = "sum"

    if "SS" in df.columns:
        aggregation["SS"] = "sum"

    grouped = df.groupby("MONTH").agg(aggregation).reset_index().sort_values("MONTH").reset_index(drop=True)
    return grouped


def build_station_audit(station_name, raw_df, daily_full, monthly_full, lagged_df):
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
    return {
        "Stasiun": station_name,
        "Data Harian": int(len(daily_full)),
        "Data Bulanan": int(len(monthly_full)),
        "Observasi Lag": int(len(lagged_df)),
        "Periode Awal": monthly_full["MONTH"].min().strftime("%Y-%m"),
        "Periode Akhir": monthly_full["MONTH"].max().strftime("%Y-%m"),
        "Kolom Lengkap": "Ya" if not missing_cols else f"Kurang: {', '.join(missing_cols)}",
        "USE_SS": "False (Audit saja)"
    }


@st.cache_data(show_spinner=False)
def audit_all_stations():
    rows = []
    for st_name, fname in DATASETS.items():
        fpath = Path(fname)
        if not fpath.exists():
            rows.append({
                "Stasiun": st_name,
                "Data Harian": 0,
                "Data Bulanan": 0,
                "Observasi Lag": 0,
                "Periode Awal": "-",
                "Periode Akhir": "-",
                "Kolom Lengkap": f"File {fname} tidak ditemukan",
                "USE_SS": "False (Audit saja)"
            })
            continue

        raw_df = load_excel(str(fpath))
        daily_all = clean_data(raw_df)
        daily_full = daily_all[(daily_all["DATE"] >= pd.Timestamp("1985-01-01")) & (daily_all["DATE"] <= pd.Timestamp("2025-12-31"))].copy()
        monthly_full = monthly_data(daily_full)
        lagged_df, _, _ = create_two_stage_features(monthly_full)
        rows.append(build_station_audit(st_name, raw_df, daily_full, monthly_full, lagged_df))

    return pd.DataFrame(rows)


# ============================================================
# FEATURE ENGINEERING (23 FITUR MODEL BANTU & 17 FITUR MODEL UTAMA)
# ============================================================

def create_two_stage_features(monthly_df):
    cols_needed = ["MONTH", TARGET_VAR] + CLIMATE_PREDICTORS
    data = monthly_df[cols_needed].sort_values("MONTH").copy()

    features_aux = []
    for col in CLIMATE_PREDICTORS:
        for lag in LAGS:
            col_name = f"{col}_lag{lag}"
            data[col_name] = data[col].shift(lag)
            features_aux.append(col_name)

    for lag in LAGS:
        col_name = f"{TARGET_VAR}_lag{lag}"
        data[col_name] = data[TARGET_VAR].shift(lag)
        features_aux.append(col_name)

    month_num = data["MONTH"].dt.month
    data["month_sin"] = np.sin(2 * np.pi * month_num / 12)
    data["month_cos"] = np.cos(2 * np.pi * month_num / 12)

    features_aux.extend(["month_sin", "month_cos"])

    lag1_cols = [f"{col}_lag1" for col in CLIMATE_PREDICTORS]
    rr_lag_cols = [f"{TARGET_VAR}_lag{lag}" for lag in LAGS]
    features_main = CLIMATE_PREDICTORS + lag1_cols + rr_lag_cols + ["month_sin", "month_cos"]

    data = data.dropna().reset_index(drop=True)
    return data, features_aux, features_main


# ============================================================
# PIPELINE & PREDIKSI REKURSIF DUA TAHAP
# ============================================================

def build_rf_pipeline():
    return Pipeline([
        ("scaler", MinMaxScaler()),
        ("rf", RandomForestRegressor(**RF_PARAMS))
    ])


def fit_two_stage_models(train_df, features_aux, features_main):
    X_aux = train_df[features_aux].values
    Y_aux = train_df[CLIMATE_PREDICTORS].values

    model_aux = build_rf_pipeline()
    model_aux.fit(X_aux, Y_aux)

    X_main = train_df[features_main].values
    y_main = train_df[TARGET_VAR].values

    model_main = build_rf_pipeline()
    model_main.fit(X_main, y_main)

    return model_aux, model_main


def recursive_predict(history_df, future_dates, model_aux, model_main, return_climate=False):
    buf = history_df[["MONTH", TARGET_VAR] + CLIMATE_PREDICTORS].sort_values("MONTH").copy()
    climate_hist = {col: buf[col].astype(float).tolist() for col in CLIMATE_PREDICTORS}
    rr_hist = buf[TARGET_VAR].astype(float).tolist()

    preds_rr = []
    preds_climate = []

    for date in pd.to_datetime(future_dates):
        month_num = date.month
        m_sin = np.sin(2 * np.pi * month_num / 12)
        m_cos = np.cos(2 * np.pi * month_num / 12)

        x_aux_row = []
        for col in CLIMATE_PREDICTORS:
            for lag in LAGS:
                x_aux_row.append(climate_hist[col][-lag])
        for lag in LAGS:
            x_aux_row.append(rr_hist[-lag])
        x_aux_row.extend([m_sin, m_cos])

        pred_climate = model_aux.predict(np.array([x_aux_row]))[0]
        preds_climate.append([float(v) for v in pred_climate])

        x_main_row = list(pred_climate)
        for col in CLIMATE_PREDICTORS:
            x_main_row.append(climate_hist[col][-1])
        for lag in LAGS:
            x_main_row.append(rr_hist[-lag])
        x_main_row.extend([m_sin, m_cos])

        pred_rr = float(model_main.predict(np.array([x_main_row]))[0])
        preds_rr.append(pred_rr)

        for idx, col in enumerate(CLIMATE_PREDICTORS):
            climate_hist[col].append(float(pred_climate[idx]))
        rr_hist.append(pred_rr)

    rr_arr = np.array(preds_rr, dtype=float)
    if return_climate:
        climate_df = pd.DataFrame(preds_climate, columns=CLIMATE_PREDICTORS)
        return rr_arr, climate_df
    return rr_arr


def compute_metrics(actual, pred):
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(actual, pred))),
        "MAE": float(mean_absolute_error(actual, pred)),
        "MBE": float(np.mean(pred - actual)),
        "R2": float(r2_score(actual, pred))
    }


# ============================================================
# PELATIHAN, VALIDASI 5-FOLD TSS, TESTING 70:30, & FORECAST
# ============================================================

@st.cache_data(show_spinner=False)
def run_full_research_pipeline(station, raw_df, daily_full, monthly_full, pipeline_version="v3_daily_wave"):
    lagged_df, features_aux, features_main = create_two_stage_features(monthly_full)

    split_idx = int(len(lagged_df) * TRAIN_RATIO)
    train_df = lagged_df.iloc[:split_idx].reset_index(drop=True)
    test_df = lagged_df.iloc[split_idx:].reset_index(drop=True)

    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    fold_rows = []

    for fold_num, (tr_idx, val_idx) in enumerate(tscv.split(train_df), start=1):
        tr_fold = train_df.iloc[tr_idx].reset_index(drop=True)
        val_fold = train_df.iloc[val_idx].reset_index(drop=True)

        m_aux_f, m_main_f = fit_two_stage_models(tr_fold, features_aux, features_main)

        val_start_month = val_fold["MONTH"].min()
        hist_for_val = monthly_full[monthly_full["MONTH"] < val_start_month]
        val_pred = recursive_predict(hist_for_val, val_fold["MONTH"], m_aux_f, m_main_f)
        val_actual = val_fold[TARGET_VAR].values

        m_fold = compute_metrics(val_actual, val_pred)
        fold_rows.append({
            "Fold": f"Fold {fold_num}",
            "Jumlah Train": len(tr_fold),
            "Jumlah Validasi": len(val_fold),
            "Periode Validasi": f"{val_fold['MONTH'].min().strftime('%Y-%m')} s.d. {val_fold['MONTH'].max().strftime('%Y-%m')}",
            "RMSE": m_fold["RMSE"],
            "MAE": m_fold["MAE"],
            "MBE": m_fold["MBE"],
            "R2": m_fold["R2"]
        })

    tss_folds = pd.DataFrame(fold_rows)

    tss_summary = pd.DataFrame([
        {
            "Metrik": metric,
            "Rata-rata (Mean)": float(tss_folds[metric].mean()),
            "Simpangan Baku (Std)": float(tss_folds[metric].std(ddof=1))
        }
        for metric in ["RMSE", "MAE", "MBE", "R2"]
    ])

    m_aux_tr, m_main_tr = fit_two_stage_models(train_df, features_aux, features_main)
    test_start_month = test_df["MONTH"].min()
    hist_for_test = monthly_full[monthly_full["MONTH"] < test_start_month]
    test_pred = recursive_predict(hist_for_test, test_df["MONTH"], m_aux_tr, m_main_tr)
    test_actual = test_df[TARGET_VAR].values

    test_metrics = compute_metrics(test_actual, test_pred)

    evaluation = pd.DataFrame({
        "MONTH": test_df["MONTH"].values,
        "Aktual": test_actual,
        "Prediksi": test_pred
    })

    m_aux_final, m_main_final = fit_two_stage_models(lagged_df, features_aux, features_main)

    feature_importance = pd.DataFrame({
        "Fitur": features_main,
        "Importance": m_main_final.named_steps["rf"].feature_importances_
    }).sort_values("Importance", ascending=False).reset_index(drop=True)

    last_month = monthly_full["MONTH"].max()
    future_dates = pd.date_range(
        start=last_month + pd.offsets.MonthBegin(1),
        periods=FORECAST_MONTHS,
        freq="MS"
    )
    future_pred, future_climate = recursive_predict(
        monthly_full, future_dates, m_aux_final, m_main_final, return_climate=True
    )

    forecast = pd.DataFrame({
        "MONTH": future_dates,
        TARGET_VAR: future_pred,
        "FF_AVG": future_climate["FF_AVG"].values,
        "FF_X": future_climate["FF_X"].values
    })

    annual, five_year, ten_year, horizon_summary = summarize_forecasts(forecast)
    audit = build_station_audit(station, raw_df, daily_full, monthly_full, lagged_df)

    return {
        "station": station,
        "target": TARGET_VAR,
        "audit": audit,
        "tss_folds": tss_folds,
        "tss_summary": tss_summary,
        "test_metrics": test_metrics,
        "evaluation": evaluation,
        "feature_importance": feature_importance,
        "forecast": forecast,
        "annual": annual,
        "five_year": five_year,
        "ten_year": ten_year,
        "horizon_summary": horizon_summary,
        "features_aux": features_aux,
        "features_main": features_main
    }


def summarize_forecasts(forecast):
    df = forecast.copy()
    df["YEAR"] = df["MONTH"].dt.year

    annual = df.groupby("YEAR")[TARGET_VAR].agg(
        Total_Tahunan_mm="sum",
        Rata_Rata_Bulanan_mm="mean",
        Minimum_Bulanan_mm="min",
        Maksimum_Bulanan_mm="max"
    ).reset_index()

    df["Periode_5_Tahun"] = ((df["YEAR"] - 2026) // 5) * 5 + 2026
    df["Label_5_Tahun"] = df["Periode_5_Tahun"].astype(str) + "–" + (df["Periode_5_Tahun"] + 4).astype(str)
    five_year = df.groupby(["Periode_5_Tahun", "Label_5_Tahun"])[TARGET_VAR].agg(
        Total_Curah_Hujan_mm="sum",
        Rata_Rata_Bulanan_mm="mean",
        Minimum_Bulanan_mm="min",
        Maksimum_Bulanan_mm="max"
    ).reset_index().sort_values("Periode_5_Tahun").drop(columns=["Periode_5_Tahun"]).rename(columns={"Label_5_Tahun": "Periode"})
    five_year["Rata_Rata_Tahunan_mm"] = five_year["Total_Curah_Hujan_mm"] / 5.0

    df["Periode_10_Tahun"] = ((df["YEAR"] - 2026) // 10) * 10 + 2026
    df["Label_10_Tahun"] = df["Periode_10_Tahun"].astype(str) + "–" + (df["Periode_10_Tahun"] + 9).astype(str)
    ten_year = df.groupby(["Periode_10_Tahun", "Label_10_Tahun"])[TARGET_VAR].agg(
        Total_Curah_Hujan_mm="sum",
        Rata_Rata_Bulanan_mm="mean",
        Minimum_Bulanan_mm="min",
        Maksimum_Bulanan_mm="max"
    ).reset_index().sort_values("Periode_10_Tahun").drop(columns=["Periode_10_Tahun"]).rename(columns={"Label_10_Tahun": "Periode"})
    ten_year["Rata_Rata_Tahunan_mm"] = ten_year["Total_Curah_Hujan_mm"] / 10.0

    horizons = [
        ("1 Tahun (2026)", 12),
        ("5 Tahun (2026–2030)", 60),
        ("10 Tahun (2026–2035)", 120),
        ("30 Tahun (2026–2055)", 360)
    ]
    horizon_rows = []
    for label, n_months in horizons:
        sub = df.iloc[:n_months]
        n_years = n_months / 12.0
        total_val = float(sub[TARGET_VAR].sum())
        horizon_rows.append({
            "Horizon": label,
            "Jumlah_Bulan": n_months,
            "Total_Curah_Hujan_mm": total_val,
            "Rata_Rata_Tahunan_mm": total_val / n_years,
            "Rata_Rata_Bulanan_mm": float(sub[TARGET_VAR].mean()),
            "Minimum_Bulanan_mm": float(sub[TARGET_VAR].min()),
            "Maksimum_Bulanan_mm": float(sub[TARGET_VAR].max())
        })
    horizon_summary = pd.DataFrame(horizon_rows)

    return annual, five_year, ten_year, horizon_summary


def result_key(station):
    return f"{station}__RR"


def get_station_result_cached(station_name, monthly_ref=None):
    k = result_key(station_name)
    res = st.session_state.get("results", {}).get(k)
    if res is None and k not in st.session_state["github_checked"]:
        st.session_state["github_checked"].add(k)
        res, _ = github_get_result(station_name)
        if res is not None:
            st.session_state.setdefault("results", {})[k] = res

    res = st.session_state.get("results", {}).get(k)
    if res is not None:
        res = normalize_result_dict(res, monthly_ref=monthly_ref)
        st.session_state["results"][k] = res
    return res


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown(
    """
    <div style="
        font-size:20px;
        font-weight:800;
        color:#123f72;">
        📌 Menu Navigasi
    </div>
    """,
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "Pilih Tampilan:",
    [
        "🏠 Dashboard",
        "📊 Validasi & Evaluasi",
        "👤 Profil Peneliti"
    ]
)

st.sidebar.markdown("---")

st.sidebar.markdown(
    """
    <div style="
        font-size:18px;
        font-weight:750;
        color:#123f72;">
        🌍 Wilayah Pesisir
    </div>
    """,
    unsafe_allow_html=True
)

station = st.sidebar.selectbox(
    "Pilih stasiun:",
    list(DATASETS.keys())
)

st.sidebar.markdown(
    """
    <div style="
        font-size:18px;
        font-weight:750;
        color:#123f72;
        margin-top:14px;">
        📅 Rentang Visualisasi
    </div>
    """,
    unsafe_allow_html=True
)

years = list(range(1985, 2026))
start_year = st.sidebar.selectbox("Mulai", years, index=0)
end_year = st.sidebar.selectbox("Selesai", years, index=len(years) - 1)

st.sidebar.markdown(
    """
    <div style="
        font-size:18px;
        font-weight:750;
        color:#123f72;
        margin-top:14px;">
        🎯 Target & Prediktor Model
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.info(
    "**Target (Y):** RR (Curah Hujan Bulanan)\n\n"
    "**6 Prediktor Iklim:** TN, TX, TAVG, RH_AVG, FF_X, FF_AVG\n\n"
    "**SS:** Audit data saja (`USE_SS = False`)"
)

display_param = st.sidebar.selectbox(
    "Parameter grafik eksplorasi:",
    [f"{k} — {v}" for k, v in PARAMETER_INFO.items()],
    index=0
)
display_col = display_param.split(" — ")[0]


# ============================================================
# LOAD DATA STASIUN TERPILIH
# ============================================================

file_path = Path(DATASETS[station])

if not file_path.exists():
    st.error(f"File {file_path.name} tidak ditemukan.")
    st.stop()

with st.spinner("Memuat dataset..."):
    raw = load_excel(str(file_path))
    daily_all = clean_data(raw)

missing_req = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
if missing_req:
    st.error(f"Kolom wajib tidak lengkap pada dataset {station}: {', '.join(missing_req)}")
    st.stop()

daily = daily_all[(daily_all["DATE"] >= pd.Timestamp(f"{start_year}-01-01")) & (daily_all["DATE"] <= pd.Timestamp(f"{end_year}-12-31"))].copy()
monthly = monthly_data(daily)

daily_full = daily_all[(daily_all["DATE"] >= pd.Timestamp("1985-01-01")) & (daily_all["DATE"] <= pd.Timestamp("2025-12-31"))].copy()
monthly_full = monthly_data(daily_full)
doy_profiles = build_daily_doy_profiles(daily_full, monthly_full)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="main-title">
    🌦️ DASHBOARD MACHINE LEARNING UNTUK MEMPREDIKSI<br>
    PERUBAHAN IKLIM WILAYAH PESISIR PANTAI PULAU SUMATERA
    </div>

    <div class="subtitle">
    Prediksi Curah Hujan (RR) Berbasis Random Forest Dua Tahap — Historis 1985–2025 & Forecast 2026–2055
    </div>

    <div class="blue-line"></div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HALAMAN 1: DASHBOARD
# ============================================================

if page == "🏠 Dashboard":

    st.markdown(
        """
        <div class="profile-box">
        <div class="section-title">👤 Profil Peneliti & Akademik</div>
        <div class="profile-item">
        <b>Nama Peneliti:</b> Huriyatul Firdausi
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
        <b>Dosen Pembimbing:</b> Dr. Melly Ariska, S.Pd., M.Sc.
        </div>
        <div class="profile-item">
        <b>NIM:</b> 06111382328074
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
        <b>Program Studi:</b> Pendidikan Fisika
        </div>
        <div class="profile-item">
        <b>Fakultas:</b> Keguruan dan Ilmu Pendidikan
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
        <b>Universitas:</b> Universitas Sriwijaya
        </div>
        <div class="profile-item">
        <b>Tahun:</b> 2026
        </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        ("🗄️ Data Harian", f"{len(daily):,}", "baris (rentang terpilih)", "metric-blue"),
        ("📅 Data Bulanan", f"{len(monthly):,}", "bulan (rentang terpilih)", "metric-green"),
        ("🗓️ Periode Awal", monthly["MONTH"].min().strftime("%Y-%m"), "tahun-bulan", "metric-yellow"),
        ("🗓️ Periode Akhir", monthly["MONTH"].max().strftime("%Y-%m"), "tahun-bulan", "metric-red")
    ]
    for col, card in zip([c1, c2, c3, c4], cards):
        with col:
            st.markdown(
                f"""
                <div class="metric-card {card[3]}">
                <div class="metric-label">{card[0]}</div>
                <div class="metric-value">{card[1]}</div>
                <div class="metric-unit">{card[2]}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    left, right = st.columns([2.5, 1])

    with left:
        st.markdown('<div class="section-title">📊 Visualisasi Data Iklim Bulanan</div>', unsafe_allow_html=True)
        chart = monthly[["MONTH", display_col]].dropna()
        fig = px.line(
            chart,
            x="MONTH",
            y=display_col,
            title=f"{PARAMETER_INFO[display_col]} — {station}"
        )
        fig.update_layout(
            height=430,
            xaxis_title="Waktu",
            yaxis_title=display_col,
            hovermode="x unified"
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown('<div class="section-title">📈 Statistik Deskriptif</div>', unsafe_allow_html=True)
        values = monthly[display_col].dropna()
        stats = pd.DataFrame({
            "Statistik": ["Rata-rata", "Minimum", "Maksimum", "Std. Deviasi", "Jumlah Data"],
            "Nilai": [
                round(values.mean(), 2),
                round(values.min(), 2),
                round(values.max(), 2),
                round(values.std(), 2),
                len(values)
            ]
        })
        st.dataframe(stats, use_container_width=True, hide_index=True)

    saved = get_station_result_cached(station, monthly_ref=monthly_full)

    # --------------------------------------------------------
    # ANALISIS & SARAN GELOMBANG AIR LAUT BERDASARKAN TANGGAL PREDIKSI
    # --------------------------------------------------------
    st.markdown('<div class="section-title">🌊 Hasil Gelombang Air Laut & Saran Pelayaran (Berdasarkan Tanggal Prediksi)</div>', unsafe_allow_html=True)

    wave_mode = st.radio(
        "Pilih Sumber Data Gelombang:",
        [
            "🔮 Masukkan Tanggal Hasil Prediksi (2026–2055)",
            "📅 Masukkan Tanggal Data Historis (1985–2025)",
            "🎛️ Simulasi Manual Curah Hujan & Kecepatan Angin"
        ],
        horizontal=True,
        key=f"wave_mode_{station}"
    )

    wave_ready = True
    selected_date_label = ""
    rr_monthly_ref = None
    ff_gust_input = None
    active_month = 1

    if wave_mode == "🔮 Masukkan Tanggal Hasil Prediksi (2026–2055)":
        if saved is None or saved.get("forecast") is None or saved["forecast"].empty:
            wave_ready = False
            st.warning(
                f"Data hasil prediksi untuk **{station}** belum tersedia. "
                "Silakan klik tombol **▶ Jalankan / Perbarui Analisis Random Forest (RR)** di bagian bawah Dashboard terlebih dahulu."
            )
        else:
            col_date, col_info = st.columns([1.2, 2.8])
            with col_date:
                pred_date = st.date_input(
                    "Masukkan Tanggal Prediksi:",
                    value=datetime.date(2026, 1, 3),
                    min_value=datetime.date(2026, 1, 1),
                    max_value=datetime.date(2055, 12, 31),
                    key=f"pred_date_{station}"
                )

            target_month_ts = pd.Timestamp(year=pred_date.year, month=pred_date.month, day=1)
            active_month = pred_date.month
            fc_df = saved["forecast"].copy()
            fc_df["MONTH_TS"] = pd.to_datetime(fc_df["MONTH"]).dt.to_period("M").dt.to_timestamp()
            matched = fc_df[fc_df["MONTH_TS"] == target_month_ts]

            if matched.empty:
                matched = fc_df.iloc[[0]]

            row_fc = matched.iloc[0]
            rr_monthly_ref = float(row_fc[TARGET_VAR])
            ff_avg_m = float(row_fc["FF_AVG"])
            ff_x_m = float(row_fc["FF_X"])

            rr_input, ff_avg_input, ff_x_input, ff_gust_input = estimate_daily_from_monthly(
                pred_date, rr_monthly_ref, ff_avg_m, ff_x_m, doy_profiles
            )
            selected_date_label = pred_date.strftime("%d-%m-%Y")

            with col_info:
                st.info(
                    f"Menampilkan prakiraan gelombang air laut untuk **Tanggal Prediksi {selected_date_label}** "
                    f"(Periode Bulanan Model: **{target_month_ts.strftime('%Y-%m')}** | Total RR Bulanan: **{rr_monthly_ref:.1f} mm/bln**) "
                    f"di **{station}**."
                )

    elif wave_mode == "📅 Masukkan Tanggal Data Historis (1985–2025)":
        col_date, col_info = st.columns([1.2, 2.8])
        with col_date:
            hist_date = st.date_input(
                "Masukkan Tanggal Historis:",
                value=datetime.date(2025, 12, 1),
                min_value=datetime.date(1985, 1, 1),
                max_value=datetime.date(2025, 12, 31),
                key=f"hist_date_{station}"
            )

        target_ts = pd.Timestamp(hist_date)
        target_month_ts = pd.Timestamp(year=hist_date.year, month=hist_date.month, day=1)
        active_month = hist_date.month
        matched_month = monthly_full[monthly_full["MONTH"] == target_month_ts]
        rr_monthly_ref = float(matched_month.iloc[0]["RR"]) if not matched_month.empty else 0.0

        matched_day = daily_full[daily_full["DATE"] == target_ts]
        if not matched_day.empty and pd.notna(matched_day.iloc[0]["RR"]):
            row_d = matched_day.iloc[0]
            rr_input = float(row_d["RR"])
            ff_avg_input = float(row_d["FF_AVG"]) if pd.notna(row_d["FF_AVG"]) else 0.0
            ff_x_input = float(row_d["FF_X"]) if pd.notna(row_d["FF_X"]) else ff_avg_input
            ff_gust_input = ff_x_input
        else:
            row_m = matched_month.iloc[0] if not matched_month.empty else monthly_full.iloc[-1]
            rr_input, ff_avg_input, ff_x_input, ff_gust_input = estimate_daily_from_monthly(
                hist_date, float(row_m["RR"]), float(row_m["FF_AVG"]), float(row_m["FF_X"]), doy_profiles
            )

        selected_date_label = hist_date.strftime("%d-%m-%Y")
        with col_info:
            st.info(
                f"Menampilkan analisis gelombang berdasarkan observasi harian **{selected_date_label}** "
                f"(Akumulasi Bulanan: **{rr_monthly_ref:.1f} mm/bln**) di **{station}**."
            )

    else:
        sim_c1, sim_c2, sim_c3, sim_c4 = st.columns([1.2, 1.2, 1.2, 0.9])
        with sim_c1:
            rr_input = st.number_input("Curah Hujan Harian RR (mm/hari)", min_value=0.0, max_value=300.0, value=25.0, step=2.0, key=f"sim_rr_{station}")
        with sim_c2:
            ff_avg_input = st.number_input("Kecepatan Angin Rata-rata FF_AVG (m/s)", min_value=0.0, max_value=30.0, value=4.5, step=0.5, key=f"sim_ffavg_{station}")
        with sim_c3:
            ff_x_input = st.number_input("Kecepatan Angin Maksimum FF_X (m/s)", min_value=0.0, max_value=40.0, value=8.5, step=0.5, key=f"sim_ffx_{station}")
        with sim_c4:
            active_month = st.selectbox("Bulan (1–12)", list(range(1, 13)), index=11, key=f"sim_month_{station}")
        ff_gust_input = ff_x_input
        rr_monthly_ref = rr_input * 30.0
        selected_date_label = "Simulasi Manual"

    if wave_ready:
        advisory = evaluate_sea_wave_advisory(
            rr_daily=rr_input,
            ff_avg_ms=ff_avg_input,
            ff_x_ms=ff_x_input,
            ff_gust_ms=ff_gust_input,
            rr_monthly=rr_monthly_ref,
            station_name=station,
            date_label=selected_date_label,
            month_num=active_month
        )

        w1, w2, w3, w4 = st.columns(4)
        with w1:
            st.metric("Estimasi Curah Hujan (RR)", f"{rr_input:.1f} mm/hari", advisory["status_hujan"].split("(")[0].strip())
        with w2:
            st.metric("Angin Rata-rata (FF_AVG)", f"{ff_avg_input:.2f} m/s", f"{advisory['ff_avg_knot']:.1f} knot")
        with w3:
            st.metric("Angin Maksimum (FF_X)", f"{ff_x_input:.2f} m/s", f"{advisory['ff_x_knot']:.1f} knot")
        with w4:
            st.metric("Prakiraan Tinggi Gelombang", advisory["tinggi_gelombang"], advisory["kategori"].split("(")[0].strip())

        saran_items_html = "".join([f"<li>{item}</li>" for item in advisory["saran_list"]])
        st.markdown(
            f"""
            <div class="wave-card" style="background:{advisory['bg_color']}; border:1.5px solid {advisory['border_color']}; color:{advisory['text_color']};">
                <div class="wave-title">{advisory['icon']} {advisory['kategori']}</div>
                <div class="wave-subtitle">{advisory['ringkasan']}</div>
                <ul class="wave-list">
                    {saran_items_html}
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )

        if wave_mode == "🔮 Masukkan Tanggal Hasil Prediksi (2026–2055)" and saved is not None:
            fc_year = fc_df[fc_df["MONTH_TS"].dt.year == pred_date.year].copy()
            if not fc_year.empty:
                year_wave_rows = []
                for _, r_m in fc_year.iterrows():
                    m_dt = r_m["MONTH_TS"]
                    d_sample = datetime.date(m_dt.year, m_dt.month, min(pred_date.day, 28))
                    rr_d, ffa_d, ffx_d, ffg_d = estimate_daily_from_monthly(
                        d_sample, float(r_m[TARGET_VAR]), float(r_m["FF_AVG"]), float(r_m["FF_X"]), doy_profiles
                    )
                    adv_m = evaluate_sea_wave_advisory(
                        rr_daily=rr_d,
                        ff_avg_ms=ffa_d,
                        ff_x_ms=ffx_d,
                        ff_gust_ms=ffg_d,
                        rr_monthly=float(r_m[TARGET_VAR]),
                        station_name=station,
                        month_num=m_dt.month
                    )
                    year_wave_rows.append({
                        "Bulan Prediksi": m_dt.strftime("%Y-%m"),
                        "RR Bulanan (mm/bln)": round(float(r_m[TARGET_VAR]), 2),
                        "Est. RR Harian (mm/hr)": round(rr_d, 2),
                        "Angin Maks (knot)": round(adv_m["ff_x_knot"], 1),
                        "Prakiraan Tinggi Gelombang": adv_m["tinggi_gelombang"],
                        "Potensi Puncak P90": adv_m["hs_p90_text"],
                        "Status Gelombang": adv_m["kategori"].split("(")[0].strip()
                    })
                with st.expander(f"📋 Lihat Prakiraan Gelombang 12 Bulan pada Tahun Prediksi {pred_date.year}", expanded=False):
                    st.dataframe(pd.DataFrame(year_wave_rows), use_container_width=True, hide_index=True)

    # --------------------------------------------------------
    # AUDIT DATA & HASIL EVALUASI MODEL (TERMASUK MBE) DI DASHBOARD
    # --------------------------------------------------------
    st.markdown('<div class="section-title">🧾 Audit Data Tiga Stasiun (1985–2025)</div>', unsafe_allow_html=True)
    audit_df = audit_all_stations()
    st.dataframe(audit_df, use_container_width=True, hide_index=True)

    st.markdown('<div class="section-title">🤖 Model Random Forest Dua Tahap & Hasil MBE (Target: RR)</div>', unsafe_allow_html=True)
    st.info(
        """
        **Target Prediksi (Y):** Curah Hujan Bulanan (`RR`) menggunakan data historis **1985–2025** (492 bulan; 489 observasi setelah lag 1–3).
- **Tahap 1 — Model Bantu (23 fitur):** Memprediksi 6 parameter iklim (`TN`, `TX`, `TAVG`, `RH_AVG`, `FF_X`, `FF_AVG`).
- **Tahap 2 — Model Utama (17 fitur):** Memprediksi `RR` dari prediksi 6 parameter iklim + lag 1 iklim + lag 1–3 `RR` + `month_sin`/`month_cos`.
- **Konfigurasi:** `MinMaxScaler` + `RandomForestRegressor` (`n_estimators=200`, `min_samples_leaf=2`, `max_features=1.0`, `random_state=42`).
- **Validasi & Pengujian:** `TimeSeriesSplit` 5-fold (57 bulan/fold) pada 70% training (342 observasi) dan prediksi rekursif pada 30% testing (147 observasi).
        """
    )

    all_station_metrics_rows = []
    for st_name in DATASETS.keys():
        res_st = get_station_result_cached(st_name, monthly_ref=monthly_full)
        if res_st is not None:
            tm = res_st.get("test_metrics", {})
            mbe_val = float(tm.get("MBE", 0.0))
            if mbe_val < -0.01:
                bias_label = "Underestimation (Prediksi < Aktual)"
            elif mbe_val > 0.01:
                bias_label = "Overestimation (Prediksi > Aktual)"
            else:
                bias_label = "Tidak Bias"

            all_station_metrics_rows.append({
                "Stasiun": st_name,
                "RMSE (mm/bln)": round(float(tm.get("RMSE", 0.0)), 4),
                "MAE (mm/bln)": round(float(tm.get("MAE", 0.0)), 4),
                "MBE (mm/bln)": round(mbe_val, 4),
                "R²": round(float(tm.get("R2", 0.0)), 4),
                "Interpretasi Arah Bias (MBE)": bias_label
            })
        else:
            all_station_metrics_rows.append({
                "Stasiun": st_name,
                "RMSE (mm/bln)": None,
                "MAE (mm/bln)": None,
                "MBE (mm/bln)": None,
                "R²": None,
                "Interpretasi Arah Bias (MBE)": "Belum dijalankan"
            })

    if saved is not None:
        tm_curr = saved.get("test_metrics", {})
        mbe_curr = float(tm_curr.get("MBE", 0.0))
        st.success(f"Hasil evaluasi **{station} (Target: RR)** pada fase Testing 30% (147 bulan):")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("RMSE (Testing 30%)", f"{float(tm_curr.get('RMSE', 0.0)):.4f} mm/bln")
        with m2:
            st.metric("MAE (Testing 30%)", f"{float(tm_curr.get('MAE', 0.0)):.4f} mm/bln")
        with m3:
            mbe_dir = "Underestimation" if mbe_curr < 0 else "Overestimation"
            st.metric("MBE (Mean Bias Error)", f"{mbe_curr:.4f} mm/bln", mbe_dir)
        with m4:
            st.metric("R² (Testing 30%)", f"{float(tm_curr.get('R2', 0.0)):.4f}")

    st.markdown("**📊 Tabel Ringkasan Metrik Evaluasi & Mean Bias Error (MBE) Tiga Stasiun (Testing 30%):**")
    st.dataframe(
        pd.DataFrame(all_station_metrics_rows),
        use_container_width=True,
        hide_index=True
    )

    if st.button("▶ Jalankan / Perbarui Analisis Random Forest (RR)", type="primary"):
        with st.spinner("Menjalankan validasi TimeSeriesSplit 5-fold, testing 70:30, dan forecast 2026–2055..."):
            result_data = run_full_research_pipeline(station, raw, daily_full, monthly_full)

        st.session_state.setdefault("results", {})[result_key(station)] = result_data

        with st.spinner("Menyimpan hasil ke GitHub..."):
            saved_ok, save_error = github_save_result(result_data)

        if saved_ok:
            st.success(f"Hasil {station} (RR) berhasil disimpan ke GitHub secara permanen.")
        else:
            st.error(f"Model berhasil dihitung, tetapi hasil belum tersimpan ke GitHub. Detail: {save_error}")

        st.rerun()


# ============================================================
# HALAMAN 2: VALIDASI & EVALUASI
# ============================================================

elif page == "📊 Validasi & Evaluasi":

    st.markdown('<div class="section-title">📊 Validasi & Evaluasi Model (Target: RR)</div>', unsafe_allow_html=True)

    key = result_key(station)
    result = get_station_result_cached(station, monthly_ref=monthly_full)
    load_error = None

    if result is None:
        result, load_error = github_get_result(station)
        if result is not None:
            result = normalize_result_dict(result, monthly_ref=monthly_full)
            st.session_state.setdefault("results", {})[key] = result

    if result is None:
        st.info(
            f"Hasil untuk **{station} — RR (Curah Hujan)** belum tersedia.\n\n"
            "Silakan buka halaman **Dashboard**, kemudian klik **Jalankan / Perbarui Analisis Random Forest (RR)**."
        )
        if load_error:
            st.caption(load_error)

    else:
        st.success(f"Hasil tersimpan dimuat: **{station} — RR (Curah Hujan Bulanan)**")

        st.markdown('<div class="section-title">🔁 Hasil Validasi TimeSeriesSplit (5-Fold)</div>', unsafe_allow_html=True)
        fold_formats = {
            col: "{:.4f}"
            for col in ["RMSE", "MAE", "MBE", "R2"]
            if col in result["tss_folds"].columns
        }
        st.dataframe(
            result["tss_folds"].style.format(fold_formats),
            use_container_width=True,
            hide_index=True
        )

        st.markdown("**Ringkasan Rata-rata dan Simpangan Baku TimeSeriesSplit:**")
        st.dataframe(
            result["tss_summary"].style.format({
                "Rata-rata (Mean)": "{:.4f}",
                "Simpangan Baku (Std)": "{:.4f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.markdown('<div class="section-title">🧪 Metrik Data Testing (30% Terakhir — 147 Bulan)</div>', unsafe_allow_html=True)
        tm_eval = result.get("test_metrics", {})
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("RMSE Testing", f"{float(tm_eval.get('RMSE', 0.0)):.4f}")
        with m2:
            st.metric("MAE Testing", f"{float(tm_eval.get('MAE', 0.0)):.4f}")
        with m3:
            st.metric("MBE Testing", f"{float(tm_eval.get('MBE', 0.0)):.4f}")
        with m4:
            st.metric("R² Testing", f"{float(tm_eval.get('R2', 0.0)):.4f}")
        st.caption("Keterangan MBE: nilai negatif menunjukkan kecenderungan underestimation (prediksi lebih rendah dari aktual), sedangkan nilai positif menunjukkan overestimation.")

        st.markdown('<div class="section-title">📈 Perbandingan Nilai Aktual dan Prediksi (Testing)</div>', unsafe_allow_html=True)
        evaluation = result["evaluation"]
        fig_eval = go.Figure()
        fig_eval.add_trace(go.Scatter(x=evaluation["MONTH"], y=evaluation["Aktual"], mode="lines", name="Aktual"))
        fig_eval.add_trace(go.Scatter(x=evaluation["MONTH"], y=evaluation["Prediksi"], mode="lines", name="Prediksi (Rekursif)"))
        fig_eval.update_layout(
            height=430,
            xaxis_title="Waktu",
            yaxis_title="RR (mm)",
            hovermode="x unified"
        )
        st.plotly_chart(fig_eval, use_container_width=True)

        st.markdown('<div class="section-title">🔍 Feature Importance Model Utama (17 Fitur)</div>', unsafe_allow_html=True)
        fi_df = result["feature_importance"]
        fig_fi = px.bar(
            fi_df.sort_values("Importance", ascending=True),
            x="Importance",
            y="Fitur",
            orientation="h",
            title=f"Tingkat Kepentingan Fitur Model Utama — {station}"
        )
        fig_fi.update_layout(height=480, xaxis_title="Importance", yaxis_title="Fitur")
        st.plotly_chart(fig_fi, use_container_width=True)

        st.markdown('<div class="section-title">🔮 Prediksi Curah Hujan Bulanan 2026–2055 (360 Bulan)</div>', unsafe_allow_html=True)
        historical = monthly_full[["MONTH", TARGET_VAR]].dropna()
        forecast = result["forecast"]

        fig_forecast = go.Figure()
        fig_forecast.add_trace(go.Scatter(x=historical["MONTH"], y=historical[TARGET_VAR], mode="lines", name="Data Historis 1985–2025"))
        fig_forecast.add_trace(go.Scatter(x=forecast["MONTH"], y=forecast[TARGET_VAR], mode="lines", name="Forecast 2026–2055"))
        fig_forecast.add_vline(
            x=pd.Timestamp("2026-01-01"),
            line_dash="dash",
            annotation_text="Mulai Forecast 2026",
            annotation_position="top"
        )
        fig_forecast.update_layout(
            height=480,
            xaxis_title="Waktu",
            yaxis_title="RR (mm)",
            hovermode="x unified"
        )
        st.plotly_chart(fig_forecast, use_container_width=True)

        monthly_forecast_display = forecast.copy()
        monthly_forecast_display["MONTH"] = monthly_forecast_display["MONTH"].dt.strftime("%Y-%m")
        st.dataframe(monthly_forecast_display, use_container_width=True, hide_index=True, height=320)

        csv_monthly = monthly_forecast_display.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Download Forecast Bulanan CSV",
            data=csv_monthly,
            file_name=f"forecast_bulanan_{station.replace(' ', '_')}_RR_2026_2055.csv",
            mime="text/csv"
        )

        st.markdown('<div class="section-title">📅 Rekap Prediksi Tahunan 2026–2055</div>', unsafe_allow_html=True)
        annual = result["annual"]
        st.dataframe(
            annual.style.format({
                "Total_Tahunan_mm": "{:.2f}",
                "Rata_Rata_Bulanan_mm": "{:.2f}",
                "Minimum_Bulanan_mm": "{:.2f}",
                "Maksimum_Bulanan_mm": "{:.2f}"
            }),
            use_container_width=True,
            hide_index=True,
            height=380
        )

        csv_annual = annual.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Download Rekap Tahunan CSV",
            data=csv_annual,
            file_name=f"forecast_tahunan_{station.replace(' ', '_')}_RR_2026_2055.csv",
            mime="text/csv"
        )

        st.markdown('<div class="section-title">📊 Ringkasan Prediksi 5 Tahunan & 10 Tahunan</div>', unsafe_allow_html=True)
        col_5y, col_10y = st.columns(2)

        with col_5y:
            st.markdown("**Ringkasan Per 5 Tahun:**")
            st.dataframe(
                result["five_year"].style.format({
                    "Total_Curah_Hujan_mm": "{:.2f}",
                    "Rata_Rata_Tahunan_mm": "{:.2f}",
                    "Rata_Rata_Bulanan_mm": "{:.2f}",
                    "Minimum_Bulanan_mm": "{:.2f}",
                    "Maksimum_Bulanan_mm": "{:.2f}"
                }),
                use_container_width=True,
                hide_index=True
            )

        with col_10y:
            st.markdown("**Ringkasan Per 10 Tahun:**")
            st.dataframe(
                result["ten_year"].style.format({
                    "Total_Curah_Hujan_mm": "{:.2f}",
                    "Rata_Rata_Tahunan_mm": "{:.2f}",
                    "Rata_Rata_Bulanan_mm": "{:.2f}",
                    "Minimum_Bulanan_mm": "{:.2f}",
                    "Maksimum_Bulanan_mm": "{:.2f}"
                }),
                use_container_width=True,
                hide_index=True
            )

        st.markdown('<div class="section-title">🎯 Ringkasan Horizon Prediksi (1, 5, 10, dan 30 Tahun)</div>', unsafe_allow_html=True)
        st.dataframe(
            result["horizon_summary"].style.format({
                "Total_Curah_Hujan_mm": "{:.2f}",
                "Rata_Rata_Tahunan_mm": "{:.2f}",
                "Rata_Rata_Bulanan_mm": "{:.2f}",
                "Minimum_Bulanan_mm": "{:.2f}",
                "Maksimum_Bulanan_mm": "{:.2f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "**1985–2025** merupakan periode data historis untuk pelatihan dan pengujian model. "
            "**2026–2055** merupakan hasil *recursive forecasting* menggunakan model final dua tahap yang dilatih ulang pada seluruh data historis."
        )


# ============================================================
# HALAMAN 3: PROFIL PENELITI
# ============================================================

else:

    st.markdown('<div class="section-title">👤 Profil Peneliti & Akademik</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="profile-box">
        <div class="profile-item"><b>Nama Peneliti:</b> Huriyatul Firdausi</div>
        <div class="profile-item"><b>NIM:</b> 06111382328074</div>
        <div class="profile-item"><b>Dosen Pembimbing:</b> Dr. Melly Ariska, S.Pd., M.Sc.</div>
        <div class="profile-item"><b>Program Studi:</b> Pendidikan Fisika</div>
        <div class="profile-item"><b>Fakultas:</b> Keguruan dan Ilmu Pendidikan</div>
        <div class="profile-item"><b>Universitas:</b> Universitas Sriwijaya</div>
        <div class="profile-item"><b>Tahun:</b> 2026</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown('<div class="section-title">📚 Judul Penelitian</div>', unsafe_allow_html=True)
    st.info("MACHINE LEARNING UNTUK MEMPREDIKSI PERUBAHAN IKLIM WILAYAH PESISIR PANTAI PULAU SUMATERA")

    st.markdown('<div class="section-title">🧪 Metodologi Penelitian</div>', unsafe_allow_html=True)
    methodology = pd.DataFrame({
        "Komponen": [
            "Stasiun Pengamatan",
            "Periode Historis",
            "Variabel Target (Y)",
            "Prediktor Iklim",
            "Parameter SS",
            "Feature Engineering",
            "Arsitektur Model",
            "Konfigurasi Random Forest",
            "Scaling & Pipeline",
            "Pembagian Data",
            "Validasi Silang",
            "Evaluasi",
            "Forecast Masa Depan"
        ],
        "Keterangan": [
            "Minangkabau, Pesawaran, Maritim Panjang",
            "1985–2025 (14.975 harian -> 492 bulanan -> 489 observasi lag)",
            "RR (Curah Hujan Bulanan)",
            "TN, TX, TAVG, RH_AVG, FF_X, FF_AVG",
            "Audit data saja (USE_SS = False)",
            "Lag (1, 2, 3) & month_sin, month_cos",
            "Dua tahap: Model Bantu (23 fitur -> 6 iklim) & Model Utama (17 fitur -> RR)",
            "n_estimators=200, min_samples_leaf=2, max_features=1.0, random_state=42",
            "Pipeline(MinMaxScaler + RandomForestRegressor)",
            "70% Training (342) : 30% Testing (147) secara kronologis",
            "TimeSeriesSplit (5 fold, 57 bulan/fold) dengan prediksi rekursif",
            "RMSE, MAE, MBE, R² & Feature Importance",
            "Recursive forecasting Januari 2026–Desember 2055 (360 bulan)"
        ]
    })
    st.dataframe(methodology, use_container_width=True, hide_index=True)


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer-box">
    🌍 Wilayah Pesisir Pulau Sumatera
    &nbsp; | &nbsp;
    📅 Data Historis 1985–2025
    &nbsp; | &nbsp;
    🤖 Random Forest Dua Tahap (RR)
    &nbsp; | &nbsp;
    🌊 Analisis Gelombang Pesisir BMKG
    &nbsp; | &nbsp;
    🔮 Forecast 2026–2055
    </div>
    """,
    unsafe_allow_html=True
)
