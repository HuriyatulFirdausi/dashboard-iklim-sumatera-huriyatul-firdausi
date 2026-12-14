import datetime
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

TARGET_VAR = "RR"
CLIMATE_PREDICTORS = ["TN", "TX", "TAVG", "RH_AVG", "FF_X", "FF_AVG"]
REQUIRED_COLUMNS = ["YEAR", "DOY", "TN", "TX", "TAVG", "RH_AVG", "RR", "SS", "FF_X", "FF_AVG"]
USE_SS = False  # SS hanya untuk pembacaan & audit data, tidak dipakai sebagai prediktor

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
FORECAST_MONTHS = 360  # Januari 2026 - Desember 2055
MS_TO_KNOT = 1.94384   # Konversi satuan kecepatan angin m/s ke knot

# Parameter Random Forest (sama persis dengan Colab)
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
    """
    Menghitung rasio distribusi harian berdasarkan Day-of-Year (DOY 1..366)
    dari data historis agar setiap tanggal spesifik memiliki estimasi harian
    yang konsisten dengan total/rata-rata prediksi bulanan model.
    """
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
    prof = doy_profiles.get(doy_i) or doy_profiles.get(min(doy_i, 365), {
        "rr_ratio": 1.0 / 30.0,
        "ff_avg_ratio": 1.0,
        "ff_x_ratio": 1.0,
        "gust_ratio": 1.15
    })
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


def evaluate_sea_wave_advisory(rr_daily, ff_avg_ms, ff_x_ms, rr_monthly=None, station_name="", date_label=""):
    """
    Menentukan kategori tinggi gelombang laut pesisir dan saran keselamatan pelayaran
    berdasarkan kecepatan angin (m/s -> knot) dan intensitas curah hujan (harian & bulanan).
    """
    ff_avg_knot = float(ff_avg_ms) * MS_TO_KNOT
    ff_x_knot = float(ff_x_ms) * MS_TO_KNOT
    effective_wind_knot = max(ff_x_knot, ff_avg_knot)
    rain_status = classify_daily_rainfall(rr_daily)
    rr_m_val = float(rr_monthly) if rr_monthly is not None else float(rr_daily) * 30.0

    # Klasifikasi kombinasi angin pesisir & curah hujan
    if effective_wind_knot >= 24.0 or (effective_wind_knot >= 20.0 and rr_daily > 50.0):
        level = 4
    elif effective_wind_knot >= 16.0 or (effective_wind_knot >= 13.0 and (rr_daily > 20.0 or rr_m_val > 350.0)):
        level = 3
    elif effective_wind_knot >= 10.5 or (effective_wind_knot >= 8.0 and (rr_daily > 12.0 or rr_m_val > 280.0)) or rr_daily > 35.0:
        level = 2
    else:
        level = 1

    header_ctx = f"pada **{date_label}** " if date_label else ""

    if level == 4:
        return {
            "level": 4,
            "kategori": "GELOMBANG SANGAT TINGGI – EKSTREM (> 4,00 m)",
            "tinggi_gelombang": "> 4,00 meter",
            "status_hujan": rain_status,
            "ff_avg_knot": ff_avg_knot,
            "ff_x_knot": ff_x_knot,
            "bg_color": "#fff0f1",
            "border_color": "#e53935",
            "text_color": "#8e1919",
            "icon": "🚨",
            "ringkasan": (
                f"Berbahaya bagi seluruh aktivitas pelayaran {header_ctx}di perairan pesisir {station_name}. "
                f"Angin kencang mencapai {ff_x_knot:.1f} knot ({ff_x_ms:.2f} m/s) dengan curah hujan {rr_daily:.1f} mm/hari memicu gelombang sangat tinggi."
            ),
            "saran_list": [
                "<b>Seluruh Armada Kapal (Nelayan, Tongkang, Ferry, Kargo):</b> Tunda keberangkatan dan berlindung di pelabuhan terdekat hingga cuaca mereda.",
                "<b>Aktivitas Pesisir & Wisata Bahari:</b> Dilarang beraktivitas di bibir pantai karena risiko gelombang pasang tinggi dan arus balik (rip current) kuat.",
                f"<b>Pengaruh Curah Hujan ({rr_daily:.1f} mm/hari | {rr_m_val:.1f} mm/bln):</b> {rain_status} memperburuk jarak pandang di laut dan memicu badai lokal (squall)."
            ]
        }

    elif level == 3:
        return {
            "level": 3,
            "kategori": "GELOMBANG TINGGI (2,50 – 4,00 m)",
            "tinggi_gelombang": "2,50 – 4,00 meter",
            "status_hujan": rain_status,
            "ff_avg_knot": ff_avg_knot,
            "ff_x_knot": ff_x_knot,
            "bg_color": "#fff5eb",
            "border_color": "#fb8c00",
            "text_color": "#8a4200",
            "icon": "⚠️",
            "ringkasan": (
                f"Siaga gelombang tinggi {header_ctx}di perairan pesisir {station_name}. "
                f"Kombinasi angin maksimum {ff_x_knot:.1f} knot ({ff_x_ms:.2f} m/s) dan curah hujan {rr_daily:.1f} mm/hari berisiko tinggi bagi transportasi laut."
            ),
            "saran_list": [
                "<b>Perahu Nelayan & Kapal Tongkang:</b> Sangat tidak disarankan melaut karena kecepatan angin dan alun gelombang melampaui batas aman kapal kecil.",
                "<b>Kapal Ferry / Penyeberangan:</b> Harap waspada tinggi terhadap gelombang di atas 2,5 m saat melintasi perairan terbuka.",
                "<b>Kapal Kargo / Ukuran Besar:</b> Pantau pembaruan cuaca maritim secara berkala dan sesuaikan kecepatan olah gerak kapal.",
                f"<b>Pengaruh Curah Hujan ({rr_daily:.1f} mm/hari | {rr_m_val:.1f} mm/bln):</b> {rain_status} berpotensi memicu hembusan angin kencang sesaat (squall) dan gelombang pecah di muara pesisir."
            ]
        }

    elif level == 2:
        return {
            "level": 2,
            "kategori": "GELOMBANG SEDANG – WASPADA (1,25 – 2,50 m)",
            "tinggi_gelombang": "1,25 – 2,50 meter",
            "status_hujan": rain_status,
            "ff_avg_knot": ff_avg_knot,
            "ff_x_knot": ff_x_knot,
            "bg_color": "#fff9e6",
            "border_color": "#fbc02d",
            "text_color": "#735600",
            "icon": "🌊",
            "ringkasan": (
                f"Waspada gelombang kategori sedang {header_ctx}di perairan pesisir {station_name}. "
                f"Angin maksimum {ff_x_knot:.1f} knot ({ff_x_ms:.2f} m/s) disertai curah hujan {rr_daily:.1f} mm/hari ({rr_m_val:.1f} mm/bln) memicu alun (swell) yang cukup terasa."
            ),
            "saran_list": [
                "<b>Perahu Nelayan Tradisional:</b> Harap berhati-hati, batasi jarak melaut di sekitar perairan dangkal/teluk, dan waspadai perubahan arah angin mendadak.",
                "<b>Kapal Tongkang:</b> Perhatikan keseimbangan dan pengikatan muatan karena gelombang 1,25 – 2,50 m mulai memengaruhi oleng kapal.",
                "<b>Kapal Ferry & Kapal Besar:</b> Relatif aman beroperasi dengan tetap memperhatikan jarak pandang saat turun hujan.",
                f"<b>Pengaruh Curah Hujan ({rr_daily:.1f} mm/hari | {rr_m_val:.1f} mm/bln):</b> {rain_status} dapat menurunkan jarak pandang perairan serta memicu peningkatan tinggi gelombang lokal saat awan hujan melintas."
            ]
        }

    else:
        rain_note = (
            f"{rain_status} dengan akumulasi bulanan tinggi ({rr_m_val:.1f} mm/bln), sehingga nelayan tetap perlu mewaspadai hujan lokal pada sore/malam hari."
            if rr_m_val > 280.0
            else f"{rain_status} tergolong kondusif dengan jarak pandang perairan yang cerah."
        )
        return {
            "level": 1,
            "kategori": "GELOMBANG TENANG – RENDAH (0,15 – 1,25 m)",
            "tinggi_gelombang": "0,15 – 1,25 meter",
            "status_hujan": rain_status,
            "ff_avg_knot": ff_avg_knot,
            "ff_x_knot": ff_x_knot,
            "bg_color": "#eefaf3",
            "border_color": "#2e7d32",
            "text_color": "#1b5e20",
            "icon": "✅",
            "ringkasan": (
                f"Kondisi perairan pesisir {station_name} {header_ctx}relatif tenang hingga rendah. "
                f"Kecepatan angin rata-rata {ff_avg_knot:.1f} knot ({ff_avg_ms:.2f} m/s) dan maksimum {ff_x_knot:.1f} knot ({ff_x_ms:.2f} m/s) aman untuk aktivitas laut."
            ),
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
    station_slug = (
        station.strip()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
    )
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
    """
    Memastikan hasil evaluasi dari session_state atau GitHub lama selalu memiliki
    kunci 'MBE' dan kolom angin pada dataframe forecast agar tidak terjadi KeyError.
    """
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
            clim_month = (
                monthly_ref.assign(_m=monthly_ref["MONTH"].dt.month)
                .groupby("_m")[["FF_AVG", "FF_X"]]
                .mean()
            )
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
        return False, (
            "Secrets GitHub belum tersedia. "
            "Pastikan GITHUB_TOKEN, GITHUB_OWNER, GITHUB_REPO, dan GITHUB_BRANCH sudah diisi."
        )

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
        df.loc[valid, "DATE"] = (
            pd.to_datetime(year.loc[valid].astype(int).astype(str), format="%Y", errors="coerce")
            + pd.to_timedelta(doy.loc[valid] - 1, unit="D")
        )
    else:
        df["DATE"] = pd.NaT

    return df


def clean_data(df):
    df = create_date(df)
    numeric_cols = [TARGET_VAR] + CLIMATE_PREDICTORS + ["SS"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return (
        df.dropna(subset=["DATE"])
        .sort_values("DATE")
        .reset_index(drop=True)
    )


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

    return (
        df.groupby
