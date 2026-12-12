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

st.set_page_config(
    page_title="Dashboard Iklim Sumatera",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CSS
# ============================================================

st.markdown("""
<style>
.stApp { background:#ffffff; }

section[data-testid="stSidebar"] {
    background:linear-gradient(180deg,#f4f8fc 0%,#edf4fa 100%);
    border-right:1px solid #dce7f2;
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
    margin:15px 0 10px;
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
    color:white;
    font-weight:700;
}

.stButton > button:hover {
    background:#0d69c7;
    color:white;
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

# Parameter Random Forest (sama persis dengan Colab)
RF_PARAMS = {
    "n_estimators": 200,
    "random_state": 42,
    "min_samples_leaf": 2,
    "max_features": 1.0,
    "n_jobs": -1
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

        result = {
            "station": saved["station"],
            "target": saved.get("target", TARGET_VAR),
            "audit": saved["audit"],
            "tss_folds": _records_to_df(saved["tss_folds"], date_cols=()),
            "tss_summary": _records_to_df(saved["tss_summary"], date_cols=()),
            "test_metrics": {
                "RMSE": float(saved["test_metrics"]["RMSE"]),
                "MAE": float(saved["test_metrics"]["MAE"]),
                "R2": float(saved["test_metrics"]["R2"])
            },
            "evaluation": _records_to_df(saved["evaluation"], date_cols=("MONTH",)),
            "feature_importance": _records_to_df(saved["feature_importance"], date_cols=()),
            "forecast": _records_to_df(saved["forecast"], date_cols=("MONTH",)),
            "annual": _records_to_df(saved["annual"], date_cols=()),
            "five_year": _records_to_df(saved["five_year"], date_cols=()),
            "ten_year": _records_to_df(saved["ten_year"], date_cols=()),
            "horizon_summary": _records_to_df(saved["horizon_summary"], date_cols=()),
            "features_aux": saved.get("features_aux", []),
            "features_main": saved.get("features_main", [])
        }
        return result, None
    except Exception as e:
        return None, f"Gagal membaca hasil dari GitHub: {e}"


def github_save_result(result):
    cfg = github_config()
    if cfg is None:
        return False, (
            "Secrets GitHub belum tersedia. "
            "Pastikan GITHUB_TOKEN, GITHUB_OWNER, GITHUB_REPO, dan GITHUB_BRANCH sudah diisi."
        )

    saved = {
        "station": result["station"],
        "target": result["target"],
        "audit": result["audit"],
        "tss_folds": _df_to_records(result["tss_folds"]),
        "tss_summary": _df_to_records(result["tss_summary"]),
        "test_metrics": {
            "RMSE": float(result["test_metrics"]["RMSE"]),
            "MAE": float(result["test_metrics"]["MAE"]),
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
        aggregation["SS"] = "sum"  # Disimpan hanya untuk audit

    return (
        df.groupby("MONTH")
        .agg(aggregation)
        .reset_index()
        .sort_values("MONTH")
        .reset_index(drop=True)
    )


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
                "USE_SS": "False (
