# ============================================================
# DASHBOARD PREDIKSI CURAH HUJAN SUMATERA
# Diselaraskan dengan Notebook Colab:
# - Random Forest dua tahap
# - 6 prediktor iklim (tanpa SS sebagai prediktor)
# - 70:30 chronological split
# - TimeSeriesSplit 5 fold
# - Evaluasi rekursif dan forecast rekursif 2026-2055
# ============================================================

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler


# ============================================================
# KONFIGURASI HALAMAN DAN MODEL (SAMA DENGAN COLAB)
# ============================================================

st.set_page_config(
    page_title="Dashboard Prediksi Curah Hujan Sumatera",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "results" not in st.session_state:
    st.session_state["results"] = {}

DATASETS = {
    "Stasiun Minangkabau": "minang kabau data FIX.xlsx",
    "Stasiun Pesawaran": "pesawaran data FIX.xlsx",
    "Stasiun Maritim Panjang": "Maritim panjang data FIX.xlsx",
}

PREDICTORS = ["TN", "TX", "TAVG", "RH_AVG", "FF_X", "FF_AVG"]
STATE_COLS = ["RR"] + PREDICTORS
LAGS = (1, 2, 3)

N_SPLITS = 5
TRAIN_RATIO = 0.70
FORECAST_START = "2026-01-01"
FORECAST_END = "2055-12-01"
FORECAST_MONTHS = 360
N_ESTIMATORS = 200
RANDOM_STATE = 42
MIN_SAMPLES_LEAF = 2
MAX_FEATURES = 1.0
MODEL_VERSION = "COLAB_RF_2TAHAP_70_30_TSS5_200TREES_V1"

PARAMETER_INFO = {
    "TN": "Temperatur Minimum",
    "TX": "Temperatur Maksimum",
    "TAVG": "Temperatur Rata-rata",
    "RH_AVG": "Kelembapan Relatif Rata-rata",
    "FF_X": "Kecepatan Angin Maksimum Harian",
    "FF_AVG": "Kecepatan Angin Rata-rata",
}


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
<style>
.stApp { background:#ffffff; }
section[data-testid="stSidebar"] {
    background:linear-gradient(180deg,#f4f8fc 0%,#edf4fa 100%);
    border-right:1px solid #dce7f2;
}
.main-title {
    text-align:center; color:#12467a; font-size:30px; font-weight:800;
    line-height:1.25; margin-bottom:4px;
}
.subtitle {
    text-align:center; color:#58718b; font-size:15px; margin-bottom:18px;
}
.blue-line { height:2px; background:#d5e7f8; margin:14px 0 22px; }
