# -*- coding: utf-8 -*-
""" 
DASHBOARD PREDIKSI CURAH HUJAN SUMATERA — SINKRON DENGAN NOTEBOOK COLAB

Metode dibuat mengikuti notebook:
- Data harian YEAR + DOY -> tanggal, lalu agregasi bulanan.
- RR dijumlahkan per bulan; variabel lain dirata-ratakan.
- USE_SS = False (SS diaudit, tidak masuk ke model secara default).
- Model bantu Random Forest memprediksi prediktor iklim masa depan.
- Model utama Random Forest memprediksi RR dengan proses rekursif.
- Fitur lag 1, 2, 3 dan month_sin/month_cos.
- MinMaxScaler di dalam Pipeline.
- Holdout kronologis 70:30.
- TimeSeriesSplit 5 fold pada bagian training 70%.
- Forecast bulanan Januari 2026–Desember 2055 dan ringkasan 1/5/10/30 tahun.
- Penyimpanan hasil per stasiun ke GitHub (opsional, menggunakan st.secrets).
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
import warnings
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests
import streamlit as st

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler


# =============================================================================
# KONFIGURASI UTAMA — SAMA DENGAN NOTEBOOK COLAB
# =============================================================================

APP_TITLE = (
    "DASHBOARD Prediksi dan Visualisasi Parameter Iklim Menggunakan "
    "Algoritma Random Forest pada Tiga Wilayah di Sumatera"
)
STATIONS = ["Minangkabau", "Pesawaran", "Maritim Panjang"]
STATION_LABELS = {
    "Minangkabau": "Stasiun Minangkabau",
    "Pesawaran": "Stasiun Pesawaran",
    "Maritim Panjang": "Stasiun Maritim Panjang",
}

N_SPLITS = 5
TRAIN_RATIO = 0.70
FORECAST_START = "2026-01-01"
FORECAST_END = "2055-12-01"
N_ESTIMATORS = 200
RANDOM_STATE = 42
MIN_SAMPLES_LEAF = 2
USE_SS = False  # Persis seperti default notebook; SS hanya diaudit.

BASE_PREDICTORS = ["TN", "TX", "TAVG", "RH_AVG", "FF_X", "FF_AVG"]
PREDICTORS = BASE_PREDICTORS + (["SS"] if USE_SS else [])
STATE_COLS = ["RR"] + PREDICTORS
LAGS = (1, 2, 3)
REQUIRED_COLUMNS = ["YEAR", "DOY", "TN", "TX", "TAVG", "RH_AVG", "RR", "FF_X", "FF_AVG", "SS"]

st.set_page_config(
    page_title="Dashboard Prediksi Iklim Sumatera",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# TAMPILAN
# =============================================================================

CSS_STYLE = "<style>.stApp{background:linear-gradient(180deg,#f7fbff 0%,#ffffff 52%,#f4f9ff 100%);}h1,h2,h3{color:#123b78;}[data-testid='stSidebar']{background:#eef5ff;}[data-testid='stMetric']{background:#f3f8ff;border:1px solid #d7e7fb;padding:14px 16px;border-radius:13px;}div.stButton>button[kind='primary']{background:linear-gradient(90deg,#1769d2,#2588ee);border:0;border-radius:10px;font-weight:700;}.hero{background:linear-gradient(110deg,#eaf4ff,#ffffff);border:1px solid #d8e8fa;border-radius:16px;padding:20px 24px;margin-bottom:16px;}.small-note{color:#53657d;font-size:.92rem;}.warning-note{background:#fff8e7;border-left:5px solid #edae2f;padding:12px 16px;border-radius:8px;color:#664b10;}</style>"
st.markdown(CSS_STYLE, unsafe_allow_html=True)


# =============================================================================
# UTILITAS DATA DAN PEMODELAN — PORT DARI NOTEBOOK COLAB
# =============================================================================

def read_daily_excel(file_bytes: bytes, station_name: str) -> pd.DataFrame:
    """Membaca Excel dengan mendeteksi baris header YEAR dan DOY secara otomatis."""
    raw = pd.read_excel(io.BytesIO(file_bytes), header=None)
    header_row = None
