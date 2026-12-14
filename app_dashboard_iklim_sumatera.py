import calendar
import datetime
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# 1. KONFIGURASI HALAMAN & GAYA TAMPILAN
# ==============================================================================
st.set_page_config(
    page_title="Dashboard Iklim Sumatera",
    page_icon="🌊",
    layout="wide",
)

st.markdown(
    """
    <style>
    .info-banner-navy {
        background-color: #16243d;
        border: 1px solid #263b61;
        border-radius: 10px;
        padding: 18px 22px;
        color: #7cc4fa;
        font-size: 0.96rem;
        line-height: 1.55;
        margin-top: 6px;
    }
    .info-banner-navy strong {
        color: #a9daff;
    }
    .saran-card {
        background-color: #111927;
        border-left: 4px solid #38bdf8;
        border-radius: 8px;
        padding: 16px 20px;
        margin-top: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# 2. METADATA STASIUN BMKG SUMATERA & ZONASI PERAIRAN
# ==============================================================================
STASIUN_SAMUDRA_HINDIA = {
    "Stasiun Minangkabau": "Sumatera Barat",
    "Stasiun Teluk Bayur": "Sumatera Barat",
    "Stasiun Sultan Iskandar Muda": "Aceh",
    "Stasiun Cut Nyak Dhien": "Aceh",
    "Stasiun Dr. Ferdinand Lumban Tobing": "Sumatera Utara",
    "Stasiun Fatmawati Soekarno": "Bengkulu",
    "Stasiun Radin Inten II": "Lampung",
}

STASIUN_PESISIR_TIMUR = {
    "Stasiun Kualanamu": "Sumatera Utara",
    "Stasiun Sultan Syarif Kasim II": "Riau",
    "Stasiun Raja Haji Fisabilillah": "Kepulauan Riau",
    "Stasiun Sultan Thaha": "Jambi",
    "Stasiun Sultan Mahmud Badaruddin II": "Sumatera Selatan",
    "Stasiun Depati Amir": "Bangka Belitung",
}

SEMUA_STASIUN = {**STASIUN_SAMUDRA_HINDIA, **STASIUN_PESISIR_TIMUR}

# ==============================================================================
# 3. FUNGSI PEMUATAN DATA (GANTI DENGAN DATASET CSV/PARQUET ANDA)
# ==============================================================================
@st.cache_data
def muat_data_iklim(nama_stasiun: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Menghasilkan dataset contoh bulanan (1985-2025 historis & 2026-2055 prediksi)
    dengan nilai kalibrasi Stasiun Minangkabau 2026-01 = 289.5 mm/bln.
    Ganti isi fungsi ini dengan pd.read_csv() dataset proyek Anda.
    """
    rng = np.random.default_rng(abs(hash(nama_stasiun)) % (2**32))

    # --- A. Data Historis Bulanan (1985-01 s.d. 2025-12) ---
    tgl_hist = pd.date_range("1985-01-01", "2025-12-01", freq="MS")
    musiman_hist = 240 + 75 * np.cos((tgl_hist.month - 1) * 2 * np.pi / 12)
    rr_hist = np.clip(musiman_hist + rng.normal(0, 48, len(tgl_hist)), 35, 620)
    ff_avg_hist = np.clip(2.2 + 0.45 * np.sin((tgl_hist.month - 1) * 2 * np.pi / 12) + rng.normal(0, 0.25, len(tgl_hist)), 1.2, 4.8)
    ff_x_hist = np.clip(ff_avg_hist * rng.uniform(1.45, 1.85, len(tgl_hist)), 2.5, 9.5)

    df_historis = pd.DataFrame({
        "Stasiun": nama_stasiun,
        "Periode": tgl_hist,
        "Tahun": tgl_hist.year,
        "Bulan": tgl_hist.month,
        "RR_Bulanan": np.round(rr_hist, 1),
        "FF_AVG": np.round(ff_avg_hist, 2),
        "FF_X": np.round(ff_x_hist, 2),
    })

    # --- B. Data Hasil Prediksi Bulanan (2026-01 s.d. 2055-12) ---
    tgl_pred = pd.date_range("2026-01-01", "2055-12-01", freq="MS")
    tren = np.linspace(0, 18, len(tgl_pred))
    musiman_pred = 235 + 65 * np.cos((tgl_pred.month - 1) * 2 * np.pi / 12) + tren
    rr_pred = np.clip(musiman_pred + rng.normal(0, 22, len(tgl_pred)), 45, 580)
    ff_avg_pred = np.clip(2.30 + 0.25 * np.sin((tgl_pred.month - 1) * 2 * np.pi / 12) + rng.normal(0, 0.12, len(tgl_pred)), 1.4, 4.5)
    ff_x_pred = np.clip(ff_avg_pred * 1.63 + rng.normal(0, 0.15, len(tgl_pred)), 2.8, 8.5)

    df_prediksi = pd.DataFrame({
        "Stasiun": nama_stasiun,
        "Periode": tgl_pred,
        "Tahun": tgl_pred.year,
        "Bulan": tgl_pred.month,
        "RR_Bulanan": np.round(rr_pred, 1),
        "FF_AVG": np.round(ff_avg_pred, 2),
        "FF_X": np.round(ff_x_pred, 2),
    })

    # Kalibrasi titik referensi 2026-01 untuk Stasiun Minangkabau sesuai model Anda
    if nama_stasiun == "Stasiun Minangkabau":
        mask_jan26 = (df_prediksi["Tahun"] == 2026) & (df_prediksi["Bulan"] == 1)
        df_prediksi.loc[mask_jan26, "RR_Bulanan"] = 289.5
        df_prediksi.loc[mask_jan26, "FF_AVG"] = 2.33
        df_prediksi.loc[mask_jan26, "FF_X"] = 3.80

    return df_historis, df_prediksi


# ==============================================================================
# 4. MODEL OSEANOGRAFI: KONVERSI ANGIN + SWELL SAMUDRA HINDIA -> GELOMBANG
# ==============================================================================
def klasifikasi_hujan_bmkg(rr_harian: float) -> tuple[str, str]:
    """Mengklasifikasikan intensitas curah hujan harian (mm/hari) standar BMKG."""
    if rr_harian < 0.5:
        return "Berawan / Tidak Hujan", "off"
    if rr_harian <= 20.0:
        return "Hujan Ringan", "normal"
    if rr_harian <= 50.0:
        return "Hujan Sedang", "normal"
    if rr_harian <= 100.0:
        return "Hujan Lebat", "inverse"
    return "Hujan Sangat Lebat", "inverse"


def hitung_gelombang_maritim(
    ff_avg_ms: float,
    ff_x_ms: float,
    rr_harian: float,
    bulan: int,
    nama_stasiun: str,
    mode_ekstrem: bool = False,
) -> dict:
    """
    Menghitung tinggi gelombang signifikan (Hs) dengan memperhitungkan:
    1. Faktor koreksi angin darat ke laut lepas (Hsu, 1981).
    2. Gelombang bangkitan angin lokal (Wind Sea).
    3. Gelombang alun musiman Samudra Hindia (Swell).
    4. Koreksi konvektif curah hujan & opsi anomali cuaca ekstrem / bibit siklon.
    """
    hadap_samudra = nama_stasiun in STASIUN_SAMUDRA_HINDIA

    # Konversi m/s ke knot (1 m/s = 1.943844 knot)
    knot_avg = ff_avg_ms * 1.943844
    knot_x = ff_x_ms * 1.943844

    # Faktor koreksi angin stasiun darat -> perairan terbuka
    faktor_laut = 1.45 if hadap_samudra else 1.25
    if mode_ekstrem:
        faktor_laut *= 1.35

    u_sea_avg = ff_avg_ms * faktor_laut
    u_sea_max = ff_x_ms * faktor_laut

    # Gelombang bangkitan angin lokal (Wind Sea)
    h_wind_min = 0.0246 * (u_sea_avg ** 2)
    h_wind_max = 0.0246 * (u_sea_max ** 2)

    # Komponen gelombang alun (Swell) musiman
    if hadap_samudra:
        swell_bulanan = {
            12: 0.85, 1: 0.85, 2: 0.75,   # Monsun Barat
            3: 0.55,  4: 0.50, 5: 0.65,   # Peralihan I
            6: 0.80,  7: 0.90, 8: 0.85,   # Swell Samudra Hindia Selatan
            9: 0.70, 10: 0.60, 11: 0.70,  # Peralihan II
        }
        h_swell = swell_bulanan.get(bulan, 0.65)
        if mode_ekstrem:
            h_swell += 0.90
    else:
        h_swell = 0.35 if mode_ekstrem else 0.15

    # Koreksi konvektif / hembusan badai lokal dari hujan harian
    if rr_harian >= 20.0:
        koreksi_hujan = 0.15
    elif rr_harian >= 5.0:
        koreksi_hujan = 0.05
    else:
        koreksi_hujan = 0.0

    # Superposisi energi gelombang
    hs_min = round(math.sqrt(h_wind_min ** 2 + (0.80 * h_swell) ** 2) + koreksi_hujan, 2)
    hs_max = round(math.sqrt(h_wind_max ** 2 + (1.15 * h_swell) ** 2) + koreksi_hujan, 2)

    # Klasifikasi tinggi gelombang resmi maritim BMKG
    if hs_max < 0.50:
        kategori = "GELOMBANG TENANG"
        kelas_bmkg = "0,10 - 0,50 m"
        saran = "Aman untuk seluruh aktivitas pelayaran, perahu nelayan, dan wisata bahari."
        delta_color = "normal"
    elif hs_max < 1.25:
        kategori = "GELOMBANG RENDAH"
        kelas_bmkg = "0,50 - 1,25 m"
        saran = "Kondisi relatif aman. Perahu nelayan kecil tetap perlu mewaspadai perubahan angin mendadak."
        delta_color = "normal"
    elif hs_max < 2.50:
        kategori = "GELOMBANG SEDANG"
        kelas_bmkg = "1,25 - 2,50 m"
        saran = "Waspada bagi perahu nelayan (kecepatan angin > 15 knot dan gelombang > 1,25 m) serta kapal tongkang."
        delta_color = "off"
    elif hs_max < 4.00:
        kategori = "GELOMBANG TINGGI"
        kelas_bmkg = "2,50 - 4,00 m"
        saran = "Berbahaya bagi perahu nelayan, kapal tongkang, dan kapal ferry. Tunda pelayaran jarak jauh."
        delta_color = "inverse"
    else:
        kategori = "GELOMBANG SANGAT TINGGI"
        kelas_bmkg = "> 4,00 m"
        saran = "Sangat berbahaya bagi seluruh jenis kapal. Aktivitas pelayaran wajib ditunda."
        delta_color = "inverse"

    return {
        "knot_avg": round(knot_avg, 1),
        "knot_x": round(knot_x, 1),
        "u_sea_avg_knot": round(u_sea_avg * 1.943844, 1),
        "u_sea_max_knot": round(u_sea_max * 1.943844, 1),
        "h_wind_max": round(h_wind_max, 2),
        "h_swell": round(h_swell, 2),
        "hs_min": hs_min,
        "hs_max": hs_max,
        "kategori": kategori,
        "kelas_bmkg": kelas_bmkg,
        "saran": saran,
        "delta_color": delta_color,
        "zona": "Pesisir Barat (Menghadap Samudra Hindia)" if hadap_samudra else "Pesisir Timur / Perairan Selat",
    }


# ==============================================================================
# 5. SIDEBAR & GRAFIK DERET WAKTU IKLIM SUMATERA
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Pengaturan Stasiun")
    stasiun_terpilih = st.selectbox(
        "Pilih Stasiun Meteorologi:",
        options=list(SEMUA_STASIUN.keys()),
        index=0,
    )
    provinsi = SEMUA_STASIUN[stasiun_terpilih]
    st.caption(f"Provinsi: **{provinsi}**")
    st.divider()
    st.markdown(
        "**Catatan Metodologi:**\n"
        "- Proyeksi 2026-2055 merepresentasikan rata-rata klimatologi bulanan.\n"
        "- Aktifkan opsi **Simulasi Anomali Siklon** untuk menguji skenario cuaca ekstrem harian."
    )

df_hist, df_pred = muat_data_iklim(stasiun_terpilih)

st.title("🌦️ Dashboard Iklim Sumatera")
st.caption(f"Analisis Historis (1985-2025) & Proyeksi Iklim-Maritim (2026-2055) | {stasiun_terpilih}")

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=df_hist["Periode"],
        y=df_hist["RR_Bulanan"],
        mode="lines",
        name="Data Historis (1985-2025)",
        line=dict(color="#63b3ed", width=1.6),
    )
)
fig.add_trace(
    go.Scatter(
        x=df_pred["Periode"],
        y=df_pred["RR_Bulanan"],
        mode="lines",
        name="Hasil Prediksi Model (2026-2055)",
        line=dict(color="#38b2ac", width=1.6, dash="dot"),
    )
)
fig.update_layout(
    height=320,
    margin=dict(l=20, r=20, t=30, b=20),
    xaxis_title="Waktu",
    yaxis_title="Curah Hujan Bulanan (mm/bln)",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    template="plotly_dark",
)
st.plotly_chart(fig, use_container_width=True)

st.divider()

# ==============================================================================
# 6. BAGIAN HASIL GELOMBANG AIR LAUT & SARAN PELAYANAN
# ==============================================================================
OPSI_PREDIKSI = "🔮 Masukkan Tanggal Hasil Prediksi (2026–2055)"
OPSI_HISTORIS = "📅 Masukkan Tanggal Data Historis (1985–2025)"
OPSI_MANUAL = "🎛️ Simulasi Manual Curah Hujan & Kecepatan Angin"

sumber_data = st.radio(
    "Pilih Sumber Data Gelombang:",
    options=[OPSI_PREDIKSI, OPSI_HISTORIS, OPSI_MANUAL],
    horizontal=True,
)

label_judul_mode = {
    OPSI_PREDIKSI: "Berdasarkan Tanggal Prediksi",
    OPSI_HISTORIS: "Berdasarkan Data Historis",
    OPSI_MANUAL: "Berdasarkan Simulasi Manual",
}[sumber_data]

st.subheader(f"🌊 Hasil Gelombang Air Laut & Saran Pelayaran ({label_judul_mode})")

col_kiri, col_kanan = st.columns([1.05, 2.2])

if sumber_data == OPSI_PREDIKSI:
    with col_kiri:
        tgl_pilih = st.date_input(
            "Masukkan Tanggal Prediksi:",
            value=datetime.date(2026, 1, 31),
            min_value=datetime.date(2026, 1, 1),
            max_value=datetime.date(2055, 12, 31),
            format="YYYY/MM/DD",
        )
        mode_ekstrem = st.checkbox(
            "Simulasi Anomali Cuaca Ekstrem / Bibit Siklon",
            value=False,
            help="Menambahkan faktor lonjakan angin & gelombang alun saat terjadi gangguan sinoptik seperti bibit siklon tropis.",
        )

    baris = df_pred[(df_pred["Tahun"] == tgl_pilih.year) & (df_pred["Bulan"] == tgl_pilih.month)].iloc[0]
    jml_hari = calendar.monthrange(tgl_pilih.year, tgl_pilih.month)[1]
    rr_bulanan = float(baris["RR_Bulanan"])
    rr_harian = round(rr_bulanan / jml_hari, 1)
    ff_avg = float(baris["FF_AVG"])
    ff_x = float(baris["FF_X"])
    bulan_aktif = tgl_pilih.month

    teks_banner = (
        f"Menampilkan prakiraan gelombang air laut untuk <strong>Tanggal Prediksi {tgl_pilih.strftime('%d-%m-%Y')}</strong> "
        f"(Periode Bulanan Model: <strong>{tgl_pilih.strftime('%Y-%m')}</strong> | "
        f"Total RR Bulanan: <strong>{rr_bulanan:.1f} mm/bln</strong>) di <strong>{stasiun_terpilih}</strong>."
    )

elif sumber_data == OPSI_HISTORIS:
    with col_kiri:
        tgl_pilih = st.date_input(
            "Masukkan Tanggal Historis:",
            value=datetime.date(2024, 12, 15),
            min_value=datetime.date(1985, 1, 1),
            max_value=datetime.date(2025, 12, 31),
            format="YYYY/MM/DD",
        )
        mode_ekstrem = st.checkbox(
            "Simulasi Anomali Cuaca Ekstrem / Bibit Siklon",
            value=False,
        )

    baris = df_hist[(df_hist["Tahun"] == tgl_pilih.year) & (df_hist["Bulan"] == tgl_pilih.month)].iloc[0]
    jml_hari = calendar.monthrange(tgl_pilih.year, tgl_pilih.month)[1]
    rr_bulanan = float(baris["RR_Bulanan"])
    rr_harian = round(rr_bulanan / jml_hari, 1)
    ff_avg = float(baris["FF_AVG"])
    ff_x = float(baris["FF_X"])
    bulan_aktif = tgl_pilih.month

    teks_banner = (
        f"Menampilkan rekonstruksi gelombang air laut untuk <strong>Tanggal Historis {tgl_pilih.strftime('%d-%m-%Y')}</strong> "
        f"(Periode Arsip: <strong>{tgl_pilih.strftime('%Y-%m')}</strong> | "
        f"Total RR Bulanan: <strong>{rr_bulanan:.1f} mm/bln</strong>) di <strong>{stasiun_terpilih}</strong>."
    )

else:
    with col_kiri:
        rr_harian = st.number_input("Estimasi Curah Hujan (mm/hari):", min_value=0.0, max_value=300.0, value=8.3, step=0.5)
        ff_avg = st.number_input("Angin Rata-rata FF_AVG (m/s):", min_value=0.0, max_value=30.0, value=2.33, step=0.1)
        ff_x = st.number_input("Angin Maksimum FF_X (m/s):", min_value=0.0, max_value=45.0, value=3.80, step=0.1)
        bulan_aktif = st.selectbox("Bulan Musim (1-12):", options=list(range(1, 13)), index=0)
        mode_ekstrem = st.checkbox("Simulasi Anomali Cuaca Ekstrem / Bibit Siklon", value=False)

    teks_banner = (
        f"Menampilkan simulasi manual parameter cuaca untuk <strong>{stasiun_terpilih}</strong> "
        f"(Bulan ke-{bulan_aktif} | Input Hujan: <strong>{rr_harian:.1f} mm/hari</strong> | "
        f"Angin Maks: <strong>{ff_x:.2f} m/s</strong>)."
    )

with col_kanan:
    st.markdown(f'<div class="info-banner-navy">{teks_banner}</div>', unsafe_allow_html=True)

# Hitung gelombang dan kategori cuaca
hasil = hitung_gelombang_maritim(
    ff_avg_ms=ff_avg,
    ff_x_ms=ff_x,
    rr_harian=rr_harian,
    bulan=bulan_aktif,
    nama_stasiun=stasiun_terpilih,
    mode_ekstrem=mode_ekstrem,
)
label_hujan, warna_hujan = klasifikasi_hujan_bmkg(rr_harian)

# ==============================================================================
# 7. EMPAT KARTU METRIK UTAMA & REKOMENDASI KESELAMATAN PELAYARAN
# ==============================================================================
st.write("")
m1, m2, m3, m4 = st.columns(4)

with m1:
    st.metric(
        label="Estimasi Curah Hujan (RR)",
        value=f"{rr_harian:.1f} mm/hari",
        delta=label_hujan,
        delta_color=warna_hujan,
    )

with m2:
    st.metric(
        label="Angin Rata-rata (FF_AVG)",
        value=f"{ff_avg:.2f} m/s",
        delta=f"{hasil['knot_avg']:.1f} knot",
        delta_color="normal",
    )

with m3:
    st.metric(
        label="Angin Maksimum (FF_X)",
        value=f"{ff_x:.2f} m/s",
        delta=f"{hasil['knot_x']:.1f} knot",
        delta_color="normal",
    )

with m4:
    st.metric(
        label="Prakiraan Tinggi Gelombang",
        value=f"{hasil['hs_min']:.2f} – {hasil['hs_max']:.2f} m".replace(".", ","),
        delta=f"{hasil['kategori']} ({hasil['kelas_bmkg']})",
        delta_color=hasil["delta_color"],
    )

st.markdown(
    f"""
    <div class="saran-card">
        <strong>🚢 Saran Keselamatan Pelayaran ({hasil['zona']}):</strong><br>
        {hasil['saran']}<br><br>
        <small>
        <strong>Rincian Fisika Gelombang:</strong> Angin permukaan laut terkoreksi = <strong>{hasil['u_sea_avg_knot']} - {hasil['u_sea_max_knot']} knot</strong> | 
        Komponen Wind Sea Maks = <strong>{hasil['h_wind_max']:.2f} m</strong> | 
        Baseline Swell Musiman = <strong>{hasil['h_swell']:.2f} m</strong>.<br>
        <em>Catatan: Proyeksi bulanan mencerminkan kondisi klimatologi rata-rata dan tidak menggantikan peringatan dini cuaca ekstrem harian BMKG (seperti kemunculan bibit siklon tropis).</em>
        </small>
    </div>
    """,
    unsafe_allow_html=True,
)
