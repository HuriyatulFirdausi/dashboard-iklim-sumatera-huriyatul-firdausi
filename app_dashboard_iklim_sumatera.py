    section("📊 Validasi dan Evaluasi Model")
    st.write(f"**Stasiun terpilih:** {station}")

    if current_result is None:
        st.info(
            "Hasil untuk stasiun ini belum tersedia. Buka halaman Dashboard dan jalankan "
            "analisis Random Forest terlebih dahulu."
        )
        if load_error:
            st.caption(load_error)
    else:
        show_result_summary(current_result)
        show_analysis_tables(current_result)

        section("🔮 Prakiraan Curah Hujan 2026–2055")
        show_forecast(current_result, monthly_full)

        with st.expander("Lihat pengaturan dan periode evaluasi yang digunakan"):
            st.json(current_result["settings"])


# ============================================================
# HALAMAN PROFIL PENELITI
# ============================================================

else:
    section("👤 Profil Peneliti & Akademik")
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
        unsafe_allow_html=True,
    )

    section("📚 Judul Penelitian")
    st.info("MACHINE LEARNING UNTUK MEMPREDIKSI PERUBAHAN IKLIM WILAYAH PESISIR PANTAI PULAU SUMATERA")

    section("🧪 Metodologi Penelitian")
    methodology = pd.DataFrame(
        {
            "Komponen": [
                "Data historis", "Periode historis", "Target", "Prediktor iklim",
                "Arsitektur model", "Random Forest", "Scaling", "Pembagian data",
                "Validasi", "Evaluasi", "Forecast",
            ],
            "Keterangan": [
                "Data harian yang diagregasi menjadi data bulanan",
                "Januari 1985–Desember 2025",
                "Curah hujan bulanan (RR)",
                "TN, TX, TAVG, RH_AVG, FF_X, FF_AVG",
                "Model bantu prediktor iklim dan model utama curah hujan",
                "200 estimator; min_samples_leaf=2; max_features=1.0; random_state=42",
                "MinMaxScaler di dalam Pipeline",
                "70% training : 30% testing secara kronologis",
                "TimeSeriesSplit sebanyak 5 fold",
                "RMSE, MAE, dan R²; prediksi testing dilakukan secara rekursif",
                "Januari 2026–Desember 2055 (360 bulan)",
            ],
        }
    )
    st.dataframe(methodology, use_container_width=True, hide_index=True)

    section("ℹ️ Catatan Metodologis")
    st.warning(
        "Prakiraan 2026–2055 merupakan proyeksi rekursif berdasarkan pola historis dan "
        "hubungan prediktif yang dipelajari model. Hasil ini bukan proyeksi berbasis skenario "
        "emisi/SSP atau keluaran model iklim global. Nilai feature importance tidak menunjukkan kausalitas."
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer-box">
    🌍 Wilayah Pesisir Pulau Sumatera &nbsp; | &nbsp;
    📅 Data Historis 1985–2025 &nbsp; | &nbsp;
    🤖 Random Forest Dua Tahap &nbsp; | &nbsp;
    🔮 Prediksi 2026–2055
    </div>
    """,
    unsafe_allow_html=True,
)
