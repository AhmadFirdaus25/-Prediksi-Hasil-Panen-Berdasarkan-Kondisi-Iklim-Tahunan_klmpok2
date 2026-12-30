"""Aplikasi Demo Prediksi Hasil Panen Berdasarkan Kondisi Iklim Tahunan — Kelompok 2."""

import streamlit as st

from predictor import (
    COMMODITY_MAE_TON,
    GLOBAL_MAE_TON,
    INDONESIA_MAE_TON,
    get_known_categories,
    load_model_and_metadata,
    predict_yield,
    validate_inputs,
)

st.set_page_config(
    page_title="Prediksi Hasil Panen — Kelompok 2",
    page_icon="🌾",
    layout="wide",
)


@st.cache_resource
def init_model():
    model, metadata = load_model_and_metadata()
    areas, items = get_known_categories(model)
    return model, metadata, areas, items


model, metadata, known_areas, known_items = init_model()

# Preset 3 skenario wajib demo (Butir e1)
PRESETS = {
    "tipikal": {
        "label": "Skenario 1: Kasus Tipikal (Indonesia — Padi)",
        "area": "Indonesia",
        "item": "Rice, paddy",
        "year": "2012",
        "rainfall": "2702",
        "pesticides": "1597",
        "avg_temp": "26.5",
        "note": "Kondisi iklim normal di Indonesia pada periode data uji (2012).",
    },
    "tepi": {
        "label": "Skenario 2: Kasus Tepi / Edge Case (Iklim Ekstrem & Tahun 2025)",
        "area": "Belgium",
        "item": "Potatoes",
        "year": "2025",
        "rainfall": "3600",
        "pesticides": "350000",
        "avg_temp": "33.5",
        "note": "Tahun di luar cakupan 1990–2013 serta curah hujan, pestisida, dan suhu melampaui rentang historis latih.",
    },
    "invalid": {
        "label": "Skenario 3: Input Tidak Valid (Ditolak Sistem)",
        "area": "Indonesia",
        "item": "Maize",
        "year": "1800",
        "rainfall": "-450",
        "pesticides": "-120",
        "avg_temp": "95",
        "note": "Tahun di luar batas wajar, curah hujan & pestisida negatif, serta suhu ekstrem 95 °C — wajib ditolak dengan pesan jelas.",
    },
}

# Inisialisasi session state form
defaults = PRESETS["tipikal"]
for k in ("area", "item", "year", "rainfall", "pesticides", "avg_temp"):
    if k not in st.session_state:
        st.session_state[k] = defaults[k]
if "active_note" not in st.session_state:
    st.session_state["active_note"] = defaults["note"]

# Sidebar: Informasi Model Tersimpan & Reproduksibilitas
with st.sidebar:
    st.header("Informasi Model Final")
    st.markdown(
        """
        - **Kelompok:** Kelompok 2 (`klmpok2`)
        - **Model:** `DecisionTreeRegressor` Tuned
        - **Hiperparameter:** `max_depth=8`, `min_samples_leaf=5`, `min_samples_split=40`
        - **Berkas Model:** `models/model_final.joblib`
        - **Mode Demo:** Memuat model tersimpan *(tanpa melatih ulang)*
        """
    )
    if metadata:
        st.subheader("Versi Pustaka Tersimpan")
        libs = metadata.get("libraries", {})
        st.code(
            f"Python      : {metadata.get('python_version', '-')}\n"
            f"scikit-learn: {libs.get('scikit-learn', '-')}\n"
            f"pandas      : {libs.get('pandas', '-')}\n"
            f"numpy       : {libs.get('numpy', '-')}\n"
            f"joblib      : {libs.get('joblib', '-')}\n"
            f"Ukuran model: {metadata.get('model_size_mb', 0.03)} MB",
            language="text",
        )
    st.subheader("Acuan Kinerja Data Uji")
    st.markdown(
        f"- MAE Global: **{GLOBAL_MAE_TON:.2f} ton/ha** *(95% CI: 2,22–2,37)*\n"
        f"- MAE Indonesia: **{INDONESIA_MAE_TON:.2f} ton/ha** *(R² = 0,689)*\n"
        "- Penurunan MAE vs Baseline: **-64,74%**"
    )

# Header utama
st.title("Prediksi Produktivitas Hasil Panen Pangan")
st.caption(
    "Aplikasi Demo Minggu 3 — Kelompok 2 (Ahmad Firdaus, Dirham Raihan, Andi Egi Viandra Dwi Satya, "
    "Andi Muh Ashar, Abdul Azis) | Repositori: klmpok2"
)

# Baris tombol preset 3 skenario demo
st.subheader("Preset 3 Skenario Demo (Butir e1)")
c_p1, c_p2, c_p3 = st.columns(3)
for col, key in [(c_p1, "tipikal"), (c_p2, "tepi"), (c_p3, "invalid")]:
    with col:
        if st.button(PRESETS[key]["label"], use_container_width=True):
            for field in ("area", "item", "year", "rainfall", "pesticides", "avg_temp"):
                st.session_state[field] = PRESETS[key][field]
            st.session_state["active_note"] = PRESETS[key]["note"]
            st.rerun()

if st.session_state.get("active_note"):
    st.info(f"**Catatan skenario aktif:** {st.session_state['active_note']}")

st.divider()

# Form Input Pengguna
st.subheader("Input Parameter Iklim & Komoditas")
col1, col2, col3 = st.columns(3)

area_options = known_areas + ["(Ketik Negara Lain)"]
cur_area = st.session_state["area"]
area_idx = area_options.index(cur_area) if cur_area in known_areas else len(area_options) - 1

with col1:
    selected_area = st.selectbox("Negara (Area)", area_options, index=area_idx)
    if selected_area == "(Ketik Negara Lain)":
        area_val = st.text_input("Nama Negara Kustom", value="" if cur_area in known_areas else cur_area)
    else:
        area_val = selected_area
    year_val = st.text_input("Tahun (1960–2100)", key="year")

item_options = known_items + ["(Ketik Komoditas Lain)"]
cur_item = st.session_state["item"]
item_idx = item_options.index(cur_item) if cur_item in known_items else len(item_options) - 1

with col2:
    selected_item = st.selectbox("Jenis Komoditas (Item)", item_options, index=item_idx)
    if selected_item == "(Ketik Komoditas Lain)":
        item_val = st.text_input("Nama Komoditas Kustom", value="" if cur_item in known_items else cur_item)
    else:
        item_val = selected_item
    rainfall_val = st.text_input("Curah Hujan Tahunan (mm/tahun)", key="rainfall")

with col3:
    pesticides_val = st.text_input("Penggunaan Pestisida (ton)", key="pesticides")
    avg_temp_val = st.text_input("Suhu Rata-rata Tahunan (°C)", key="avg_temp")

run_pred = st.button("Hitung Prediksi Hasil Panen", type="primary", use_container_width=True)

if run_pred:
    cleaned, errors, warnings = validate_inputs(
        area=area_val,
        item=item_val,
        year=year_val,
        rainfall=rainfall_val,
        pesticides=pesticides_val,
        avg_temp=avg_temp_val,
        known_areas=known_areas,
        known_items=known_items,
    )

    if errors:
        st.error("**Input ditolak — perbaiki kesalahan berikut sebelum prediksi dijalankan:**")
        for err in errors:
            st.markdown(f"- {err}")
    else:
        res = predict_yield(model, cleaned, warnings=warnings)

        if res.is_edge_case:
            st.warning("**Peringatan Kasus Tepi (Edge Case Terdeteksi):**")
            for w in res.warnings:
                st.markdown(f"- {w}")
        else:
            st.success("Prediksi berhasil dijalankan menggunakan model tersimpan (`models/model_final.joblib`).")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Prediksi Hasil Panen", f"{res.pred_ton_ha:.2f} ton/ha")
        m2.metric("Satuan Asli Dataset", f"{res.pred_hg_ha:,.0f} hg/ha")
        m3.metric("Rentang Prediksi (±MAE)", f"{res.low_ton_ha:.2f} – {res.high_ton_ha:.2f} ton/ha")
        m4.metric("Waktu Inferensi", f"{res.inference_ms:.2f} ms")

        st.markdown(
            f"""
            **Tafsir bagi Pengambil Keputusan:**
            - Estimasi titik produktivitas **{cleaned['Item']}** di **{cleaned['Area']}** (tahun **{cleaned['Year']}**)
              adalah **{res.pred_ton_ha:.2f} ton/ha** dengan rentang konservatif **{res.low_ton_ha:.2f} s.d. {res.high_ton_ha:.2f} ton/ha**
              menggunakan margin {res.margin_label}.
            - **Ambang keputusan:** Gunakan batas bawah (**{res.low_ton_ha:.2f} ton/ha**) untuk skenario perencanaan cadangan/impor
              agar menghindari risiko keterlambatan pasokan akibat *overestimate*.
            """
        )

with st.expander("Tabel Acuan Margin Ketidakpastian (±MAE) per Komoditas"):
    st.table(
        [
            {"Komoditas": k, "MAE Data Uji (±ton/ha)": f"±{v:.3f}"}
            for k, v in sorted(COMMODITY_MAE_TON.items(), key=lambda x: x[1])
        ]
    )
