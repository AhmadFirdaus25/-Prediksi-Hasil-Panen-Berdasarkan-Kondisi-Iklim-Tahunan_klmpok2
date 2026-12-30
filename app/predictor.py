"""Modul inferensi dan validasi input untuk model prediksi hasil panen (Kelompok 2)."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

HG_TO_TON = 10_000.0
GLOBAL_MAE_TON = 2.294

# MAE per subkelompok dari evaluasi uji (Tabel 9 laporan / Cell 18 notebook)
COMMODITY_MAE_TON = {
    "Potatoes": 4.158,
    "Plantains and others": 3.910,
    "Sweet potatoes": 3.570,
    "Cassava": 3.277,
    "Maize": 2.308,
    "Yams": 1.757,
    "Rice, paddy": 1.522,
    "Wheat": 1.467,
    "Sorghum": 1.250,
    "Soybeans": 0.666,
}

INDONESIA_MAE_TON = 2.953

# Rentang valid fisik & logis untuk menolak input tidak valid (Skenario 3)
BOUNDS = {
    "Year": (1960, 2100),
    "average_rain_fall_mm_per_year": (0.0, 15_000.0),
    "pesticides_tonnes": (0.0, 2_000_000.0),
    "avg_temp": (-30.0, 60.0),
}

# Rentang historis data latih (1990–2008) untuk mendeteksi kasus tepi / edge case (Skenario 2)
TRAIN_RANGE = {
    "Year": (1990, 2013),
    "average_rain_fall_mm_per_year": (51.0, 3240.0),
    "pesticides_tonnes": (0.04, 312_637.0),
    "avg_temp": (1.61, 30.02),
}

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "model_final.joblib"
METADATA_PATH = ROOT_DIR / "models" / "model_metadata.json"
DATA_PATH = ROOT_DIR / "data" / "yield_df.csv"


@dataclass
class PredictionResult:
    pred_hg_ha: float
    pred_ton_ha: float
    margin_ton_ha: float
    margin_label: str
    low_ton_ha: float
    high_ton_ha: float
    inference_ms: float
    warnings: list[str]
    is_edge_case: bool


def load_model_and_metadata():
    """Memuat model final tersimpan (tanpa melatih ulang) beserta metadata pustaka."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Berkas model tidak ditemukan di {MODEL_PATH}. "
            "Jalankan notebooks/proyek_ml.ipynb (Restart & Run All) terlebih dahulu."
        )
    model = joblib.load(MODEL_PATH)
    metadata: dict[str, Any] = {}
    if METADATA_PATH.exists():
        with open(METADATA_PATH, encoding="utf-8") as f:
            metadata = json.load(f)
    return model, metadata


def get_known_categories(model) -> tuple[list[str], list[str]]:
    """Ambil daftar 100 negara (Area) dan 10 komoditas (Item) langsung dari encoder model."""
    try:
        ohe = model.named_steps["preprocess"].named_transformers_["cat"].named_steps["onehot"]
        areas = sorted([str(x) for x in ohe.categories_[0]])
        items = sorted([str(x) for x in ohe.categories_[1]])
        return areas, items
    except Exception:
        return ["Indonesia"], sorted(COMMODITY_MAE_TON.keys())


def validate_inputs(
    area: Any,
    item: Any,
    year: Any,
    rainfall: Any,
    pesticides: Any,
    avg_temp: Any,
    known_areas: list[str] | None = None,
    known_items: list[str] | None = None,
) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    """Validasi ketat input pengguna.

    Returns:
        (cleaned_dict_or_None, errors, edge_warnings)
    """
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Validasi kategorik
    area_str = "" if area is None else str(area).strip()
    item_str = "" if item is None else str(item).strip()
    if not area_str:
        errors.append("Kolom Negara (Area) tidak boleh kosong.")
    if not item_str:
        errors.append("Kolom Komoditas (Item) tidak boleh kosong.")

    # 2. Validasi numerik
    parsed: dict[str, float | int] = {}
    numeric_specs = [
        ("Year", year, "Tahun", True),
        ("average_rain_fall_mm_per_year", rainfall, "Curah hujan tahunan (mm/tahun)", False),
        ("pesticides_tonnes", pesticides, "Penggunaan pestisida (ton)", False),
        ("avg_temp", avg_temp, "Suhu rata-rata (°C)", False),
    ]

    for key, raw_val, label, is_int in numeric_specs:
        if raw_val is None or (isinstance(raw_val, str) and not raw_val.strip()):
            errors.append(f"{label} tidak boleh kosong.")
            continue
        try:
            num = float(raw_val)
            if math.isnan(num) or math.isinf(num):
                raise ValueError("NaN/Inf")
        except (TypeError, ValueError):
            errors.append(f"{label} harus berupa angka valid (diterima: {raw_val!r}).")
            continue

        lo, hi = BOUNDS[key]
        if num < lo or num > hi:
            errors.append(
                f"{label} berada di luar batas wajar [{lo:g} s.d. {hi:g}] (diterima: {num:g})."
            )
            continue

        parsed[key] = int(round(num)) if is_int else float(num)

    if errors:
        return None, errors, warnings

    # 3. Deteksi kasus tepi (edge case) yang tetap valid namun perlu peringatan
    if known_areas and area_str not in known_areas:
        warnings.append(
            f"Negara '{area_str}' belum pernah muncul pada data latih (1990–2008); "
            "ditangani aman oleh OneHotEncoder(handle_unknown='ignore'), namun akurasi dapat menurun."
        )
    if known_items and item_str not in known_items:
        warnings.append(
            f"Komoditas '{item_str}' tidak termasuk 10 komoditas dataset; "
            "prediksi hanya mengandalkan pola umum dan berisiko tinggi meleset."
        )

    yr = parsed["Year"]
    if yr < TRAIN_RANGE["Year"][0] or yr > TRAIN_RANGE["Year"][1]:
        warnings.append(
            f"Tahun {yr} berada di luar cakupan historis dataset (1990–2013); "
            "waspadai pergeseran iklim (data drift) karena model berbasis pohon tidak mengekstrapolasi tren."
        )

    for key, label in [
        ("average_rain_fall_mm_per_year", "Curah hujan"),
        ("pesticides_tonnes", "Pestisida"),
        ("avg_temp", "Suhu rata-rata"),
    ]:
        t_lo, t_hi = TRAIN_RANGE[key]
        val = parsed[key]
        if val < t_lo or val > t_hi:
            warnings.append(
                f"{label} ({val:,.2f}) melampaui rentang historis data latih [{t_lo:,.2f} – {t_hi:,.2f}] (kasus tepi/ekstrem)."
            )

    cleaned = {
        "Year": parsed["Year"],
        "average_rain_fall_mm_per_year": parsed["average_rain_fall_mm_per_year"],
        "pesticides_tonnes": parsed["pesticides_tonnes"],
        "avg_temp": parsed["avg_temp"],
        "Area": area_str,
        "Item": item_str,
    }
    return cleaned, errors, warnings


def predict_yield(
    model,
    cleaned_input: dict[str, Any],
    warnings: list[str] | None = None,
) -> PredictionResult:
    """Jalankan inferensi 1 baris menggunakan model tersimpan dan hitung rentang ±MAE."""
    df_in = pd.DataFrame([cleaned_input])
    t0 = time.perf_counter()
    pred_hg = float(model.predict(df_in)[0])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    pred_ton = pred_hg / HG_TO_TON
    item_name = cleaned_input["Item"]
    if item_name in COMMODITY_MAE_TON:
        margin_ton = COMMODITY_MAE_TON[item_name]
        margin_label = f"±MAE spesifik {item_name} ({margin_ton:.2f} ton/ha)"
    else:
        margin_ton = GLOBAL_MAE_TON
        margin_label = f"±MAE global ({margin_ton:.2f} ton/ha)"

    low_ton = max(0.0, pred_ton - margin_ton)
    high_ton = pred_ton + margin_ton
    warn_list = list(warnings or [])

    return PredictionResult(
        pred_hg_ha=pred_hg,
        pred_ton_ha=pred_ton,
        margin_ton_ha=margin_ton,
        margin_label=margin_label,
        low_ton_ha=low_ton,
        high_ton_ha=high_ton,
        inference_ms=elapsed_ms,
        warnings=warn_list,
        is_edge_case=len(warn_list) > 0,
    )
