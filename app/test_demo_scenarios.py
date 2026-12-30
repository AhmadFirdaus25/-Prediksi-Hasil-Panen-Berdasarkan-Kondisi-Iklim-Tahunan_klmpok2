"""Pengujian otomatis 3 skenario wajib demo (Butir e1) terhadap models/model_final.joblib."""

from predictor import get_known_categories, load_model_and_metadata, predict_yield, validate_inputs


def main():
    model, metadata = load_model_and_metadata()
    known_areas, known_items = get_known_categories(model)
    print(f"Model dimuat sukses: {metadata.get('model_file')} ({metadata.get('model_size_mb')} MB)")
    print(f"Kategori dikenal: {len(known_areas)} negara, {len(known_items)} komoditas\n")

    # Skenario 1: Kasus Tipikal
    c1, e1, w1 = validate_inputs("Indonesia", "Rice, paddy", 2012, 2702, 1597, 26.5, known_areas, known_items)
    assert not e1 and c1 is not None and not w1, f"Skenario 1 gagal: errors={e1}, warnings={w1}"
    r1 = predict_yield(model, c1, w1)
    print(
        f"[OK] Skenario 1 (Tipikal — Indonesia, Rice, paddy, 2012): "
        f"{r1.pred_ton_ha:.2f} ton/ha | rentang [{r1.low_ton_ha:.2f}, {r1.high_ton_ha:.2f}] ton/ha | {r1.inference_ms:.2f} ms"
    )

    # Skenario 2: Kasus Tepi (Edge Case)
    c2, e2, w2 = validate_inputs("Belgium", "Potatoes", 2025, 3600, 350000, 33.5, known_areas, known_items)
    assert not e2 and c2 is not None and len(w2) >= 3, f"Skenario 2 gagal: errors={e2}, warnings={w2}"
    r2 = predict_yield(model, c2, w2)
    print(
        f"[OK] Skenario 2 (Tepi — Belgium, Potatoes, 2025 ekstrem): "
        f"{r2.pred_ton_ha:.2f} ton/ha | rentang [{r2.low_ton_ha:.2f}, {r2.high_ton_ha:.2f}] ton/ha | "
        f"{len(r2.warnings)} peringatan edge-case | {r2.inference_ms:.2f} ms"
    )

    # Skenario 3: Input Tidak Valid (wajib ditolak dengan pesan jelas)
    c3, e3, _ = validate_inputs("Indonesia", "Maize", 1800, -450, -120, 95, known_areas, known_items)
    assert c3 is None and len(e3) == 4, f"Skenario 3 gagal: c3={c3}, errors={e3}"
    print(f"[OK] Skenario 3 (Tidak Valid — ditolak dengan {len(e3)} pesan galat jelas):")
    for msg in e3:
        print(f"     - {msg}")

    # Skenario 3b: Input teks bukan angka / kosong
    c4, e4, _ = validate_inputs("", "Wheat", "abc", "", 100, 20, known_areas, known_items)
    assert c4 is None and len(e4) == 3, f"Skenario 3b gagal: c4={c4}, errors={e4}"
    print(f"[OK] Skenario 3b (Teks/Kosong — ditolak dengan {len(e4)} pesan galat jelas)")

    print("\nSEMUA SKENARIO DEMO LOLOS 100%!")


if __name__ == "__main__":
    main()
