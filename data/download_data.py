"""Skrip pengunduhan dataset Crop Yield Prediction (yield_df.csv) dari Kaggle."""

import glob
import os
import shutil


def main():
    try:
        import kagglehub
    except ImportError as exc:
        raise SystemExit(
            "Paket 'kagglehub' belum terpasang. Jalankan: pip install kagglehub"
        ) from exc

    dl_dir = kagglehub.dataset_download("patelris/crop-yield-prediction-dataset")
    matches = glob.glob(os.path.join(dl_dir, "**", "yield_df.csv"), recursive=True)
    if not matches:
        raise FileNotFoundError("File yield_df.csv tidak ditemukan pada hasil unduhan Kaggle.")

    os.makedirs("data", exist_ok=True)
    target = os.path.join("data", "yield_df.csv")
    shutil.copy2(matches[0], target)
    print(f"Dataset berhasil disalin ke {target}")


if __name__ == "__main__":
    main()
