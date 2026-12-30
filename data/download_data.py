"""Skrip pengunduhan dataset Crop Yield Prediction (yield_df.csv) dari Kaggle."""

import glob
import io
import os
import shutil
import urllib.request
import zipfile

KAGGLE_ZIP_URL = "https://www.kaggle.com/api/v1/datasets/download/patelris/crop-yield-prediction-dataset"


def download_via_kagglehub(target_path: str) -> bool:
    try:
        import kagglehub
    except ImportError:
        return False

    dl_dir = kagglehub.dataset_download("patelris/crop-yield-prediction-dataset")
    matches = glob.glob(os.path.join(dl_dir, "**", "yield_df.csv"), recursive=True)
    if not matches:
        return False
    shutil.copy2(matches[0], target_path)
    return True


def download_via_http(target_path: str) -> None:
    req = urllib.request.Request(
        KAGGLE_ZIP_URL,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw_zip = resp.read()

    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        csv_members = [m for m in zf.namelist() if m.endswith("yield_df.csv")]
        if not csv_members:
            raise FileNotFoundError("File yield_df.csv tidak ditemukan di dalam arsip unduhan Kaggle.")
        with zf.open(csv_members[0]) as src, open(target_path, "wb") as dst:
            shutil.copyfileobj(src, dst)


def main():
    os.makedirs("data", exist_ok=True)
    target = os.path.join("data", "yield_df.csv")

    if download_via_kagglehub(target):
        print(f"Dataset berhasil diunduh via kagglehub ke {target}")
        return

    print("Mengunduh langsung dari Kaggle public API...")
    download_via_http(target)
    size_mb = os.path.getsize(target) / (1024 * 1024)
    print(f"Dataset berhasil diunduh dan diekstrak ke {target} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
