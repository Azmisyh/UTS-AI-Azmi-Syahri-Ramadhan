"""Feature engineering Kasus 3: klasifikasi spesies penguin (Palmer Penguins).

Fungsi di sini dipakai bersama oleh latih.py (training) dan app.py (inferensi),
sehingga perlakuan data saat training dan saat prediksi selalu identik.
"""
import numpy as np
import pandas as pd

TARGET = "species"

KOLOM_UKUR = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
FITUR_NUMERIK = KOLOM_UKUR + ["bill_ratio"]
FITUR_KATEGORIK = ["island", "sex"]
FITUR = FITUR_NUMERIK + FITUR_KATEGORIK

# Kolom yang sengaja dibuang dari fitur beserta alasannya (dipakai di laporan/aplikasi)
KOLOM_DIBUANG = {
    "year": "Tahun pengamatan bukan ciri biologis penguin; hanya penanda waktu "
            "pencatatan sehingga berisiko membuat model menghafal pola pengambilan data.",
    "species": "Ini target yang diprediksi.",
}

NILAI_SEX = ["female", "male", "unknown"]


def bersihkan_data(df: pd.DataFrame) -> pd.DataFrame:
    """Pembersihan tingkat baris. Tidak menghitung statistik apa pun,
    jadi aman dijalankan SEBELUM train/test split (tidak ada kebocoran data)."""
    df = df.copy()
    df = df.drop_duplicates()
    df = df.dropna(subset=[TARGET])
    # Baris yang seluruh ukuran fisiknya kosong tidak membawa informasi apa pun.
    df = df.dropna(subset=KOLOM_UKUR, how="all")
    return df.reset_index(drop=True)


def buat_fitur(df: pd.DataFrame) -> pd.DataFrame:
    """Membuat fitur baru dan merapikan fitur lama.

    - bill_ratio = bill_length_mm / bill_depth_mm (bentuk paruh, tidak bergantung ukuran badan)
    - sex: nilai kosong diisi kategori 'unknown' (bukan modus, agar tidak mengarang jenis kelamin)
    - year dibuang (tidak ada di FITUR)

    Imputasi nilai numerik yang bergantung statistik (median) TIDAK dilakukan di sini,
    melainkan di dalam Pipeline agar hanya dihitung dari data train.
    """
    df = df.copy()

    if "sex" not in df.columns:
        df["sex"] = "unknown"
    df["sex"] = df["sex"].fillna("unknown").astype(str).str.lower().str.strip()
    df.loc[~df["sex"].isin(NILAI_SEX), "sex"] = "unknown"

    df["bill_ratio"] = (df["bill_length_mm"] / df["bill_depth_mm"]).replace(
        [np.inf, -np.inf], np.nan
    )
    return df[FITUR]
