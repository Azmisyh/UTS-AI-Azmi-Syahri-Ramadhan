"""Pelatihan, evaluasi, dan penyimpanan model Kasus 3 (spesies penguin).

Jalankan:  python latih.py
Keluaran:  models/penguins_model.joblib  dan  models/metadata.json
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (RepeatedStratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from fitur import (KOLOM_DIBUANG, KOLOM_UKUR, NILAI_SEX, TARGET,
                   bersihkan_data, buat_fitur)

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "dataset" / "kasus03_penguins.csv"
MODEL_DIR = BASE / "models"
MODEL_PATH = MODEL_DIR / "penguins_model.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"

SEED = 42

# Tiga varian fitur yang dibandingkan
VARIAN_FITUR = {
    # 4 ukuran fisik + island + sex
    "asli": {"numerik": KOLOM_UKUR, "kategorik": ["island", "sex"]},
    # asli + rasio paruh
    "tambah": {"numerik": KOLOM_UKUR + ["bill_ratio"], "kategorik": ["island", "sex"]},
    # tambah, tetapi island dibuang (island sangat terkait spesies)
    "tambah_buang": {"numerik": KOLOM_UKUR + ["bill_ratio"], "kategorik": ["sex"]},
}


def buat_pipeline(model, numerik, kategorik) -> Pipeline:
    """Pipeline lengkap: fitur -> imputasi -> scaling/encoding -> model.
    Semua statistik (median, mean, std, kategori) hanya dipelajari saat .fit() pada data train."""
    praproses = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numerik),
        ("cat", OneHotEncoder(handle_unknown="ignore"), kategorik),
    ])
    return Pipeline([
        ("fitur", FunctionTransformer(buat_fitur)),
        ("praproses", praproses),
        ("model", model),
    ])


def buat_kandidat():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }


def main():
    # 1. Muat & bersihkan (pembersihan tingkat baris, tanpa statistik)
    df_mentah = pd.read_csv(DATA_PATH)
    df = bersihkan_data(df_mentah)
    print(f"Data mentah {df_mentah.shape} -> setelah dibersihkan {df.shape}")

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # 2. Split SEBELUM imputasi / scaling / encoding
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    print(f"Train: {len(X_train)} baris | Test: {len(X_test)} baris")

    # 3. Bandingkan algoritma x varian fitur dengan repeated stratified CV di data TRAIN saja
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    tabel_cv, ringkasan = {}, []
    for nama_model in buat_kandidat():
        tabel_cv[nama_model] = {}
        for varian, kol in VARIAN_FITUR.items():
            pipe = buat_pipeline(buat_kandidat()[nama_model], kol["numerik"], kol["kategorik"])
            hasil = cross_validate(pipe, X_train, y_train, cv=cv,
                                   scoring={"f1": "f1_macro", "acc": "accuracy"})
            f1, acc = hasil["test_f1"], hasil["test_acc"]
            tabel_cv[nama_model][varian] = {
                "f1_macro_mean": float(f1.mean()), "f1_macro_std": float(f1.std()),
                "accuracy_mean": float(acc.mean()), "accuracy_std": float(acc.std()),
            }
            n_fitur = len(kol["numerik"]) + len(kol["kategorik"])
            ringkasan.append((nama_model, varian, float(f1.mean()), n_fitur))
            print(f"[CV] {nama_model:20s} {varian:13s} F1-macro={f1.mean():.4f} (+/-{f1.std():.4f})")

    # Pilih F1-macro CV tertinggi; jika sama, pilih fitur paling sedikit
    nama_terbaik, varian_terbaik, f1_cv, _ = max(
        ringkasan, key=lambda r: (round(r[2], 4), -r[3])
    )
    kol = VARIAN_FITUR[varian_terbaik]
    print(f"\nTerpilih: {nama_terbaik} + varian '{varian_terbaik}' (F1-macro CV {f1_cv:.4f})")

    # 4. Latih ulang pada seluruh data train, evaluasi test SATU kali
    pipeline = buat_pipeline(buat_kandidat()[nama_terbaik], kol["numerik"], kol["kategorik"])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)

    kelas = list(pipeline.classes_)
    laporan = classification_report(y_test, y_pred, labels=kelas, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=kelas)
    metrik_test = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(precision_score(y_test, y_pred, average="macro")),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro")),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "roc_auc_ovr_macro": float(roc_auc_score(y_test, proba, multi_class="ovr", average="macro")),
        "per_kelas": {k: laporan[k] for k in kelas},
        "confusion_matrix": cm.tolist(),
        "jumlah_test": int(len(X_test)),
    }

    print("\n=== Evaluasi data TEST (sekali) ===")
    for k in ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr_macro"]:
        print(f"{k:18s}: {metrik_test[k]:.4f}")
    print(classification_report(y_test, y_pred, labels=kelas))
    print("Confusion matrix (baris=aktual, kolom=prediksi):")
    print(pd.DataFrame(cm, index=kelas, columns=kelas))

    # 5. Simpan pipeline + metadata untuk aplikasi
    metadata = {
        "model_terpilih": nama_terbaik,
        "varian_terpilih": varian_terbaik,
        "kelas": kelas,
        "fitur_input": ["island", "sex"] + KOLOM_UKUR,
        "fitur_dipakai": kol["numerik"] + kol["kategorik"],
        "kolom_dibuang": KOLOM_DIBUANG,
        "pulau": sorted(df["island"].dropna().unique().tolist()),
        "nilai_sex": NILAI_SEX,
        "rentang": {
            k: [float(X_train[k].min()), float(X_train[k].median()), float(X_train[k].max())]
            for k in KOLOM_UKUR
        },
        "tabel_cv": tabel_cv,
        "cv_terpilih": tabel_cv[nama_terbaik][varian_terbaik],
        "metrik_test": metrik_test,
        "jumlah_train": int(len(X_train)),
        "seed": SEED,
        "cv": "RepeatedStratifiedKFold 5-fold x 3 ulangan",
        "versi_sklearn": sklearn.__version__,
    }
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, MODEL_PATH)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nModel disimpan ke {MODEL_PATH.relative_to(BASE)}")


if __name__ == "__main__":
    main()
