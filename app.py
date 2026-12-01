"""Aplikasi Streamlit Kasus 3: prediksi spesies penguin.

Jalankan:  streamlit run app.py   (setelah python latih.py membuat models/*.joblib)
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import fitur  # noqa: F401  (dibutuhkan agar pipeline tersimpan bisa dimuat)

MODEL_PATH = Path(__file__).resolve().parent / "models" / "penguins_model.joblib"

st.set_page_config(page_title="Prediksi Spesies Penguin", page_icon="🐧", layout="wide")


@st.cache_resource
def muat_model():
    paket = joblib.load(MODEL_PATH)
    return paket["pipeline"], paket["metadata"]


if not MODEL_PATH.exists():
    st.error("File model belum ada. Jalankan `python latih.py` terlebih dahulu.")
    st.stop()

pipeline, meta = muat_model()
rentang = meta["rentang"]

st.title("🐧 Prediksi Spesies Penguin")
st.caption(
    "Memprediksi Adelie, Chinstrap, atau Gentoo dari ciri fisik dan kondisi pengamatan. "
    f"Model: {meta['model_terpilih']} (varian fitur: {meta['varian_terpilih']})"
)

tab_prediksi, tab_evaluasi = st.tabs(["Prediksi", "Evaluasi model"])

# ---------------------------------------------------------------- Prediksi
with tab_prediksi:
    kiri, kanan = st.columns(2)

    with kiri:
        st.subheader("Input data penguin")
        pulau = st.selectbox("Pulau pengamatan", meta["pulau"])
        label_sex = {"Jantan": "male", "Betina": "female", "Tidak diketahui": "unknown"}
        sex = label_sex[st.selectbox("Jenis kelamin", list(label_sex))]

        def angka(label, kunci, langkah):
            lo, med, hi = rentang[kunci]
            return st.number_input(
                label, min_value=0.0, value=float(med), step=langkah,
                help=f"Rentang pada data latih: {lo:.1f} – {hi:.1f}",
            )

        panjang_paruh = angka("Panjang paruh (mm)", "bill_length_mm", 0.1)
        dalam_paruh = angka("Kedalaman paruh (mm)", "bill_depth_mm", 0.1)
        sirip = angka("Panjang sirip (mm)", "flipper_length_mm", 1.0)
        massa = angka("Massa tubuh (g)", "body_mass_g", 25.0)

        prediksi_klik = st.button("Prediksi spesies", type="primary")

    with kanan:
        st.subheader("Hasil prediksi")
        if prediksi_klik:
            if min(panjang_paruh, dalam_paruh, sirip, massa) <= 0:
                st.warning("Semua ukuran harus lebih dari 0.")
            else:
                # Input mentah; feature engineering (rasio paruh, dll.) dilakukan di dalam pipeline
                baris = pd.DataFrame([{
                    "island": pulau,
                    "bill_length_mm": panjang_paruh,
                    "bill_depth_mm": dalam_paruh,
                    "flipper_length_mm": sirip,
                    "body_mass_g": massa,
                    "sex": sex,
                }])
                proba = pipeline.predict_proba(baris)[0]
                kelas = list(pipeline.classes_)
                terbaik = kelas[int(proba.argmax())]

                st.success(f"Spesies diprediksi: **{terbaik}** ({proba.max():.1%})")
                st.bar_chart(pd.DataFrame({"Probabilitas": proba}, index=kelas))
                st.dataframe(
                    pd.DataFrame({"Spesies": kelas, "Probabilitas": [f"{p:.2%}" for p in proba]}),
                    hide_index=True,
                )

                # Peringatan jika input di luar rentang data latih
                luar = [
                    k for k, v in {
                        "bill_length_mm": panjang_paruh, "bill_depth_mm": dalam_paruh,
                        "flipper_length_mm": sirip, "body_mass_g": massa,
                    }.items() if not (rentang[k][0] <= v <= rentang[k][2])
                ]
                if luar:
                    st.warning("Nilai di luar rentang data latih (" + ", ".join(luar) +
                               "); prediksi kurang dapat diandalkan.")
        else:
            st.info("Isi data di sebelah kiri lalu klik **Prediksi spesies**.")

# ---------------------------------------------------------------- Evaluasi
with tab_evaluasi:
    mt = meta["metrik_test"]
    st.subheader("Metrik pada data uji")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{mt['accuracy']:.3f}")
    c2.metric("Precision macro", f"{mt['precision_macro']:.3f}")
    c3.metric("Recall macro", f"{mt['recall_macro']:.3f}")
    c4.metric("F1-macro", f"{mt['f1_macro']:.3f}")
    c5.metric("ROC-AUC (OvR)", f"{mt['roc_auc_ovr_macro']:.3f}")
    st.caption(f"Jumlah data uji: {mt['jumlah_test']}")

    st.markdown("**Precision / recall / F1 per spesies**")
    per_kelas = pd.DataFrame(mt["per_kelas"]).T[["precision", "recall", "f1-score", "support"]]
    st.dataframe(per_kelas.round(3))

    st.markdown("**Confusion matrix** (baris = aktual, kolom = prediksi)")
    st.dataframe(pd.DataFrame(mt["confusion_matrix"], index=meta["kelas"], columns=meta["kelas"]))

    st.markdown("**F1-macro cross-validation (data latih): algoritma x varian fitur**")
    cv = pd.DataFrame(
        {m: {v: d["f1_macro_mean"] for v, d in vv.items()} for m, vv in meta["tabel_cv"].items()}
    ).T.round(4)
    st.dataframe(cv)

    st.caption(
        "F1-macro dipakai sebagai metrik utama karena ada tiga kelas dengan jumlah tidak sama "
        "(Chinstrap paling sedikit); F1-macro memberi bobot sama pada setiap spesies."
    )
