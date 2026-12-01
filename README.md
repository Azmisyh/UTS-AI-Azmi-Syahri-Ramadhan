# UTS Intelegensi Buatan — Kasus 3: Klasifikasi Spesies Penguin

Universitas Teknologi Bandung · Teknik Informatika · TIF RP 23B
Dosen pengampu: Muhammad Ikhwan Fathulloh, S.Kom.
NIM 23552011068 → jumlah digit 33 → 33 mod 10 = 3 → **Kasus 3** (`kasus03_penguins.csv`, target `species`).

Proyek ini memprediksi spesies penguin (Adelie, Chinstrap, Gentoo) dari pulau pengamatan, jenis kelamin, dan ukuran fisik (panjang/kedalaman paruh, panjang sirip, massa tubuh).

## Struktur folder

```
.
├── app.py                      # aplikasi Streamlit
├── fitur.py                    # pembersihan data dan feature engineering
├── latih.py                    # pelatihan, evaluasi, dan penyimpanan model
├── requirements.txt
├── dataset/
│   └── kasus03_penguins.csv
├── models/
│   ├── penguins_model.joblib   # pipeline lengkap + metadata
│   └── metadata.json           # salinan metadata yang mudah dibaca
├── notebook/
│   └── kasus03_penguins_colab.ipynb
└── hasil_uts_penguins.zip      # arsip hasil pengerjaan
```

## Cara menjalankan (lokal)

```bash
pip install -r requirements.txt
python latih.py            # melatih model dan membuat ulang folder models/
streamlit run app.py       # membuka aplikasi di browser
```

## Cara menjalankan (Google Colab)

Buka `notebook/kasus03_penguins_colab.ipynb` di Google Colab (File → Open notebook → GitHub, atau unggah manual), lalu jalankan semua sel dari atas. Sel terakhir menjalankan aplikasi Streamlit lewat tautan publik sementara.

## Ringkasan metode

- **Pembersihan:** 2 baris yang semua ukurannya kosong dibuang (344 → 342 baris); `sex` kosong diisi `unknown`; nilai numerik kosong diimputasi median di dalam pipeline.
- **Feature engineering:** fitur baru `bill_ratio` = `bill_length_mm` / `bill_depth_mm`; kolom `year` dibuang karena hanya penanda waktu pencatatan.
- **Split:** 80:20 stratified (273 latih, 69 uji) **sebelum** imputasi, scaling, dan encoding.
- **Model:** Logistic Regression, Random Forest, dan KNN dalam pipeline scikit-learn, dibandingkan pada tiga varian fitur (`asli`, `tambah`, `tambah_buang`) dengan Repeated Stratified 5-Fold CV (3 ulangan) di data latih.
- **Terpilih:** Random Forest dengan varian `tambah` (F1 macro CV 0.9926 ± 0.0105).
- **Evaluasi data uji (satu kali):** accuracy 1.0000, precision macro 1.0000, recall macro 1.0000, F1 macro 1.0000, ROC-AUC OVR macro 1.0000.

Catatan: data uji hanya 69 sampel, jadi hasil uji sebaiknya dibaca bersama hasil cross validation.
