# UTS Intelegensi Buatan: Klasifikasi Spesies Penguin (Kasus 3)
 
| | |
|---|---|
| **Nama** | Azmi Syahri Ramadhan |
| **NIM** | 23552011068 |
| **Kelas** | TIF RP 23B |
| **Mata kuliah** | Intelegensi Buatan |
| **Dosen pengampu** | Muhammad Ikhwan Fathulloh, S.Kom. |
 
## Penentuan Kasus
 
Kasus ditentukan dari jumlah digit NIM: 2+3+5+5+2+0+1+1+0+6+8 = 33, lalu 33 mod 10 = 3, sehingga kasus yang dikerjakan adalah **Kasus 3** (klasifikasi spesies penguin, file `kasus03_penguins.csv`, target `species`).
 
## Dataset
 
- 344 pengamatan penguin dari tiga pulau di Antarktika (Biscoe, Dream, Torgersen).
- Fitur: `island`, `bill_length_mm`, `bill_depth_mm`, `flipper_length_mm`, `body_mass_g`, `sex`, `year`.
- Target `species` memiliki tiga kelas: Adelie (152), Gentoo (124), dan Chinstrap (68). Kelas tidak seimbang, sehingga F1 macro dipakai sebagai metrik utama.
- Nilai kosong: 2 baris kosong pada semua ukuran fisik dan `sex` (dibuang, data menjadi 342 baris) dan 9 baris dengan `sex` kosong (diisi `unknown`). Tidak ada duplikat maupun pencilan.
## Pendekatan
 
1. **Pembersihan:** baris yang seluruh ukurannya kosong dibuang; `sex` kosong diisi `unknown`.
2. **Pembagian data:** 80:20 *stratified* (273 data latih, 69 data uji) **sebelum** imputasi, *scaling*, dan *encoding*, sehingga semua statistik *preprocessing* hanya dihitung dari data latih.
3. **Feature engineering:** fitur rasio `bill_ratio` = `bill_length_mm` / `bill_depth_mm`; kolom `year` dibuang karena hanya penanda waktu pencatatan.
4. **Tiga varian fitur:** `asli` (empat ukuran, `island`, `sex`), `tambah` (asli + `bill_ratio`), dan `tambah_buang` (tambah tanpa `island`).
5. **Algoritma yang dibandingkan:** Logistic Regression, Random Forest, dan KNN. Semuanya dalam *pipeline* scikit-learn (pembuatan fitur, imputasi median, `StandardScaler`, `OneHotEncoder`, model).
6. **Pemilihan model:** *Repeated Stratified 5-Fold Cross Validation* (3 ulangan) pada data latih dengan F1 macro. Jika skor sama, dipilih varian dengan fitur paling sedikit.
### F1 macro cross validation (data latih)
 
| Algoritma | asli | tambah | tambah_buang |
|---|---|---|---|
| Logistic Regression | 0,9880 | 0,9924 | 0,9893 |
| Random Forest | 0,9853 | **0,9926** | 0,9778 |
| KNN | 0,9837 | 0,9867 | 0,9848 |
 
## Model Terbaik
 
**Random Forest** dengan varian fitur **tambah** (F1 macro CV 0,9926 ± 0,0105). Skornya hampir sama dengan Logistic Regression pada varian yang sama; selisihnya jauh lebih kecil daripada simpangan baku, sehingga keduanya praktis setara.
 
## Hasil Pada Data Uji (69 sampel, dievaluasi satu kali)
 
| Metrik | Nilai |
|---|---|
| Accuracy | 100,00% |
| Precision macro | 100,00% |
| Recall macro | 100,00% |
| F1 macro | 100,00% |
| ROC-AUC (OvR, macro) | 100,00% |
 
| Spesies | Precision | Recall | F1 | Jumlah |
|---|---|---|---|---|
| Adelie | 1.00 | 1.00 | 1.00 | 30 |
| Chinstrap | 1.00 | 1.00 | 1.00 | 14 |
| Gentoo | 1.00 | 1.00 | 1.00 | 25 |
 
Seluruh data uji terklasifikasi benar. Karena data uji hanya 69 sampel, hasil ini sebaiknya dibaca bersama hasil cross validation.
 
## Aplikasi Streamlit
 
`app.py` memuat pipeline dari `models/penguins_model.joblib`. Pengguna mengisi pulau, jenis kelamin, dan empat ukuran fisik (nilai mentah), lalu aplikasi menampilkan spesies hasil prediksi beserta probabilitas tiap kelas dalam grafik dan tabel, serta peringatan jika input di luar rentang data latih. Tab terpisah menampilkan metrik evaluasi, *confusion matrix*, dan perbandingan hasil cross validation.
 
## Struktur File
 
| File / folder | Keterangan |
|---|---|
| `fitur.py` | Pembersihan data dan feature engineering |
| `latih.py` | Pelatihan, perbandingan model, evaluasi, dan penyimpanan model |
| `app.py` | Aplikasi Streamlit |
| `models/penguins_model.joblib` | Pipeline lengkap beserta metadata |
| `models/metadata.json` | Salinan metadata yang mudah dibaca |
| `dataset/kasus03_penguins.csv` | Dataset |
| `notebook/kasus03_penguins_colab.ipynb` | Notebook Google Colab (training dan aplikasi) |
| `Laporan_UTS_Intelegensi_Buatan_23552011068.pdf` | Laporan |
| `hasil_uts_penguins.zip` | Arsip hasil pengerjaan |
| `requirements.txt` | Daftar library |
 
## Cara Menjalankan
 
```bash
pip install -r requirements.txt
python latih.py            # melatih model dan membuat ulang folder models/
streamlit run app.py       # membuka aplikasi di browser
```
 
Untuk Google Colab, buka `notebook/kasus03_penguins_colab.ipynb` lalu jalankan semua sel dari atas; sel terakhir menjalankan aplikasi Streamlit lewat tautan publik sementara.
 
