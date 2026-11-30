# 🐧 Klasifikasi Spesies Penguin Antarktika (Studi Kasus 3)

Proyek Ujian Tengah Semester (UTS) mata kuliah **Inteligensi Buatan** untuk mengklasifikasikan tiga spesies penguin Antarktika (**Adelie**, **Chinstrap**, dan **Gentoo**) berdasarkan karakteristik morfologi fisik dan pulau pengamatan menggunakan *Machine Learning Pipeline* dan **Streamlit**.

* **Nama:** Arya Maulana Yusuf
* **NIM:** 23552011383
* **Kelas:** 23 TIF B

---

## 📂 Struktur Repositori

```text
├── app.py                      # Aplikasi web interaktif Streamlit untuk prediksi real-time
├── fitur.py                    # Modul preprocessing dan feature engineering (ColumnTransformer)
├── latih.py                    # Skrip pelatihan, evaluasi, dan penyimpanan model terbaik
├── kasus03_penguins.csv        # Dataset pengukuran morfologi penguin (344 sampel)
├── UTS AI.pdf                  # Laporan singkat analisis dan evaluasi model
├── README.md                   # Dokumentasi proyek
├── models/
│   └── model_penguin.joblib    # Pipeline model terbaik tersimpan (Logistic Regression)
└── notebook/
    └── kasus03_colab.ipynb     # Notebook eksperimen Google Colab
```

---

## ⚙️ Ringkasan *Preprocessing* & Performa Model

1. **Penanganan *Missing Values*:** Nilai kosong pada fitur numerik diisi menggunakan **median**, sedangkan kolom `sex` diisi menggunakan **modus**.
2. ***Feature Engineering*:** Menambahkan fitur rasio paruh (`bill_ratio = bill_length_mm / bill_depth_mm`) dan menghapus kolom `year` karena tidak relevan secara biologis.
3. **Hasil Evaluasi (80% Train / 20% Test — 69 Sampel Uji):**

| Algoritma Model | Accuracy | Macro F1-Score | Keterangan |
| :--- | :---: | :---: | :--- |
| **Logistic Regression** | **100,00%** | **1,0000** | Model terpilih (`model_penguin.joblib`) |
| **Random Forest (n=100)** | 100,00% | 1,0000 | Pembanding |
| **K-Nearest Neighbors (k=5)** | 98,55% | 0,9829 | Pembanding |

---

## 🚀 Cara Menjalankan Secara Lokal

1. **Install library yang dibutuhkan:**
   ```bash
   pip install pandas numpy scikit-learn joblib streamlit
   ```

2. **Latih ulang model (opsional):**
   ```bash
   python latih.py
   ```

3. **Jalankan aplikasi web Streamlit:**
   ```bash
   streamlit run app.py
   ```
