# Sistem Penyiraman Otomatis Pakcoy — Pipeline Machine Learning

Repositori ini berisi **Pipeline Training Random Forest (PRD 1)** untuk menghasilkan model klasifikasi penyiraman (`model_rf.h`) yang ditanam ke ESP32.

- Repo Firmware & Firebase (PRD 2 & 3): `pakcoy-iot-firmware`
- Repo Mobile (PRD 4): `pakcoy-iot-mobile`

## Struktur

```text
.
├── requirements.txt
├── common.py                  # Konstanta fitur, rentang sensor, dan grid hyperparameter
├── prepare_data.py            # Gabung log microSD (*.csv) / JSON Firebase + koreksi manual
├── kaggle_adapter.py          # Adapter dataset Kaggle (khusus latihan kode)
├── train_rf.py                # Training 80/20 + 5-fold CV, evaluasi, grafik, ekspor model_rf.h
├── train_rf.ipynb             # Versi notebook untuk Google Colab / Jupyter
├── data/
│   ├── raw/                   # Taruh CSV microSD / ekspor JSON Firebase di sini
│   └── corrections.example.csv
└── tests/
    └── smoke_test.py          # Uji asap pipeline dengan data sintetis sementara
```

## Cara Menjalankan

Instal dependensi Python:
```powershell
pip install -r requirements.txt
```

### 1. Uji Asap (Smoke Test)
Memastikan seluruh skrip berjalan tanpa error menggunakan data sintetis sementara (tidak untuk ditanam ke ESP32):
```powershell
python tests/smoke_test.py
```

### 2. Latihan Kode dengan Dataset Kaggle (Opsional)
```powershell
python kaggle_adapter.py --input data/kaggle/nama_file.csv --soil "Soil Moisture" --temp "Temperature" --hum "Air Humidity" --time "Time" --out data/labeled/kaggle_labeled.csv
python train_rf.py --data data/labeled/kaggle_labeled.csv --out output
```

### 3. Training dengan Data Pot Sendiri (Model Akhir)
1. Salin file log harian `/log/*.csv` dari microSD atau ekspor JSON Firebase ke `data/raw/`.
2. *(Opsional)* Salin `data/corrections.example.csv` menjadi `data/corrections.csv` untuk koreksi label manual.
3. Jalankan pra-proses & pelabelan (`< 60%` KL):
   ```powershell
   python prepare_data.py --raw data/raw --out data/labeled/dataset_labeled.csv
   ```
4. Latih model dan ekspor header C:
   ```powershell
   python train_rf.py --data data/labeled/dataset_labeled.csv --out output
   ```
   *(Tambahkan `--install` jika folder `pakcoy-iot-firmware` sejajar dengan repo ini untuk menyalin otomatis `model_rf.h` dan `test_vectors.h` ke `pakcoy-iot-firmware/firmware/include/`.)*
5. Tersedia juga versi notebook di [train_rf.ipynb](train_rf.ipynb) untuk dijalankan di Google Colab.
