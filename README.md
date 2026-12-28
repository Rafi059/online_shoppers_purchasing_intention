# UAS Data Mining — Segmentasi Pengunjung E-Commerce

## Dataset
Online Shoppers Purchasing Intention Dataset, 12.330 baris dan 18 kolom. File CSV disertakan.

## Tujuan
Mengelompokkan sesi pengunjung berdasarkan aktivitas penjelajahan untuk membantu memahami segmen perilaku.

## Fitur model
Numerik: Administrative, Administrative_Duration, Informational, Informational_Duration, ProductRelated, ProductRelated_Duration, BounceRates, ExitRates, PageValues, SpecialDay.
Kategorikal: Month, OperatingSystems, Browser, Region, TrafficType, VisitorType, Weekend.
`Revenue` tidak digunakan sebagai fitur clustering.

## Algoritma dan evaluasi
Membandingkan K-Means dan Agglomerative Clustering (Ward), K=2–6, dengan Silhouette Score pada sampel tetap 3.000 baris (`random_state=42`). Model final saat paket ini dibuat: K-Means, K=3. Skor terbaik pada evaluasi sampel: 0.2981. Lihat `perbandingan_model.csv` untuk semua skor.

## Menjalankan aplikasi
1. Buat repository GitHub publik dan unggah seluruh file dalam folder ini.
2. Di Streamlit Community Cloud pilih repository, branch `main`, dan main file `app.py`.
3. Deploy.

Lokal:
```bash
pip install -r requirements.txt
streamlit run app.py
```

## File
- `UAS_Segmentasi_Online_Shoppers.ipynb`: notebook analisis lengkap.
- `online_shoppers_intention.csv`: dataset.
- `model_segmentasi.joblib`: pipeline preprocessing dan K-Means yang dilatih pada seluruh data.
- `perbandingan_model.csv`: hasil perbandingan model.
- `app.py`: aplikasi Streamlit dengan EDA dan segmentasi.
