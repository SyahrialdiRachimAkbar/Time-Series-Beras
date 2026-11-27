# Harga Beras Medium I di Bandar Lampung

Dasbor eksplorasi hasil studi harga eceran di pasar tradisional Kota Bandar Lampung periode 2018–2025. Aplikasi membaca hasil penelitian yang sudah dihitung dan menyajikan simulasi dari 31 Desember 2025.

## Jalankan lokal

Jalankan dari akar repositori atau akar paket rilis. Gunakan Python 3.12 untuk target Community Cloud.

```sh
python -m pip install -r dashboard/requirements.txt
python -B dashboard/smoke_test.py
python -m streamlit run dashboard/streamlit_app.py
```

## Deploy ke Streamlit Community Cloud

Ekstrak paket rilis ke akar repositori GitHub yang akan digunakan untuk publikasi. Di Community Cloud, pilih repositori dan cabang tersebut, masukkan `dashboard/streamlit_app.py` sebagai **Main file path**, dan pilih Python 3.12 pada pengaturan lanjutan. Dependensi berada di folder yang sama dengan file utama.

Setelah aplikasi berjalan, buka Ringkasan, Riwayat harga, Evaluasi model, dan Simulasi ramalan. Coba unduhan PDF dan CSV, lalu periksa MAE uji 20 langkah sebesar Rp129,75/kg serta rentang prediksi 95% pada langkah ke-20 sebesar Rp14.650–Rp15.950/kg.
