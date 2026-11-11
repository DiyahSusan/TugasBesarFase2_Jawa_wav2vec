# Kesepakatan Bersama K7 dan K3

## 1. Format Audio
WAV, 16 kHz, mono, 16-bit.

## 2. Pembagian Data
- Pembagian bersifat speaker-independent: penutur test tidak muncul di training maupun validation.
- Split tetap (`split.csv`): 12 penutur training, 4 validation, 4 test.
- Split tidak diubah setelah ada kelompok yang mulai melatih model.
- Data test tidak dipakai untuk memilih konfigurasi. Gunakan validation.

## 3. Normalisasi Teks untuk Skoring (usulan awal, untuk disepakati)
Aturan berikut diterapkan pada referensi dan hasil prediksi sebelum menghitung WER dan CER:
1. Huruf kecil semua.
2. Tanda baca dihapus, kecuali apostrof (jika dipakai sebagai bagian ejaan).
3. Spasi ganda dirapikan.
4. Angka ditulis sebagai kata, atau dibiarkan sebagai angka, sesuai satu pilihan yang disepakati: *(pilih)*.

## 4. Yang Boleh Berbeda
Checkpoint pretrained, hyperparameter, kode pelatihan, variasi eksperimen, dan analisis masing-masing kelompok. Cantumkan nama model, versi, dan sumber di laporan.

## 5. Keterbatasan Data
- Dialek berbeda antar kelompok (K7: Surakarta-Yogyakarta, Jawa Timur; K3: Arekan, Semarangan, Mataraman).
- Dialek Mataraman dan Jawa Timur masing-masing hanya satu penutur.
- Dua penutur K7 (S03 dan S07) memiliki kemampuan bahasa Jawa terbatas menurut metadata.
- Durasi file panjang (hingga ±220 detik), sehingga perlu dipotong sebelum fine-tuning.
- Jumlah penutur terbatas (20), dan test hanya 4 penutur.

## 6. Perubahan dan Privasi
- Perubahan pada `audio/` dan `annotation/` dilakukan lewat persetujuan kedua kelompok.
- Formulir persetujuan penutur tidak disertakan di repositori ini.
- Data hanya dipakai untuk keperluan Tugas Besar IF4071.