# Kesepakatan Bersama K7 dan K3

## 1. Format Audio
WAV, 16 kHz, mono, 16-bit.

## 2. Pembagian Data
- Pembagian bersifat speaker-independent: penutur test tidak muncul di training maupun validation.
- Split tetap (`split.csv`): 12 penutur training, 4 validation, 4 test.
- Split tidak diubah setelah ada kelompok yang mulai melatih model.
- Data test tidak dipakai untuk memilih konfigurasi. Gunakan validation.
- Unit data adalah segmen per utterance, dipotong sesuai `start` dan `end` di annotation.
- Hasil utama memakai split tetap. Jika ada kelompok yang memakai 5-fold, fold 1 sama dengan split tetap dan pembagian fold disimpan di repositori ini.

## 3. Normalisasi Teks untuk Skoring
Aturan berikut diterapkan pada referensi dan hasil prediksi sebelum menghitung WER dan CER:
1. Huruf kecil semua.
2. Tanda hubung diganti spasi (misalnya `kanca-kanca` menjadi `kanca kanca`), karena K7 umumnya menulis kata ulang dengan tanda hubung sedangkan K3 umumnya dengan spasi.
3. Tanda baca lain dihapus, kecuali apostrof (jika dipakai sebagai bagian ejaan).
4. Angka ditulis sebagai kata.
5. Spasi ganda dirapikan.

Normalisasi ini hanya diterapkan saat skoring. File di `annotation/` tidak diubah.

## 4. Metrik Evaluasi
- WER dan CER dihitung dengan `jiwer` secara corpus-level: total kesalahan seluruh test set dibagi total kata (WER) atau total karakter (CER) referensi, bukan rata-rata per utterance.
- Spasi ikut dihitung sebagai karakter pada CER.
- Setiap kelompok mengimplementasikan normalisasi dan perhitungan metrik di repositorinya masing-masing sesuai aturan di atas.

## 5. Yang Boleh Berbeda
Checkpoint pretrained, hyperparameter, kode pelatihan, variasi eksperimen, dan analisis masing-masing kelompok. Cantumkan nama model, versi, dan sumber di laporan.

## 6. Keterbatasan Data
- Dialek berbeda antar kelompok (K7: Surakarta-Yogyakarta, Jawa Timur; K3: Arekan, Semarangan, Mataraman).
- Dialek Mataraman dan Jawa Timur masing-masing hanya satu penutur.
- Dua penutur K7 (S03 dan S07) memiliki kemampuan bahasa Jawa terbatas menurut metadata.
- Durasi file panjang (hingga ±220 detik), sehingga perlu dipotong sebelum fine-tuning.
- Jumlah penutur terbatas (20), dan test hanya 4 penutur.

## 7. Perubahan dan Privasi
- Perubahan pada `audio/` dan `annotation/` dilakukan lewat persetujuan kedua kelompok.
- Formulir persetujuan penutur tidak disertakan di repositori ini.
- Data hanya dipakai untuk keperluan Tugas Besar IF4071.
