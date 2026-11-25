# Penyesuaian Ejaan Transkrip K3

Folder ini berisi tabel untuk menyesuaikan ejaan transkrip K3 dengan konvensi K7 (ejaan baku bahasa Jawa), misalnya `koyo → kaya`, `opo → apa`, `dewe → dhewe`.

`annotation/` **tidak diubah** dan tetap berisi transkrip asli Fase 1 (ditulis sesuai pelafalan). Penyesuaian hanya diterapkan saat membuat manifest untuk training dan evaluasi.

## File

| File | Keterangan |
|---|---|
| `k3_spelling_candidates.csv` | Daftar kandidat hasil `utils/spelling_candidates.py`. Jangan diedit langsung; buat ulang dengan script jika anotasi berubah. |
| `k3_spelling_map.csv` | Salinan kandidat yang sudah direview. File inilah yang dipakai saat membuat manifest. |

## Cara review

1. Salin `k3_spelling_candidates.csv` menjadi `k3_spelling_map.csv`, lalu buka di Google Sheets atau Excel.
2. Untuk setiap baris, isi kolom `keputusan`:
   - `ya`: ganti `kata_k3` dengan `usulan` di seluruh transkrip K3.
   - `tidak`: biarkan seperti aslinya.
   - `ganti:<kata>`: ganti dengan kata lain, misalnya `ganti:kaya` untuk `koyok`.
3. Isi `catatan_reviewer` jika keputusan perlu alasan, terutama untuk kata yang ragu.
4. Simpan kembali sebagai CSV (UTF-8) dengan nama `k3_spelling_map.csv`.

Pemetaan berlaku untuk **setiap kemunculan** kata tersebut. Jika sebuah kata punya arti berbeda tergantung konteks (misalnya `kono`), pilih `tidak` dan tulis alasannya di catatan.

## Arti kolom

| Kolom | Arti |
|---|---|
| `kata_k3` | Kata seperti tertulis di transkrip K3 (setelah normalisasi huruf kecil). |
| `usulan` | Ejaan yang diusulkan. Kosong untuk sumber `lainnya`. |
| `sumber` | `k7`: varian ejaan ini dipakai di K7 (paling meyakinkan). `aturan`: kata berakhiran *o* terbuka tanpa bukti dari K7 (banyak yang tidak perlu diubah, mis. `bakso`, `halo`). `lainnya`: kata ber-*o* yang sering di K3 tetapi jarang di K7, tanpa usulan. |
| `frek_k3` | Jumlah kemunculan kata di K3. Urutkan prioritas review dari sini. |
| `frek_k7_usulan` | Jumlah kemunculan `usulan` di K7. |
| `frek_k7_kata_k3` | Jumlah kemunculan `kata_k3` di K7. Jika lebih besar dari `frek_k7_usulan`, K7 sendiri juga memakai bentuk K3. |
| `contoh_k3`, `lokasi_contoh` | Satu contoh kalimat dan lokasinya (`nama_file#nomor_segmen`). |
| `catatan_awal` | Peringatan otomatis, misalnya pasangan yang kemungkinan beda arti (`onok`/`anak`, `loro`/`lara`). |

## Penerapan

`utils/build_manifest.py` membaca `k3_spelling_map.csv` secara default dan menerapkannya ke `transcript_norm` baris K3 saja:

```bash
python utils/build_manifest.py                    # ejaan disesuaikan (manifest resmi)
python utils/build_manifest.py --no-spelling-map  # ejaan K3 asli, untuk perbandingan
```

Kata pengganti ikut dinormalisasi (huruf kecil, tanpa tanda baca). Script berhenti dengan pesan error jika ada keputusan yang tidak dikenal atau kata pengganti yang juga dipetakan lagi, karena pemetaan hanya diterapkan satu kali. Setelah tabel diubah, buat ulang manifest lalu cek apakah vocab processor berubah.

## Di luar cakupan tabel ini

Pemenggalan kata (`sak ben` vs `saben`) belum ditangani karena pemetaannya per kata tunggal.
