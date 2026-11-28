# Hasil Evaluasi dan Analisis Kesalahan (Anggota 5)

Dokumen ini berisi angka resmi WER/CER pada split test, analisis kesalahan, dan cara menjalankan evaluasi. Semua angka dihitung dengan `evaluation/evaluate.py` dari CSV prediksi di `results/predictions/`. Tabel lengkap tiap run ada di `results/evaluation/<run>/` dan rekapnya di `results/comparison/test_final.csv`.

| Bagian | Status |
|---|---|
| Zero-shot pada test (greedy dan beam + trigram) | Selesai |
| Model final `C_idnlp_lr1e-4_reg_ep50` pada test, greedy | Selesai (laptop, CPU) |
| Model final pada test, beam + trigram | Selesai (Colab, karena butuh `kenlm`) |

## 1. Cara menghitung

- **Normalisasi skoring** mengikuti `KESEPAKATAN.md` bagian 3 (sama dengan versi repo korpus bersama K3–K7 per 18 November 2026): huruf kecil, tanda hubung jadi spasi, tanda baca lain dihapus kecuali apostrof, angka ditulis sebagai kata bahasa Jawa (`22` → `rolikur`), dan spasi dirapikan. Aturan ini diterapkan sama persis pada referensi dan prediksi. Referensi diambil dari `transcript_norm`; setelah normalisasi, `transcript_raw` dan `transcript_norm` identik untuk semua 1.506 segmen (dicek di `tests/test_evaluation.py`).
- **Metrik** mengikuti `KESEPAKATAN.md` bagian 4: WER = (S + D + I) / N dan CER dengan spasi dihitung sebagai karakter, keduanya corpus-level (total error dibagi total token referensi seluruh split). Alignment memakai Levenshtein dengan bobot 1, sesuai contoh slide kuliah (*portable phone upstairs* → WER 50%). Setiap run dicek ulang dengan `jiwer` 4.0.0 dan hasilnya selalu sama.
- **Dibanding angka cepat `predict.py`**, hasil pada test sama persis. Pada validation, angka resmi 0,01 poin lebih tinggi karena satu segmen memuat `L2` yang di sini ditulis menjadi `l loro`.

## 2. Hasil pada test (374 segmen, 4 penutur, 41,1 menit, 5.256 kata)

| Model | Dekoding | WER | CER | S | D | I |
|---|---|---:|---:|---:|---:|---:|
| Zero-shot `indonesian-nlp/wav2vec2-indonesian-javanese-sundanese` | greedy | 54,57% | 19,34% | 2.309 | 431 | 128 |
| Zero-shot | beam + trigram train (α=0,5; β=2,0) | 44,67% | 17,40% | 1.745 | 451 | 152 |
| Model final `C_idnlp_lr1e-4_reg_ep50` | greedy | 38,49% | 13,21% | 1.602 | 292 | 129 |
| **Model final** | **beam + trigram train (α=0,25; β=−0,5)** | **32,63%** | **12,77%** | 1.298 | 285 | 132 |

WER per penutur dan kelompok:

| Subset | Zero-shot greedy | Zero-shot beam + trigram | Model final greedy | Model final beam + trigram |
|---|---:|---:|---:|---:|
| K3_S01 (Arekan) | 62,98% | 52,07% | 42,76% | 34,95% |
| K3_S06 (Mataraman, dialek tidak ada di train) | 64,70% | 53,62% | 46,79% | 40,06% |
| K7_S01 (Surakarta-Yogyakarta) | 33,51% | 27,34% | 22,16% | 19,23% |
| K7_S02 (Surakarta-Yogyakarta) | 57,64% | 46,30% | 42,99% | 37,18% |
| K3 | 63,64% | 52,67% | 44,31% | 36,91% |
| K7 | 46,24% | 37,35% | 33,15% | 28,70% |

- **Hasil terbaik: model final + beam + trigram, WER 32,63% dan CER 12,77%.** Dibanding zero-shot greedy, WER turun 21,9 poin.
- Fine-tuning menurunkan WER greedy sebesar 16,1 poin (54,57% → 38,49%) dan CER sebesar 6,1 poin. Model final dengan greedy saja sudah lebih baik daripada model zero-shot yang memakai LM.
- LM trigram menurunkan WER model final 5,9 poin lagi (38,49% → 32,63%), tetapi CER hanya turun 0,4 poin. LM terutama memperbaiki pilihan kata (substitusi turun dari 1.602 menjadi 1.298), bukan pengenalan huruf.
- Angka test hampir sama dengan validation (greedy 38,42%, beam + trigram 33,82%), sehingga hasilnya berlaku juga untuk penutur yang tidak pernah dilihat saat training maupun saat memilih model.
- Checkpoint diambil dari Drive Anggota 4. Sebelum dipakai, prediksi validation dicocokkan dengan `results/predictions/C_idnlp_lr1e-4_reg_ep50_val_greedy.csv`: 20 dari 20 identik di CPU dan 99,6% identik di GPU Colab (1 dari 280 ujaran beda karena perbedaan hitungan GPU). Prediksi test greedy dibuat di laptop (CPU); prediksi beam + trigram dibuat di Colab (GPU T4) lalu dievaluasi ulang di laptop dengan hasil yang sama persis.
- Pembanding pada validation (CSV Anggota 4): model final 38,42% / 13,21% (greedy) dan 33,82% / 12,75% (beam + trigram). Pengaturan dekoding dikunci dari validation (`docs/hasil_training.md` bagian 1) dan tidak diubah setelah melihat test.

## 3. Contoh hasil pengenalan

Contoh median tiap penutur dari model terbaik (model final, beam + trigram). Contoh terbaik, median, dan terburuk tiap penutur ditandai di kolom `example` pada `utterances.csv` tiap run.

| Ujaran | Referensi | Prediksi | WER | CER |
|---|---|---|---:|---:|
| K7_S01_T01_..._011450_016760 | nek wes aku mangan biasane antara mangan endhog roti apa sega | nek wis aku mangan biasane antara mangan endhog roti apa seko | 18,18% | 4,92% |
| K3_S01_T03_..._031330_035380 | masia lek mbalek nang surabaya ya tetep ae rasane | masia lek bali nang surabaya tetep rasane | 33,33% | 18,37% |
| K3_S06_T04_..._007770_011660 | dolan nonggo dolan kambek tangga sing sebaya lah | dolan tangga dolan ambek tangga sing sebaye lah | 37,50% | 10,42% |
| K7_S02_T02_..._024320_032110 | kadhang ana rasa seru tersendiri ngono nek menang bareng tapi nek kalah dadi bahan guyonan wae | kadhang ana rasa senderi ngono nang bareng nagih nek kalah ya dadi bahan guyonan wae | 37,50% | 22,34% |

## 4. Analisis kesalahan (model final, test)

Poin 1–6 memakai keluaran greedy (pengaruh model akustik saja), poin 7 membahas pengaruh LM. Test hanya berisi 4 penutur, dan tiap dialek diwakili 1–2 penutur. Karena itu efek dialek tidak bisa dipisahkan dari efek penutur.

1. **Substitusi mendominasi.** Sebanyak 1.602 dari 2.023 error kata (79%) adalah substitusi. Separuhnya (50,7%) mirip bunyi (kemiripan huruf ≥ 0,6), 4,8% hanya variasi ejaan, dan 44,4% kata yang berbeda. Contohnya `ning` → `ing` (14 kali), `lek` → `lak` (9), `kuwi` → `kui` (8), `bisa` → `isa` (7), dan `kadhang` → `kadang` (7). Kebanyakan adalah bentuk lisan panjang/pendek dan variasi ejaan dialek: model mendengar kata yang benar, tetapi menuliskan bentuk lain.
2. **Kata yang sering salah** (`word_errors.csv`): `ngono` (42 dari 131, sering menjadi `ana`), `ya`, `ee`, `wis`, `kuwi`, `gak`, `lah`, dan `nde` (16 dari 19 ditulis `ndek`).
3. **Kata jarang dan OOV.** Sebanyak 825 token (15,7%) tidak pernah muncul di transkrip train. Error token OOV 65,0%, sedangkan token yang ada di train 30,6%, dan kata yang muncul ≥ 10 kali di train hanya 24,5%.
4. **Bahasa lisan vs bentuk penulisan.** Filler (`ee`, `e`, `ehm`, `eh`, `hmm`) muncul 35 kali dan tidak ada yang dikenali dengan benar; `ee` dihapus model 19 dari 27 kali. Kontribusinya sekitar 0,7 poin WER. Ada juga 15 kasus penggabungan dan 7 kasus pemisahan kata, misalnya `ya aku` → `yaaku`, `ya wis` → `yawis`, dan `sakliyane` → `sak liyane`. Setiap kasus dihitung 2 error walaupun hurufnya benar, karena penulisan frasa dan klitik di anotasi belum seragam.
5. **Penutur dan dialek.** WER antarpenutur berkisar 22,16% (K7_S01) sampai 46,79% (K3_S06), selisih 25 poin (zero-shot: 31 poin). Penutur Mataraman, satu-satunya dialek yang tidak ada di train, tetap paling buruk: 46,79%, sedangkan gabungan 3 penutur lain 36,62%. K7 (33,15%) lebih mudah dikenali daripada K3 (44,31%).
6. **Kualitas rekaman dan kecepatan bicara.** Hampir semua segmen test berlabel `Good` (367 dari 374), jadi pengaruh kualitas tidak bisa diukur dari test. Pada validation, segmen `Acceptable` memiliki WER 40,5% dibanding `Good` 36,2%, dan segmen dengan catatan clipping 42,4% dibanding 38,1%. Pada test, ujaran cepat (2,5–3,5 kata/detik) memiliki WER 43,1%, ujaran sedang 37,5%, dan ujaran lambat 28,9% (10 ujaran). Semua selisih ini kecil dan bercampur dengan efek penutur, jadi cukup dilaporkan sebagai indikasi.
7. **Pengaruh LM trigram.** LM memperbaiki kata yang dikenal: error token yang ada di train turun dari 30,6% menjadi 22,5%, substitusi mirip bunyi turun dari 813 menjadi 582, dan penggabungan kata turun dari 15 menjadi 8 kasus. Sebaliknya, error token OOV naik dari 65,0% menjadi 71,0%, karena LM hanya mengenal kata di transkrip train sehingga cenderung mengganti kata baru dengan kata yang sudah dikenal. Pola yang sama terlihat di validation (59,9% → 65,4%). Filler tetap hampir selalu salah (1 dari 35 benar). Penutur Mataraman tetap paling buruk (40,06%, dibanding gabungan 3 penutur lain 30,96%).

## 5. Isi folder hasil

`results/evaluation/<run>/` berisi 4 CSV:

- `per_factor.csv`: WER/CER total (baris `total`) dan per penutur, kelompok, dialek, dialek ada/tidak di train, gender, kualitas rekaman, lingkungan, catatan clipping, dan kecepatan bicara.
- `utterances.csv`: referensi, prediksi, dan WER/CER per ujaran, dengan kolom `example` untuk contoh terbaik, median, dan terburuk per penutur.
- `word_errors.csv`: jumlah kemunculan dan error per kata referensi, frekuensinya di train (kata jarang/OOV), dan penanda filler.
- `error_pairs.csv`: pasangan substitusi (variasi ejaan, mirip bunyi, berbeda) dan kasus penggabungan/pemisahan kata.

## 6. Cara menjalankan

Semua perintah dijalankan dari root repo.

```bash
# Evaluasi CSV prediksi -> results/evaluation/<nama file>/
python -m evaluation.evaluate --predictions results/predictions/C_idnlp_lr1e-4_reg_ep50_test_greedy.csv

# Pipeline end-to-end: manifest -> audio -> model -> dekoding -> CSV prediksi -> evaluasi (greedy, bisa di Windows/CPU)
python -m pipeline.asr_pipeline --checkpoint <folder model> --name C_idnlp_lr1e-4_reg_ep50 --split test

# Beam + trigram train (butuh kenlm: WSL/Linux/Colab)
python -m pipeline.asr_pipeline --checkpoint <folder model> --name C_idnlp_lr1e-4_reg_ep50 --split test --decoder beam --lm lm/train_3gram.bin --unigrams lm/train_3gram.unigrams.txt --alpha 0.25 --beta -0.5

# Rekap beberapa run
python -m evaluation.compare_experiments results/evaluation/baseline_test_greedy results/evaluation/baseline_test_beam_train3gram results/evaluation/C_idnlp_lr1e-4_reg_ep50_test_greedy results/evaluation/C_idnlp_lr1e-4_reg_ep50_test_beam_train3gram --output results/comparison/test_final.csv

# Pengujian
python -m pytest -q tests/test_evaluation.py tests/test_pipeline.py
```

Pipeline berhenti jika ada penutur yang muncul di lebih dari satu split. Untuk beam + LM di Colab:

1. Di File Explorer, pilih semua isi folder repo kecuali `checkpoints` (folder `.git` tersembunyi sehingga tidak ikut), klik kanan → *Compress to ZIP file*, beri nama `TugasBesarFase2_Jawa_wav2vec.zip`, lalu unggah ke `My Drive/Tubes 2 Speech/`.
2. Tambahkan shortcut folder `Fase02_Training` dari Anggota 4 ke folder `My Drive/Tubes 2 Speech/`.
3. Unggah `notebooks/beam_lm_evaluation.ipynb` ke folder yang sama, buka dengan Google Colaboratory, pilih runtime GPU (T4 gratis cukup), lalu jalankan semua sel. Di Python 3.13, sel instalasi membangun ulang `kenlm` dari kode sumbernya secara otomatis.
4. Salin isi `My Drive/Tubes 2 Speech/hasil_evaluasi_anggota5/results/` ke folder `results/` di repo.

## 7. Perbandingan dengan K7

Informasi dari K7 (lisan, `docs/hasil_training.md` bagian 7): XLS-R-1B pada test, WER ±39% dan CER ±16%, kemungkinan dengan beam + LM. Angka kita dengan beam + LM (32,63% / 12,77%) lebih rendah, tetapi perbandingan yang adil butuh metode dekoding yang sama. Data yang masih perlu diminta dari K7: WER/CER greedy test dan detail LM mereka (sumber teks, orde n-gram, α/β).

## 8. Catatan untuk kelompok

- README bagian 2 dan 5.6 menyebut `scripts/validation/check_full_pipeline.py`, tetapi file tersebut tidak ada di repo.
- Satu segmen validation masih memuat angka `L2` (`kaya l2 sing ngurusi devops`), yang dinilai sebagai `l loro`.
- `data/metadata.csv` (sama di repo ini dan repo korpus bersama) masih memuat `duration_s` lama untuk 7 file K7; tiga di antaranya selisih ±10 detik dari durasi WAV (`S03_T04_004`, `S03_T04_005`, `S09_T07_001`). Akibatnya `utils/validate_dataset.py` memberi 7 peringatan `TIMESTAMP_OVERRUN` yang sebenarnya aman. Manifest tidak terpengaruh.
