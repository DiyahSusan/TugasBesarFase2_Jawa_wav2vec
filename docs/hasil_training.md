# Hasil training dan analisis (Anggota 4)

Dokumen ini merangkum eksperimen fine-tuning, hasilnya, dan analisis kesalahannya. Tujuannya sebagai bahan evaluasi test (Anggota 5) dan laporan akhir. Cara menjalankan training ada di `training/train.py` dan `training/config.yaml`.

Status per 26 November 2026: semua run training selesai, termasuk run final `C_ft_lr3e-4_reg_ep50`. Val WER 46,10% dan CER 15,60% dengan greedy; 40,76% dan 14,75% dengan beam + trigram train (α=0,75; β=2,0). Semua angka di dokumen ini berasal dari split **validation**. Test belum disentuh.

## 1. Ringkasan untuk evaluasi test

- **Model yang dievaluasi:** `C_ft_lr3e-4_reg_ep50` (checkpoint epoch 48). Jika eksperimen tambahan di bagian 9 jadi dijalankan, pilihan final ditentukan ulang berdasarkan validation sebelum test dievaluasi.
- **Lokasi:** folder Google Drive `Fase02_Training/<nama_run>/` (minta akses ke Anggota 4). Ringkasan semua run ada di `Fase02_Training/experiments.csv`.
- **Cara memuat:** folder run berisi model dan processor, jadi bisa langsung dipakai:

  ```python
  from models.inference import Transcriber
  asr = Transcriber.from_pretrained("Fase02_Training/C_ft_lr3e-4_reg_ep50")
  ```

  atau lewat `scripts/model/predict.py --checkpoint <folder> --split test --output <csv>`.
- **Pilihan model dan pengaturan dekoding dikunci berdasarkan validation.** Angka test tidak boleh dipakai untuk mengganti model, hiperparameter, atau α/β (KESEPAKATAN bagian 1).
- **Pengaturan dekoding sudah dituning di validation:** beam width 50, LM `lm/train_3gram.bin` dengan `lm/train_3gram.unigrams.txt`, **α=0,75 dan β=2,0** (bagian 5). Pakai nilai ini apa adanya untuk test.
- **Laporkan greedy dan beam + LM secara terpisah.** Perbedaan keduanya besar, dan perbandingan antarkelompok bergantung pada metode dekoding (bagian 7).
- **Prediksi validation per segmen** model final ada di `results/predictions/C_ft_lr3e-4_reg_ep50_val_greedy.csv`.

## 2. Setup training

### Data

| Split | Segmen | Durasi | Penutur |
|---|---:|---:|---|
| train | 852 | 114,8 menit | 12 (6 K3, 6 K7) |
| validation | 280 | 42,2 menit | K3_S02, K3_S07 (Semarangan); K7_S04, K7_S09 (Surakarta-Yogyakarta) |
| test | 374 | 41,1 menit | K3_S01 (Arekan), K3_S06 (Mataraman); K7_S01, K7_S02 (Surakarta-Yogyakarta) |

Sumber: `derived/manifest.csv`, annotation versi terbaru (ejaan K3 sudah disesuaikan dengan konvensi K7, dan perbaikan timestamp K7 dari repo bersama sudah masuk). Split bersifat speaker-independent. Dialek Mataraman hanya ada di test, sehingga test berisi satu dialek yang tidak pernah dilihat model.

### Model dan hiperparameter

| Komponen | Nilai |
|---|---|
| Checkpoint awal | `facebook/wav2vec2-xls-r-300m` |
| Kepala keluaran | `lm_head` baru, 45 token (`[PAD]` = blank CTC) |
| Parameter yang dilatih | Run C: semua kecuali CNN feature encoder (311,3 juta dari 315,5 juta). Run B: hanya `lm_head` |
| Optimizer | AdamW, weight decay 0, gradient clipping 1,0 |
| Jadwal LR | Warmup linear 10% langkah, lalu turun linear ke 0 |
| Batch | 8 × gradient accumulation 2 = 16 ujaran per update (54 langkah per epoch) |
| Epoch | 30; run final 50 dengan early stopping (patience 10, tidak terpicu) |
| Lain-lain | fp16, gradient checkpointing, `group_by_length`, seed 42 |
| Pemilihan checkpoint | Evaluasi validation tiap epoch; disimpan checkpoint dengan WER validation (greedy) terendah |

Regularisasi bawaan (`models/config.yaml`): semua dropout 0, `layerdrop` 0, `mask_time_prob` 0,05. Run berakhiran `_reg` memakai `hidden_dropout` 0,1, `attention_dropout` 0,1, `layerdrop` 0,1, dan `mask_time_prob` 0,1.

Perangkat: LR sweep di Colab L4 (±31 menit per run), run lainnya di Colab T4 (±55 menit per 30 epoch; run final 122 menit).

## 3. Hasil eksperimen (validation, greedy)

| Run | Pembekuan | LR | Epoch | Epoch terbaik | WER | CER |
|---|---|---:|---:|---:|---:|---:|
| B_probe_lr1e-3 | `all_but_head` | 1e-3 | 30 | 11 | 99,98% | 98,96% |
| C_ft_lr5e-5 | `feature_encoder` | 5e-5 | 30 | 16 | 74,89% | 23,72% |
| C_ft_lr1e-4 | `feature_encoder` | 1e-4 | 30 | 27 | 60,47% | 18,82% |
| C_ft_lr5e-4 | `feature_encoder` | 5e-4 | 30 | 27 | 59,30% | 19,46% |
| C_ft_lr3e-4 | `feature_encoder` | 3e-4 | 30 | 27 | 51,27% | 16,62% |
| C_ft_lr3e-4_reg | `feature_encoder` | 3e-4 | 30 | 30 | 49,78% | 16,45% |
| **C_ft_lr3e-4_reg_ep50** | `feature_encoder` | 3e-4 | 50 | 48 | **46,10%** | **15,60%** |

Kurva per epoch (WER validation) untuk run 30 epoch:

| Epoch | lr5e-5 | lr1e-4 | lr3e-4 | lr5e-4 | lr3e-4_reg |
|---:|---:|---:|---:|---:|---:|
| 5 | 100,0% | 100,0% | 84,4% | 94,8% | 100,0% |
| 10 | 90,7% | 65,7% | 58,8% | 69,1% | 67,6% |
| 15 | 76,4% | 63,1% | 55,5% | 64,3% | 57,2% |
| 20 | 75,5% | 62,2% | 54,0% | 62,9% | 53,9% |
| 25 | 76,3% | 60,5% | 52,1% | 60,3% | 51,2% |
| 30 | 76,5% | 60,8% | 51,8% | 59,6% | 49,8% |

Data lengkap per epoch, termasuk run final, ada di `epoch_metrics.csv` di setiap folder run.

## 4. Analisis

### Learning rate

WER terbaik berada di LR 3e-4, dan hasilnya memburuk ke dua arah (5e-5 → 1e-4 → **3e-4** → 5e-4). Jadi 3e-4 berada di sekitar titik optimum, bukan kebetulan di tepi grid.

- LR kecil terlalu lambat keluar dari fase blank. Di epoch 5, run 5e-5 dan 1e-4 masih WER 100% (model hanya mengeluarkan blank). Run 5e-5 baru mulai belajar ketika LR-nya sudah menurun.
- LR 5e-4 lebih lambat di awal (WER 94,8% di epoch 5) dan lebih overfit (val loss naik sampai 1,39).

### Val loss naik, WER tetap turun

Pada semua run fine-tuning, val loss terendah tercapai sekitar epoch 10 lalu naik, sementara WER terus turun. CTC loss menghukum keras tebakan salah yang terlalu yakin, sedangkan WER hanya menghitung benar atau salah. Model makin yakin: kata yang benar bertambah, tetapi kesalahan yang tersisa makin "mahal" bagi loss. Karena itu checkpoint dipilih berdasarkan WER, bukan loss.

### Overfitting, regularisasi, dan training lebih lama

Tanpa regularisasi, di epoch 30 train loss 0,10 sedangkan val loss 1,13: model mulai menghafal 852 segmen train. Dengan regularisasi:

| | Train loss (ep 30) | Val loss terendah | Val loss (ep 30) | WER |
|---|---:|---:|---:|---:|
| C_ft_lr3e-4 | 0,10 | 0,95 | 1,13 | 51,27% |
| C_ft_lr3e-4_reg | 0,35 | 0,84 | 0,99 | 49,78% |

Val loss terendah dibaca dari epoch kelipatan 5; nilai pastinya ada di `epoch_metrics.csv`.

Pada 30 epoch, selisih WER 1,5 poin masih di bawah variansi antar-run (lihat di bawah). Tanda lainnya lebih jelas: jarak train–val mengecil, val loss lebih rendah, dan WER masih turun di epoch terakhir (53,9% → 51,2% → 49,8%). Karena itu konfigurasi yang sama dilatih 50 epoch. Hasilnya 46,10%, yaitu 5,2 poin lebih baik dari `C_ft_lr3e-4` dan di atas batas variansi. Kombinasi regularisasi dan training lebih lama terbukti membantu, tetapi kontribusi masing-masing tidak bisa dipisahkan dari run yang ada. Epoch terbaik run final adalah 48 dari 50, dan early stopping tidak terpicu.

### Linear probe

Run B gagal total: train loss datar di ±5,2 dan val loss tertahan di ±2,8 (level fase blank) selama 30 epoch. Representasi lapisan terakhir XLS-R tidak bisa dipetakan ke huruf hanya dengan satu lapisan linear; lapisan Transformer perlu ikut dilatih. Yang diuji hanya probe pada lapisan terakhir dengan satu nilai LR, jadi kesimpulannya "tidak cukup untuk tugas ini", bukan "tidak mungkin".

### Variansi antar-run

Konfigurasi `C_ft_lr1e-4` pernah dijalankan dua kali: 56,6% (Kaggle T4, sebelum perbaikan dua segmen K7) dan 60,5% (Colab L4, data terbaru). Selisih sekitar 4 poin ini menjadi patokan kasar. Perbedaan WER di bawah ±4 poin antara dua run sebaiknya tidak diklaim sebagai perbedaan nyata. Run dengan seed berbeda dibutuhkan untuk angka variansi yang sebenarnya.

## 5. Perbandingan dengan zero-shot (validation)

| Model | Dekoding | WER | CER |
|---|---|---:|---:|
| Zero-shot `indonesian-nlp` | greedy | 55,12% | 19,77% |
| Zero-shot `indonesian-nlp` | beam + trigram train (α=0,5; β=2,0) | 46,56% | 17,84% |
| XLS-R-300m fine-tune (`C_ft_lr3e-4_reg_ep50`) | greedy | 46,10% | 15,60% |
| XLS-R-300m fine-tune (`C_ft_lr3e-4_reg_ep50`) | beam + trigram train (α=0,75; β=2,0) | **40,76%** | **14,75%** |

Angka zero-shot dari `docs/keputusan_model_inferensi.md` bagian 7, dihitung ulang oleh Anggota 3 dengan referensi ejaan baru.

- Dengan greedy, fine-tuning 9 poin WER dan 4,2 poin CER lebih baik dari zero-shot.
- Dengan LM, fine-tuning 5,8 poin WER dan 3,1 poin CER lebih baik dari zero-shot + LM.
- Selisih yang tidak terlalu besar ini wajar: XLS-R-300m belum pernah dilatih untuk ASR, sehingga semua kemampuan transkripsinya dibangun dari ±2 jam data. Model `indonesian-nlp` sudah di-fine-tune untuk ASR Indonesia, Jawa, dan Sunda dengan data yang jauh lebih banyak.

### Tuning dekoding LM untuk model final

`scripts/model/tune_decoder.py`, beam width 50, trigram train dari Anggota 3, grid α ∈ {0; 0,25; 0,5; 0,75; 1,0; 1,5} × β ∈ {0; 0,5; 1; 2; 3; 4}. Hasil lengkap di `results/decoding/C_ft_lr3e-4_reg_ep50_val_train3gram.csv`.

| Dekoding | WER | CER |
|---|---:|---:|
| Greedy | 46,10% | 15,59% |
| Beam tanpa LM | 46,06% | 15,58% |
| Beam + LM, α=0 (tanpa bobot LM) | 45,76–48,69% | 15,42–15,73% |
| Beam + LM, α=0,25 | 41,40–42,51% | 14,84–14,88% |
| Beam + LM, α=0,5–1,0 | 40,76–41,40% | 14,70–14,87% |
| Beam + LM, α=1,5 | 41,42–42,59% | 14,89–15,06% |
| **Beam + LM, α=0,75; β=2,0 (terpilih)** | **40,76%** | **14,75%** |

- LM menurunkan WER 5,3 poin, tetapi CER hanya 0,8 poin. LM memperbaiki kata yang "hampir benar", yang sangat terasa di WER.
- Keuntungannya lebih kecil daripada pada zero-shot (8,6 poin), karena model fine-tune sudah mempelajari ejaan dan kosakata train langsung dari label.
- Hasilnya membentuk dataran yang rata: semua kombinasi α 0,5–1,0 dan β 0–4 berada dalam rentang 0,6 poin. Titik terpilih berada di tengah grid, bukan di tepinya, jadi pilihannya tidak sensitif terhadap nilai α/β yang tepat.
- Beam tanpa LM praktis sama dengan greedy, seperti pada zero-shot: distribusi CTC per frame sangat tajam.

## 6. Analisis kesalahan (model final, validation, greedy)

Sumber: `results/predictions/C_ft_lr3e-4_reg_ep50_val_greedy.csv`. WER korpus yang dihitung ulang dari berkas ini (46,10%) sama dengan angka saat training, jadi skoring keduanya konsisten.

### Per kelompok dan per penutur

| Subset | Segmen | WER | CER |
|---|---:|---:|---:|
| K3 (Semarangan) | 109 | 47,1% | 15,6% |
| K7 (Surakarta-Yogyakarta) | 171 | 45,5% | 15,6% |
| K3_S02 | 68 | 48,3% | 15,3% |
| K3_S07 | 41 | 45,4% | 15,9% |
| K7_S04 | 102 | 46,1% | 16,0% |
| K7_S09 | 69 | 45,0% | 15,3% |

Kesalahan tersebar merata: keempat penutur berada di rentang 45–48% WER, dan CER kedua kelompok sama. Ini berbeda dengan model zero-shot, yang jauh lebih baik pada penutur K7 (di test, K7_S01 33,5% vs K3_S01 63,0%). Fine-tuning membuat model sama-sama mengenal kedua kelompok, sehingga WER tinggi tidak bisa dijelaskan oleh dialek atau kualitas data satu kelompok saja. Catatan: penutur K3 di validation berdialek Semarangan, yang juga ada di train; di test ada penutur Mataraman yang dialeknya tidak ada di train.

### Jenis kesalahan

Dari 5.022 kata referensi: 1.876 substitusi (37,4 poin WER), 268 penghapusan (5,3 poin), dan 171 penyisipan (3,4 poin). Sebagian besar kesalahan adalah kata yang diganti, bukan kata yang hilang atau berlebih.

**Sebanyak 681 substitusi (36% dari semua substitusi, setara 13,6 poin WER) hanya berbeda satu huruf** dari kata referensinya. CER 15,6% berarti sekitar 84% huruf sudah benar, tetapi satu huruf salah membuat satu kata dihitung salah penuh. Inilah sebabnya WER sekitar tiga kali CER.

### Variasi ejaan dan pelafalan

Banyak substitusi yang paling sering muncul adalah dua bentuk dari kata yang sama. Kedua bentuk itu juga sama-sama ada di label train, bahkan di dalam satu kelompok:

| Referensi → prediksi | Kali | Frekuensi di train (K3 / K7) |
|---|---:|---|
| `kuwi` → `kui` | 29 | `kuwi` 1 / 58; `kui` 44 / 25 |
| `ga` → `gak` | 19 | `ga` 1 / 1; `gak` 77 / 22 |
| `ning` → `neng` | 11 | `ning` 68 / 74; `neng` 0 / 20 |
| `mbe` → `mbek` | 9 | `mbe` 3 / 1; `mbek` 1 / 5 |
| `biyen` → `mbiyen` | 7 | `biyen` 1 / 16; `mbiyen` 21 / 6 |
| `padha` → `pada` | 7 | `padha` 8 / 0; `pada` 0 / 4 |
| `ee` → `e` (pengisi) | 6 | `ee` 31 / 0; `e` 6 / 22 |
| `seko` → `saka` | 5 | `seko` 0 / 18; `saka` 36 / 25 |

Sebagian pasangan ini mungkin memang beda pelafalan (`kuwi`/`kui`, `biyen`/`mbiyen`), sebagian lagi beda konvensi penulisan (`padha`/`pada`, `ee`/`e`). Bagaimanapun, model tidak bisa menebak bentuk mana yang ditulis transkriber, sehingga sebagian WER berasal dari label yang tidak konsisten, bukan dari kemampuan model mendengar. Penyesuaian ejaan K3 (`lexicon/k3_spelling_map.csv`) hanya menangani pola *o/a*; variasi seperti di atas belum ditangani, termasuk yang ada di dalam transkrip K7 sendiri. Ini perlu disebut sebagai keterbatasan korpus di laporan.

### Kata di luar kosakata train (OOV)

LM hanya boleh dibangun dari transkrip train. Kata yang tidak pernah muncul di train (OOV) tidak bisa dibantu LM:

| Split | Token | Token OOV | Persen |
|---|---:|---:|---:|
| validation | 5.022 | 815 | 16,2% |
| test | 5.256 | 825 | 15,7% |

Kosakata train berisi 2.554 kata unik dari 13.926 token.

Pada model final (greedy), 37,6% kata yang ada di train salah (menyumbang 31,5 poin WER), sedangkan kata OOV salah 69,1% (11,2 poin WER). Sumber kesalahan terbesar tetap ada pada kata yang dikenal.

Pengaruh LM terhadap kata OOV dicek pada prediksi zero-shot di test versi sebelum penyesuaian ejaan. Dengan trigram train, kesalahan pada kata yang dikenal turun dari 52,5% menjadi 39,7%, tetapi kesalahan pada kata OOV naik dari 65,9% menjadi 71,1%, karena kata baru "dibetulkan" menjadi kata mirip yang ada di train. Implikasinya, selain α dan β, penalti kata OOV (`unk_score_offset` di `pyctcdecode`, bawaan −10) layak ikut dituning.

## 7. Perbandingan dengan Kelompok 7

Informasi dari K7 (lisan, belum tertulis): XLS-R **1B**, split **test**, data gabungan K3+K7, annotation versi terbaru, **CER ±0,16 dan WER ±0,39**. K7 tidak menyebut metode dekodingnya secara eksplisit, tetapi menyatakan hasil greedy mereka "kurang bagus", jadi angka di atas kemungkinan besar dari beam + LM.

| | Model | Split | Dekoding | CER | WER |
|---|---|---|---|---:|---:|
| K3 | XLS-R-300m | validation | greedy | 15,60% | 46,10% |
| K3 | XLS-R-300m | validation | beam + trigram train | 14,75% | 40,76% |
| K7 | XLS-R-1B | test | kemungkinan beam + LM | ±16% | ±39% |

Belum bisa dibandingkan langsung karena split berbeda. Dengan LM, angka validation kita sudah berada di kisaran yang sama dengan angka test K7, dengan model 3× lebih kecil. Yang bisa disimpulkan sementara:

- CER keduanya setara. LM juga menurunkan CER walaupun sedikit (zero-shot: 1,9 poin di validation maupun test), sehingga CER greedy model 1B kemungkinan sekitar 17–18%. Secara akustik, model 300m kita setara atau sedikit lebih baik, dengan biaya komputasi jauh lebih kecil.
- Selisih WER kemungkinan besar berasal dari dekoding. Pola "CER sama, WER turun jauh" sesuai dengan efek LM (zero-shot di test: WER turun 9,9 poin, CER hanya 1,9 poin).
- Model 1B tidak dicoba karena tidak muat nyaman di GPU T4 (bobot dan state optimizer saja ±13–14 GB dari 16 GB).

Untuk perbandingan yang adil di laporan: bandingkan angka test kita (greedy dan beam + LM) dengan angka test K7 untuk metode dekoding yang sama, dan minta WER/CER greedy test serta detail LM K7 (sumber teks, orde n-gram, α/β).

## 8. Catatan untuk evaluasi test

1. **Referensi sudah memakai annotation terbaru.** Anggota 3 sudah membuat ulang prediksi zero-shot dengan referensi baru (`results/predictions/baseline_test_*.csv`), jadi angka zero-shot di `docs/keputusan_model_inferensi.md` bisa langsung dibandingkan dengan model fine-tune.
   - Ejaan K3 di `annotation/K3_annotation.csv` sudah disesuaikan dengan konvensi K7 (`lexicon/k3_spelling_map.csv`, 542 dari 681 transkrip K3 berubah).
   - Timestamp akhir segmen 9 pada `K7/S01/S01_T07_002` (test) diperbaiki menjadi 54,12 detik.
2. **Normalisasi dan skoring mengikuti KESEPAKATAN versi repo bersama:** huruf kecil, tanda hubung menjadi spasi, tanda baca dihapus kecuali apostrof, angka ditulis sebagai kata, WER/CER dihitung di tingkat korpus, dan spasi dihitung dalam CER.
3. **Laporkan rincian per penutur dan per kelompok**, seperti tabel zero-shot di `docs/keputusan_model_inferensi.md` bagian 7. Catat bahwa K3_S06 (Mataraman) adalah dialek yang tidak ada di train.
4. **Untuk beam + LM, pakai α=0,75 dan β=2,0** (hasil tuning di validation dengan logit model fine-tune, bagian 5), bukan nilai dari zero-shot. LM `lm/train_3gram.bin` sudah dibangun ulang dari 852 transkrip train dengan ejaan baru.
   ```bash
   python scripts/model/predict.py --checkpoint <folder model> --split test --decoder beam \
       --lm lm/train_3gram.bin --unigrams lm/train_3gram.unigrams.txt --alpha 0.75 --beta 2.0 \
       --output results/predictions/C_ft_lr3e-4_reg_ep50_test_beam_train3gram.csv
   ```
   Dekoding dengan LM butuh `kenlm`, yang gagal dikompilasi di Python 3.13. Di Colab, pakai versi runtime dengan Python 3.12 (misalnya 2026.07), lalu `pip install --no-deps pyctcdecode pygtrie` dan `pip install https://github.com/kpu/kenlm/archive/master.zip`.
5. **`predict.py` berhenti dengan `ValueError` jika `--output` berada di luar folder repo** (misalnya di Google Drive). CSV-nya sudah tersimpan sebelum error, tetapi WER/CER ringkas tidak tercetak. Simpan output di dalam repo, lalu salin.

## 9. Pekerjaan berikutnya

1. ~~Tuning dekoding beam + trigram untuk model final~~ (selesai: α=0,75; β=2,0). Penalti kata OOV (`unk_score_offset`) belum bisa dituning karena `tune_decoder.py` belum punya opsinya.
2. Evaluasi test (Anggota 5) dengan model dan pengaturan dekoding yang sudah dikunci: greedy dan beam + LM, per penutur dan per kelompok.
3. Eksperimen tambahan (setelah dibahas dengan Anggota 3): fine-tune mulai dari `indonesian-nlp/wav2vec2-indonesian-javanese-sundanese` (ukuran sama dengan XLS-R-300m dan sudah dilatih untuk ASR bahasa Jawa) dengan LR 1e-4 dan regularisasi yang sama. `build_model` sudah membuat ulang `lm_head` otomatis karena vocab model itu (30 token) berbeda dengan vocab kita (45 token). Jika dijalankan, lakukan sebelum evaluasi test.
4. Opsional: ulangi konfigurasi final dengan seed lain untuk angka variansi.
