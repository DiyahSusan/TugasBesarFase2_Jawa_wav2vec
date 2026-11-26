# Hasil training dan analisis (Anggota 4)

Dokumen ini merangkum eksperimen fine-tuning, hasilnya, dan analisis kesalahannya. Tujuannya sebagai bahan evaluasi test (Anggota 5) dan laporan akhir. Cara menjalankan training ada di `training/train.py` dan `training/config.yaml`.

Status per 26 November 2026: LR sweep, linear probe, dan uji regularisasi selesai. Run final (`C_ft_lr3e-4_reg_ep50`) sedang berjalan; hasilnya akan ditambahkan di bagian 3. Semua angka di dokumen ini berasal dari split **validation**. Test belum disentuh.

## 1. Ringkasan untuk evaluasi test

- **Model yang dievaluasi:** checkpoint terbaik hasil run final, `C_ft_lr3e-4_reg_ep50`. Sampai run itu selesai, kandidat terbaik adalah `C_ft_lr3e-4_reg` (val WER 49,78%, CER 16,45%, greedy).
- **Lokasi:** folder Google Drive `Fase02_Training/<nama_run>/` (minta akses ke Anggota 4). Ringkasan semua run ada di `Fase02_Training/experiments.csv`.
- **Cara memuat:** folder run berisi model dan processor, jadi bisa langsung dipakai:

  ```python
  from models.inference import Transcriber
  asr = Transcriber.from_pretrained("Fase02_Training/C_ft_lr3e-4_reg_ep50")
  ```

  atau lewat `scripts/model/predict.py --checkpoint <folder> --split test --output <csv>`.
- **Pilihan model sudah dikunci berdasarkan validation.** Angka test tidak boleh dipakai untuk mengganti pilihan model atau hiperparameter (KESEPAKATAN bagian 1).
- **Laporkan greedy dan beam + LM secara terpisah.** Perbedaan keduanya besar, dan perbandingan antarkelompok bergantung pada metode dekoding (bagian 7).
- **Referensi test berubah sejak baseline zero-shot.** Ejaan K3 sudah disesuaikan dan satu timestamp test K7 diperbaiki (bagian 8). Angka zero-shot di `docs/keputusan_model_inferensi.md` dihitung dengan referensi lama, jadi perlu dihitung ulang sebelum dibandingkan.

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
| Epoch | 30 (run final: 50 dengan early stopping, patience 10) |
| Lain-lain | fp16, gradient checkpointing, `group_by_length`, seed 42 |
| Pemilihan checkpoint | Evaluasi validation tiap epoch; disimpan checkpoint dengan WER validation (greedy) terendah |

Regularisasi bawaan (`models/config.yaml`): semua dropout 0, `layerdrop` 0, `mask_time_prob` 0,05. Run berakhiran `_reg` memakai `hidden_dropout` 0,1, `attention_dropout` 0,1, `layerdrop` 0,1, dan `mask_time_prob` 0,1.

Perangkat: LR sweep di Colab L4 (±31 menit per run), eksperimen tahap 2 di Colab T4 (±55 menit per run).

## 3. Hasil eksperimen (validation, greedy)

| Run | Pembekuan | LR | Epoch terbaik | WER | CER |
|---|---|---:|---:|---:|---:|
| B_probe_lr1e-3 | `all_but_head` | 1e-3 | 11 | 99,98% | 98,96% |
| C_ft_lr5e-5 | `feature_encoder` | 5e-5 | 16 | 74,89% | 23,72% |
| C_ft_lr1e-4 | `feature_encoder` | 1e-4 | 27 | 60,47% | 18,82% |
| C_ft_lr5e-4 | `feature_encoder` | 5e-4 | 27 | 59,30% | 19,46% |
| C_ft_lr3e-4 | `feature_encoder` | 3e-4 | 27 | 51,27% | 16,62% |
| **C_ft_lr3e-4_reg** | `feature_encoder` | 3e-4 | 30 | **49,78%** | **16,45%** |
| C_ft_lr3e-4_reg_ep50 (final) | `feature_encoder` | 3e-4 | *menunggu* | *menunggu* | *menunggu* |

Kurva per epoch (WER validation):

| Epoch | lr5e-5 | lr1e-4 | lr3e-4 | lr5e-4 | lr3e-4_reg |
|---:|---:|---:|---:|---:|---:|
| 5 | 100,0% | 100,0% | 84,4% | 94,8% | 100,0% |
| 10 | 90,7% | 65,7% | 58,8% | 69,1% | 67,6% |
| 15 | 76,4% | 63,1% | 55,5% | 64,3% | 57,2% |
| 20 | 75,5% | 62,2% | 54,0% | 62,9% | 53,9% |
| 25 | 76,3% | 60,5% | 52,1% | 60,3% | 51,2% |
| 30 | 76,5% | 60,8% | 51,8% | 59,6% | 49,8% |

Data lengkap per epoch ada di `epoch_metrics.csv` di setiap folder run.

## 4. Analisis

### Learning rate

WER terbaik berada di LR 3e-4, dan hasilnya memburuk ke dua arah (5e-5 → 1e-4 → **3e-4** → 5e-4). Jadi 3e-4 berada di sekitar titik optimum, bukan kebetulan di tepi grid.

- LR kecil terlalu lambat keluar dari fase blank. Di epoch 5, run 5e-5 dan 1e-4 masih WER 100% (model hanya mengeluarkan blank). Run 5e-5 baru mulai belajar ketika LR-nya sudah menurun.
- LR 5e-4 lebih lambat di awal (WER 94,8% di epoch 5) dan lebih overfit (val loss naik sampai 1,39).

### Val loss naik, WER tetap turun

Pada semua run fine-tuning, val loss terendah tercapai sekitar epoch 10 lalu naik, sementara WER terus turun. CTC loss menghukum keras tebakan salah yang terlalu yakin, sedangkan WER hanya menghitung benar atau salah. Model makin yakin: kata yang benar bertambah, tetapi kesalahan yang tersisa makin "mahal" bagi loss. Karena itu checkpoint dipilih berdasarkan WER, bukan loss.

### Overfitting dan regularisasi

Tanpa regularisasi, di epoch 30 train loss 0,10 sedangkan val loss 1,13: model mulai menghafal 852 segmen train. Dengan regularisasi:

| | Train loss (ep 30) | Val loss terendah | Val loss (ep 30) | WER |
|---|---:|---:|---:|---:|
| C_ft_lr3e-4 | 0,10 | 0,95 | 1,13 | 51,27% |
| C_ft_lr3e-4_reg | 0,35 | 0,84 | 0,99 | 49,78% |

Val loss terendah dibaca dari epoch kelipatan 5; nilai pastinya ada di `epoch_metrics.csv`.

Selisih WER 1,5 poin masih di bawah variansi antar-run (lihat di bawah), jadi belum bisa diklaim sebagai perbaikan. Tanda lainnya lebih jelas: jarak train–val mengecil, val loss lebih rendah, dan WER masih turun di epoch terakhir (53,9% → 51,2% → 49,8%). Model berhenti karena LR sudah habis, bukan karena berhenti belajar. Inilah alasan run final memakai konfigurasi ini dengan 50 epoch.

### Linear probe

Run B gagal total: train loss datar di ±5,2 dan val loss tertahan di ±2,8 (level fase blank) selama 30 epoch. Representasi lapisan terakhir XLS-R tidak bisa dipetakan ke huruf hanya dengan satu lapisan linear; lapisan Transformer perlu ikut dilatih. Yang diuji hanya probe pada lapisan terakhir dengan satu nilai LR, jadi kesimpulannya "tidak cukup untuk tugas ini", bukan "tidak mungkin".

### Variansi antar-run

Konfigurasi `C_ft_lr1e-4` pernah dijalankan dua kali: 56,6% (Kaggle T4, sebelum perbaikan dua segmen K7) dan 60,5% (Colab L4, data terbaru). Selisih sekitar 4 poin ini menjadi patokan kasar. Perbedaan WER di bawah ±4 poin antara dua run sebaiknya tidak diklaim sebagai perbedaan nyata. Run dengan seed berbeda dibutuhkan untuk angka variansi yang sebenarnya.

## 5. Perbandingan dengan zero-shot (validation)

| Model | Dekoding | WER | CER |
|---|---|---:|---:|
| Zero-shot `indonesian-nlp` | greedy | 56,75% | 20,73% |
| Zero-shot `indonesian-nlp` | beam + trigram train | 49,24% | 19,03% |
| XLS-R-300m fine-tune (`C_ft_lr3e-4_reg`) | greedy | 49,78% | 16,45% |

Angka zero-shot berasal dari `docs/keputusan_model_inferensi.md` dan dihitung dengan referensi ejaan lama. Referensi baru memakai ejaan baku (misalnya `surabaya`, bukan `suroboyo`), yang lebih dekat dengan keluaran model `indonesian-nlp`, jadi skor zero-shot kemungkinan sedikit lebih baik bila dihitung ulang.

Dengan greedy, fine-tuning hanya ±7 poin lebih baik dari zero-shot. XLS-R-300m belum pernah dilatih untuk ASR, sehingga semua kemampuan transkripsinya harus dibangun dari ±2 jam data. Model `indonesian-nlp` sudah di-fine-tune untuk ASR Indonesia, Jawa, dan Sunda dengan data yang jauh lebih banyak. CER fine-tuning jauh lebih baik (16,45% vs 20,73%), jadi keunggulan model kita lebih terlihat di tingkat huruf daripada tingkat kata.

## 6. Analisis kesalahan

### WER jauh lebih tinggi dari CER

CER 16,45% berarti sekitar 83% huruf sudah benar, tetapi WER hampir 50%. Satu huruf salah membuat satu kata dihitung salah penuh, misalnya `teko`/`teku`, `kenalno`/`kenalna`, `d`/`dh`, atau `sak ben`/`saben`. Sebagian besar kesalahan kemungkinan berupa kata yang "hampir benar". Jenis kesalahan ini yang paling bisa diperbaiki oleh LM.

### Kata di luar kosakata train (OOV)

LM hanya boleh dibangun dari transkrip train. Kata yang tidak pernah muncul di train (OOV) tidak bisa dibantu LM:

| Split | Token | Token OOV | Persen |
|---|---:|---:|---:|
| validation | 5.022 | 815 | 16,2% |
| test | 5.256 | 825 | 15,7% |

Kosakata train berisi 2.554 kata unik dari 13.926 token.

Pengaruh LM terhadap kata OOV dicek pada prediksi zero-shot di test (`results/predictions/baseline_test_*.csv`, ejaan lama, kosakata train versi lama). Setiap kata referensi disejajarkan dengan prediksi, lalu dihitung persentase yang salah:

| Kata referensi | Jumlah | Salah, greedy | Salah, beam + trigram |
|---|---:|---:|---:|
| Ada di train | 4.409 | 52,5% | 39,7% |
| OOV | 847 | 65,9% | 71,1% |

LM menurunkan kesalahan pada kata yang dikenal sebesar 12,8 poin, tetapi menambah kesalahan pada kata OOV sebesar 5,2 poin, karena kata baru "dibetulkan" menjadi kata mirip yang ada di train. Dengan LM, kata OOV menyumbang sekitar 11 poin WER, dan kata yang dikenal sekitar 33 poin. Jadi sumber kesalahan terbesar tetap ada pada kata yang dikenal (akustik, dialek, penutur baru). Penyisipan kata tidak dihitung dalam tabel ini, sehingga totalnya sedikit di bawah WER resmi.

Implikasi untuk dekoding: setelah α dan β, penalti kata OOV (`unk_score_offset` di `pyctcdecode`, bawaan −10) layak ikut dituning, karena 16% kata di validation dan test adalah OOV.

### Perbedaan per penutur dan dialek

Pada zero-shot (test, greedy), WER berkisar dari 33,8% (K7_S01) sampai 68,8% (K3_S01), dan penutur K3 lebih sulit. Rincian per kelompok dan per penutur untuk model fine-tune akan ditambahkan setelah run final (prediksi validation per segmen, `val_greedy.csv`).

## 7. Perbandingan dengan Kelompok 7

Informasi dari K7 (lisan, belum tertulis): XLS-R **1B**, split **test**, data gabungan K3+K7, annotation versi terbaru, **CER ±0,16 dan WER ±0,39**. K7 tidak menyebut metode dekodingnya secara eksplisit, tetapi menyatakan hasil greedy mereka "kurang bagus", jadi angka di atas kemungkinan besar dari beam + LM.

| | Model | Split | Dekoding | CER | WER |
|---|---|---|---|---:|---:|
| K3 | XLS-R-300m | validation | greedy | 16,45% | 49,78% |
| K7 | XLS-R-1B | test | kemungkinan beam + LM | ±16% | ±39% |

Belum bisa dibandingkan langsung karena split dan dekodingnya berbeda. Yang bisa disimpulkan sementara:

- CER keduanya hampir sama. LM juga menurunkan CER, walaupun sedikit (zero-shot: 1,7 poin di validation), sehingga CER greedy model 1B kemungkinan sekitar 17–18%. Secara akustik, model 300m kita setara atau sedikit lebih baik, dengan biaya komputasi jauh lebih kecil.
- Selisih WER kemungkinan besar berasal dari dekoding. Pola "CER sama, WER turun jauh" sesuai dengan efek LM (zero-shot di test: WER turun 9,5 poin, CER hanya 1,9 poin).
- Model 1B tidak dicoba karena tidak muat nyaman di GPU T4 (bobot dan state optimizer saja ±13–14 GB dari 16 GB).

Untuk perbandingan yang adil di laporan: bandingkan angka test kita (greedy dan beam + LM) dengan angka test K7 untuk metode dekoding yang sama, dan minta WER/CER greedy test serta detail LM K7 (sumber teks, orde n-gram, α/β).

## 8. Catatan untuk evaluasi test

1. **Referensi sudah berubah sejak baseline zero-shot.** Prediksi lama di `results/predictions/` memakai referensi lama. Buat ulang referensi dari `derived/manifest.csv` versi terbaru, dan hitung ulang zero-shot sebelum dibandingkan dengan model fine-tune.
   - Ejaan K3 di `annotation/K3_annotation.csv` sudah disesuaikan dengan konvensi K7 (`lexicon/k3_spelling_map.csv`, 542 dari 681 transkrip K3 berubah). Penutur test K3_S01 dan K3_S06 ikut terdampak.
   - Timestamp akhir segmen 9 pada `K7/S01/S01_T07_002` (test) diperbaiki menjadi 54,12 detik.
2. **Normalisasi dan skoring mengikuti KESEPAKATAN versi repo bersama:** huruf kecil, tanda hubung menjadi spasi, tanda baca dihapus kecuali apostrof, angka ditulis sebagai kata, WER/CER dihitung di tingkat korpus, dan spasi dihitung dalam CER.
3. **Laporkan rincian per penutur dan per kelompok**, seperti tabel zero-shot di `docs/keputusan_model_inferensi.md` bagian 7. Catat bahwa K3_S06 (Mataraman) adalah dialek yang tidak ada di train.
4. **Untuk beam + LM, pakai α dan β hasil tuning di validation dengan logit model fine-tune**, bukan nilai dari zero-shot. LM `lm/train_3gram.bin` dibangun dari transkrip ejaan lama dan perlu dibangun ulang dulu (Anggota 3).

## 9. Pekerjaan berikutnya

1. Selesaikan run final `C_ft_lr3e-4_reg_ep50`, lalu isi baris final di bagian 3.
2. Diagnosis per kelompok dan per penutur di validation dari model final (`val_greedy.csv`), lalu ulangi analisis OOV di bagian 6 dengan model fine-tune.
3. Anggota 3: bangun ulang LM dengan ejaan baru, tuning α/β (dan penalti OOV) di validation dengan model fine-tune.
4. Eksperimen tambahan (setelah dibahas dengan Anggota 3): fine-tune mulai dari `indonesian-nlp/wav2vec2-indonesian-javanese-sundanese` (ukuran sama dengan XLS-R-300m dan sudah dilatih untuk ASR bahasa Jawa) dengan LR 1e-4 dan regularisasi yang sama. `build_model` sudah membuat ulang `lm_head` otomatis karena vocab model itu (30 token) berbeda dengan vocab kita (45 token).
5. Opsional: ulangi konfigurasi final dengan seed lain untuk angka variansi.
