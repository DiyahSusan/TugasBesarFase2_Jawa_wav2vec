# Hasil training dan analisis (Anggota 4)

Dokumen ini merangkum eksperimen fine-tuning, hasilnya, dan analisis kesalahannya. Tujuannya sebagai bahan evaluasi test (Anggota 5) dan laporan akhir. Cara menjalankan training ada di `training/train.py` dan `training/config.yaml`.

Status per 26 November 2026: semua run training selesai. Model final adalah `C_idnlp_lr1e-4_reg_ep50`, yaitu fine-tune dari `indonesian-nlp/wav2vec2-indonesian-javanese-sundanese`. Val WER 38,41% dan CER 13,20% dengan greedy; **33,81% dan 12,74%** dengan beam + trigram train (α=0,25; β=−0,5). Semua angka di dokumen ini berasal dari split **validation**. Test belum disentuh.

## 1. Ringkasan untuk evaluasi test

- **Model yang dievaluasi:** `C_idnlp_lr1e-4_reg_ep50` (checkpoint epoch 17).
- **Lokasi:** folder Google Drive `Fase02_Training/C_idnlp_lr1e-4_reg_ep50/` (minta akses ke Anggota 4). Ringkasan semua run ada di `Fase02_Training/experiments.csv`.
- **Cara memuat:** folder run berisi model dan processor, jadi bisa langsung dipakai:

  ```python
  from models.inference import Transcriber
  asr = Transcriber.from_pretrained("Fase02_Training/C_idnlp_lr1e-4_reg_ep50")
  ```

  atau lewat `scripts/model/predict.py --checkpoint <folder> --split test --output <csv>`.
- **Pilihan model dan pengaturan dekoding dikunci berdasarkan validation.** Angka test tidak boleh dipakai untuk mengganti model, hiperparameter, atau α/β (KESEPAKATAN bagian 1).
- **Pengaturan dekoding sudah dituning di validation:** beam width 50, LM `lm/train_3gram.bin` dengan `lm/train_3gram.unigrams.txt`, **α=0,25 dan β=−0,5** (bagian 5). Pakai nilai ini apa adanya untuk test. Nilai ini berbeda dengan α/β untuk model XLS-R maupun zero-shot.
- **Laporkan greedy dan beam + LM secara terpisah.** Perbedaan keduanya besar, dan perbandingan antarkelompok bergantung pada metode dekoding (bagian 7).
- **Prediksi validation per segmen** model final: `results/predictions/C_idnlp_lr1e-4_reg_ep50_val_greedy.csv` dan `..._val_beam_train3gram.csv`.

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
| Checkpoint awal | Run B dan `C_ft_*`: `facebook/wav2vec2-xls-r-300m` (hanya pretraining, belum pernah dilatih untuk ASR). Run `C_idnlp_*`: `indonesian-nlp/wav2vec2-indonesian-javanese-sundanese` (arsitektur XLSR-53, ukuran sama, sudah di-fine-tune CTC untuk ASR Indonesia, Jawa, dan Sunda) |
| Kepala keluaran | `lm_head` baru, 45 token (`[PAD]` = blank CTC). Pada `indonesian-nlp`, `lm_head` lama (30 token) dibuang dan diinisialisasi ulang |
| Parameter yang dilatih | Run C: semua kecuali CNN feature encoder (311,3 juta dari 315,5 juta). Run B: hanya `lm_head` |
| Optimizer | AdamW, weight decay 0, gradient clipping 1,0 |
| Jadwal LR | Warmup linear 10% langkah, lalu turun linear ke 0 |
| Batch | 8 × gradient accumulation 2 = 16 ujaran per update (54 langkah per epoch) |
| Epoch | 30; run `_ep50` maksimal 50 dengan early stopping (patience 10) |
| Lain-lain | fp16, gradient checkpointing, `group_by_length`, seed 42 |
| Pemilihan checkpoint | Evaluasi validation tiap epoch; disimpan checkpoint dengan WER validation (greedy) terendah |

Regularisasi bawaan (`models/config.yaml`): semua dropout 0, `layerdrop` 0, `mask_time_prob` 0,05. Run berakhiran `_reg` memakai `hidden_dropout` 0,1, `attention_dropout` 0,1, `layerdrop` 0,1, dan `mask_time_prob` 0,1.

Perangkat: LR sweep dan run `C_idnlp_*` di Colab L4 (±31 menit per 30 epoch), run lainnya di Colab T4 (±55 menit per 30 epoch; `C_ft_lr3e-4_reg_ep50` 122 menit).

## 3. Hasil eksperimen (validation, greedy)

| Run | Checkpoint awal | Pembekuan | LR | Epoch dijalankan | Epoch terbaik | WER | CER |
|---|---|---|---:|---:|---:|---:|---:|
| B_probe_lr1e-3 | XLS-R-300m | `all_but_head` | 1e-3 | 30 | 11 | 99,98% | 98,96% |
| C_ft_lr5e-5 | XLS-R-300m | `feature_encoder` | 5e-5 | 30 | 16 | 74,89% | 23,72% |
| C_ft_lr1e-4 | XLS-R-300m | `feature_encoder` | 1e-4 | 30 | 27 | 60,47% | 18,82% |
| C_ft_lr5e-4 | XLS-R-300m | `feature_encoder` | 5e-4 | 30 | 27 | 59,30% | 19,46% |
| C_ft_lr3e-4 | XLS-R-300m | `feature_encoder` | 3e-4 | 30 | 27 | 51,27% | 16,62% |
| C_ft_lr3e-4_reg | XLS-R-300m | `feature_encoder` | 3e-4 | 30 | 30 | 49,78% | 16,45% |
| C_ft_lr3e-4_reg_ep50 | XLS-R-300m | `feature_encoder` | 3e-4 | 50 | 48 | 46,10% | 15,60% |
| C_idnlp_lr3e-4_reg_ep50 | `indonesian-nlp` | `feature_encoder` | 3e-4 | 50 | 48 | 38,93% | 13,52% |
| **C_idnlp_lr1e-4_reg_ep50** | `indonesian-nlp` | `feature_encoder` | 1e-4 | 27 (early stopping) | 17 | **38,59%** | **13,22%** |

Angka di tabel ini berasal dari evaluasi saat training (fp16). Dihitung ulang dengan `predict.py`/`tune_decoder.py` (fp32), model final mendapat 38,41% dan 13,20%. Selisih ini berasal dari presisi numerik dan bisa diabaikan. Di bagian 5–8 dipakai angka fp32.

Kurva per epoch (WER validation) untuk run 30 epoch:

| Epoch | lr5e-5 | lr1e-4 | lr3e-4 | lr5e-4 | lr3e-4_reg |
|---:|---:|---:|---:|---:|---:|
| 5 | 100,0% | 100,0% | 84,4% | 94,8% | 100,0% |
| 10 | 90,7% | 65,7% | 58,8% | 69,1% | 67,6% |
| 15 | 76,4% | 63,1% | 55,5% | 64,3% | 57,2% |
| 20 | 75,5% | 62,2% | 54,0% | 62,9% | 53,9% |
| 25 | 76,3% | 60,5% | 52,1% | 60,3% | 51,2% |
| 30 | 76,5% | 60,8% | 51,8% | 59,6% | 49,8% |

Data lengkap per epoch, termasuk run `_ep50`, ada di `epoch_metrics.csv` di setiap folder run.

## 4. Analisis

### Learning rate (XLS-R-300m)

WER terbaik berada di LR 3e-4, dan hasilnya memburuk ke dua arah (5e-5 → 1e-4 → **3e-4** → 5e-4). Jadi 3e-4 berada di sekitar titik optimum, bukan kebetulan di tepi grid.

- LR kecil terlalu lambat keluar dari fase blank. Di epoch 5, run 5e-5 dan 1e-4 masih WER 100% (model hanya mengeluarkan blank). Run 5e-5 baru mulai belajar ketika LR-nya sudah menurun.
- LR 5e-4 lebih lambat di awal (WER 94,8% di epoch 5) dan lebih overfit (val loss naik sampai 1,39).

### Val loss naik, WER tetap turun

Pada semua run fine-tuning XLS-R, val loss terendah tercapai sekitar epoch 10 lalu naik, sementara WER terus turun. CTC loss menghukum keras tebakan salah yang terlalu yakin, sedangkan WER hanya menghitung benar atau salah. Model makin yakin: kata yang benar bertambah, tetapi kesalahan yang tersisa makin "mahal" bagi loss. Karena itu checkpoint dipilih berdasarkan WER, bukan loss.

### Overfitting, regularisasi, dan training lebih lama

Tanpa regularisasi, di epoch 30 train loss 0,10 sedangkan val loss 1,13: model mulai menghafal 852 segmen train. Dengan regularisasi:

| | Train loss (ep 30) | Val loss terendah | Val loss (ep 30) | WER |
|---|---:|---:|---:|---:|
| C_ft_lr3e-4 | 0,10 | 0,95 | 1,13 | 51,27% |
| C_ft_lr3e-4_reg | 0,35 | 0,84 | 0,99 | 49,78% |

Val loss terendah dibaca dari epoch kelipatan 5; nilai pastinya ada di `epoch_metrics.csv`.

Pada 30 epoch, selisih WER 1,5 poin masih di bawah variansi antar-run (lihat di bawah). Tanda lainnya lebih jelas: jarak train–val mengecil, val loss lebih rendah, dan WER masih turun di epoch terakhir (53,9% → 51,2% → 49,8%). Karena itu konfigurasi yang sama dilatih 50 epoch. Hasilnya 46,10%, yaitu 5,2 poin lebih baik dari `C_ft_lr3e-4` dan di atas batas variansi. Kombinasi regularisasi dan training lebih lama terbukti membantu, tetapi kontribusi masing-masing tidak bisa dipisahkan dari run yang ada. Konfigurasi regularisasi dan 50 epoch ini kemudian dipakai untuk run `indonesian-nlp`.

### Checkpoint awal: XLS-R-300m vs `indonesian-nlp`

Fine-tune dari `indonesian-nlp` memberi 38,59% WER, **7,5 poin lebih baik** dari run XLS-R terbaik (46,10%), jauh di atas batas variansi. CER juga turun 2,4 poin. Keduanya berukuran sama, jadi perbedaannya berasal dari titik awal, bukan kapasitas model:

- XLS-R-300m hanya dilatih secara self-supervised (tanpa teks). Semua kemampuan memetakan suara ke huruf harus dibangun dari ±2 jam data kita.
- `indonesian-nlp` sudah dilatih untuk ASR Indonesia, Jawa, dan Sunda. Lapisan Transformer-nya sudah menghasilkan representasi yang dekat dengan huruf. Walaupun `lm_head` diinisialisasi ulang (vocab berbeda), model hanya perlu menyesuaikan diri dengan vocab, ejaan, dan penutur kita.

Karena itu model ini juga konvergen jauh lebih cepat. Run LR 1e-4 mencapai WER terbaik di epoch 17, lalu early stopping menghentikannya di epoch 27 (±30 menit di L4). Run XLS-R masih membaik sampai epoch 48.

LR 1e-4 dan 3e-4 memberi hasil yang hampir sama (38,59% vs 38,93% greedy; 33,81% vs 35,54% dengan LM). Selisihnya di bawah batas variansi, jadi bukan bukti bahwa LR 1e-4 lebih baik. Run 1e-4 dipilih karena aturan pemilihan berdasarkan WER validation, dan karena lebih cepat. Dugaan yang masuk akal: model yang sudah bisa ASR tidak butuh LR besar, dan LR besar berisiko menghapus pengetahuan ASR yang sudah ada.

### Linear probe

Run B gagal total: train loss datar di ±5,2 dan val loss tertahan di ±2,8 (level fase blank) selama 30 epoch. Representasi lapisan terakhir XLS-R tidak bisa dipetakan ke huruf hanya dengan satu lapisan linear; lapisan Transformer perlu ikut dilatih. Yang diuji hanya probe pada lapisan terakhir XLS-R-300m dengan satu nilai LR, jadi kesimpulannya "tidak cukup untuk tugas ini", bukan "tidak mungkin".

### Variansi antar-run

Konfigurasi `C_ft_lr1e-4` pernah dijalankan dua kali: 56,6% (Kaggle T4, sebelum perbaikan dua segmen K7) dan 60,5% (Colab L4, data terbaru). Selisih sekitar 4 poin ini menjadi patokan kasar. Perbedaan WER di bawah ±4 poin antara dua run sebaiknya tidak diklaim sebagai perbedaan nyata. Run dengan seed berbeda dibutuhkan untuk angka variansi yang sebenarnya.

## 5. Perbandingan dengan zero-shot (validation)

| Model | Dekoding | WER | CER |
|---|---|---:|---:|
| Zero-shot `indonesian-nlp` | greedy | 55,12% | 19,77% |
| Zero-shot `indonesian-nlp` | beam + trigram train (α=0,5; β=2,0) | 46,56% | 17,84% |
| Fine-tune XLS-R-300m (`C_ft_lr3e-4_reg_ep50`) | greedy | 46,10% | 15,60% |
| Fine-tune XLS-R-300m (`C_ft_lr3e-4_reg_ep50`) | beam + trigram train (α=0,75; β=2,0) | 40,76% | 14,75% |
| Fine-tune `indonesian-nlp` (`C_idnlp_lr1e-4_reg_ep50`) | greedy | 38,41% | 13,20% |
| **Fine-tune `indonesian-nlp` (`C_idnlp_lr1e-4_reg_ep50`)** | **beam + trigram train (α=0,25; β=−0,5)** | **33,81%** | **12,74%** |

Angka zero-shot dari `docs/keputusan_model_inferensi.md` bagian 7, dihitung ulang oleh Anggota 3 dengan referensi ejaan baru.

- Dibandingkan model yang sama tanpa fine-tune, fine-tuning dengan ±2 jam data menurunkan WER 16,7 poin dan CER 6,6 poin (greedy). Dengan LM, penurunannya 12,8 poin WER dan 5,1 poin CER.
- Fine-tune XLS-R-300m hanya 9 poin lebih baik dari zero-shot (greedy), karena harus belajar ASR dari nol. Titik awal yang sudah bisa ASR bahasa Jawa memberi keuntungan terbesar.

### Tuning dekoding LM

`scripts/model/tune_decoder.py`, beam width 50, trigram train dari Anggota 3. Grid awal α ∈ {0; 0,25; 0,5; 0,75; 1,0; 1,5} × β ∈ {0; 0,5; 1; 2; 3; 4}.

**Model final (`C_idnlp_lr1e-4_reg_ep50`).** Pada grid awal, titik terbaik α=0,25; β=0 (34,01%) berada di tepi grid (β terkecil). Karena itu grid diperluas ke α ∈ {0,1; 0,25; 0,4; 0,5} × β ∈ {−3; −2; −1; −0,5; 0; 0,5}. Hasil lengkap di `results/decoding/C_idnlp_lr1e-4_reg_ep50_val_train3gram.csv` dan `..._ext.csv`.

| Dekoding | WER | CER |
|---|---:|---:|
| Greedy | 38,41% | 13,20% |
| Beam tanpa LM | 38,17% | 13,16% |
| Beam + LM, α=0,1 (β −3 s.d. 0,5) | 34,55–35,34% | 12,63–12,96% |
| Beam + LM, α=0,25 (β −3 s.d. 0,5) | 33,81–34,39% | 12,74–13,07% |
| Beam + LM, α=0,4 (β −3 s.d. 0,5) | 34,23–35,19% | 12,91–13,42% |
| Beam + LM, α=0,5 (β −3 s.d. 0,5) | 34,51–35,60% | 13,03–13,60% |
| Beam + LM, α=0,25; β=0 (terbaik grid awal) | 34,01% | 12,76% |
| **Beam + LM, α=0,25; β=−0,5 (terpilih)** | **33,81%** | **12,74%** |

- LM menurunkan WER 4,6 poin, tetapi CER hanya 0,5 poin. LM memperbaiki kata yang "hampir benar", yang sangat terasa di WER.
- Titik terpilih berada di dalam grid, dan hasilnya membentuk dataran yang rata: semua kombinasi α 0,1–0,5 dan β −2 s.d. 0,5 berada dalam rentang ±1 poin. Perluasan grid hanya memberi 0,2 poin dibanding grid awal, jadi pilihan α/β tidak sensitif.
- Bobot LM optimal jauh lebih kecil daripada untuk XLS-R (0,25 vs 0,75), dan β negatif (penalti untuk menambah kata). Model akustik yang lebih kuat perlu lebih sedikit "koreksi" dari LM. Dengan α besar, LM mulai mengganti kata yang sudah didengar dengan benar menjadi kata yang lebih sering ada di train.
- Pola yang sama terlihat di ketiga model: makin kuat model akustiknya, makin kecil keuntungan LM (zero-shot 8,6 poin, XLS-R 5,3 poin, `indonesian-nlp` fine-tune 4,6 poin).

**Model XLS-R (`C_ft_lr3e-4_reg_ep50`), untuk perbandingan.** Hasil lengkap di `results/decoding/C_ft_lr3e-4_reg_ep50_val_train3gram.csv`.

| Dekoding | WER | CER |
|---|---:|---:|
| Greedy | 46,10% | 15,59% |
| Beam tanpa LM | 46,06% | 15,58% |
| Beam + LM, α=0 (tanpa bobot LM) | 45,76–48,69% | 15,42–15,73% |
| Beam + LM, α=0,25 | 41,40–42,51% | 14,84–14,88% |
| Beam + LM, α=0,5–1,0 | 40,76–41,40% | 14,70–14,87% |
| Beam + LM, α=1,5 | 41,42–42,59% | 14,89–15,06% |
| Beam + LM, α=0,75; β=2,0 (terbaik) | 40,76% | 14,75% |

Beam tanpa LM praktis sama dengan greedy, seperti pada zero-shot: distribusi CTC per frame sangat tajam.

## 6. Analisis kesalahan (validation)

### Per kelompok dan per penutur (model final)

| Subset | Segmen | Token OOV | Greedy WER | Greedy CER | + LM WER | + LM CER | Turun (WER) |
|---|---:|---:|---:|---:|---:|---:|---:|
| K3 (Semarangan) | 109 | 15,1% | 37,2% | 12,8% | 31,1% | 12,1% | 6,1 |
| K7 (Surakarta-Yogyakarta) | 171 | 16,9% | 39,2% | 13,4% | 35,4% | 13,1% | 3,8 |
| K3_S02 | 68 | 10,6% | 36,1% | 12,0% | **28,3%** | 11,1% | **7,8** |
| K3_S07 | 41 | 21,2% | 38,7% | 14,0% | 35,0% | 13,5% | 3,7 |
| K7_S04 | 102 | 16,6% | 36,5% | 13,2% | 33,0% | 13,1% | 3,5 |
| K7_S09 | 69 | 17,1% | 41,3% | 13,6% | 37,5% | 13,1% | 3,8 |

Token OOV = persentase kata referensi yang tidak pernah muncul di transkrip train (lihat bawah).

- **Dengan greedy, kesalahan tersebar merata.** Keempat penutur berada di rentang 36–41% WER dan 12–14% CER. Fine-tuning membuat model sama-sama mengenal kedua kelompok, sehingga WER tinggi tidak bisa dijelaskan oleh dialek atau kualitas data satu kelompok saja. Ini berbeda dengan model zero-shot, yang jauh lebih baik pada penutur K7 (di test, K7_S01 33,5% vs K3_S01 63,0%).
- **Keuntungan LM tidak merata, dan mengikuti tingkat OOV.** K3_S02 punya OOV paling rendah (10,6%) dan WER-nya turun 7,8 poin, dua kali lipat penutur lain (3,5–3,8 poin, OOV 16,6–21,2%). LM hanya bisa membantu kata yang ada di train, jadi penutur yang kosakatanya lebih banyak tercakup train mendapat keuntungan paling besar. Ini juga yang membuat K3 lebih baik dari K7 setelah LM, walaupun greedy-nya hampir sama.
- Penutur K3 di validation berdialek Semarangan, yang juga ada di train. Di test ada penutur Mataraman yang dialeknya tidak ada di train; tingkat OOV dan keuntungan LM-nya kemungkinan berbeda.

Dibandingkan model XLS-R (greedy), semua penutur membaik: K3 dari 47,1% ke 37,2% dan K7 dari 45,5% ke 39,2%.

### Jenis kesalahan

Sumber: `results/predictions/C_idnlp_lr1e-4_reg_ep50_val_greedy.csv` dan `..._val_beam_train3gram.csv`. WER korpus yang dihitung ulang dari berkas ini sama dengan angka di bagian 5, jadi skoring keduanya konsisten. Kolom XLS-R berasal dari `results/predictions/C_ft_lr3e-4_reg_ep50_val_greedy.csv`, sebagai pembanding. Dari 5.022 kata referensi validation:

| | XLS-R greedy | Final greedy | Final + LM |
|---|---:|---:|---:|
| Substitusi | 1.876 (37,4 poin) | 1.509 (30,0 poin) | 1.272 (25,3 poin) |
| Penghapusan | 268 (5,3 poin) | 254 (5,1 poin) | 258 (5,1 poin) |
| Penyisipan | 171 (3,4 poin) | 166 (3,3 poin) | 168 (3,3 poin) |
| **WER** | **46,10%** | **38,41%** | **33,81%** |
| Substitusi yang hanya beda satu huruf | 681 (13,6 poin) | 590 (11,7 poin) | 438 (8,7 poin) |

- Sebagian besar kesalahan adalah kata yang diganti, bukan kata yang hilang atau berlebih. Penghapusan dan penyisipan hampir tidak berubah antarmodel maupun dengan LM. Semua perbaikan, baik dari model yang lebih baik maupun dari LM, datang dari substitusi.
- β negatif tidak membuat model lebih sering menghapus kata (254 → 258).
- **Pada model final greedy, 590 substitusi (39% dari semua substitusi, setara 11,7 poin WER) hanya berbeda satu huruf** dari kata referensinya. CER 13,2% berarti sekitar 87% huruf sudah benar, tetapi satu huruf salah membuat satu kata dihitung salah penuh. Inilah sebabnya WER sekitar tiga kali CER.
- LM paling banyak memperbaiki kesalahan jenis ini (590 → 438). Kata yang "hampir benar" ditarik ke bentuk yang ada di train.

### Variasi ejaan dan pelafalan

Banyak substitusi yang paling sering muncul adalah dua bentuk dari kata yang sama. Kedua bentuk itu juga sama-sama ada di label train, bahkan di dalam satu kelompok:

| Referensi → prediksi | Final greedy | Final + LM | Frekuensi di train (K3 / K7) |
|---|---:|---:|---|
| `ga` → `gak` | 23 | 24 | `ga` 1 / 1; `gak` 77 / 22 |
| `ki` → `iki` | 11 | 15 | `ki` 6 / 51; `iki` 40 / 54 |
| `isa` → `bisa` | 10 | 8 | `isa` 63 / 42; `bisa` 0 / 42 |
| `biyen` → `mbiyen` | 9 | 10 | `biyen` 1 / 16; `mbiyen` 21 / 6 |
| `mbe` → `mbek` | 9 | 9 | `mbe` 3 / 1; `mbek` 1 / 5 |
| `padha` → `pada` | 8 | 9 | `padha` 8 / 0; `pada` 0 / 4 |
| `seko` → `saka` | 7 | 8 | `seko` 0 / 18; `saka` 36 / 25 |
| `delok` → `ndelok` | 7 | 9 | `delok` 2 / 2; `ndelok` 9 / 3 |
| `ki` → `kuwi` | 6 | 6 | `ki` 6 / 51; `kuwi` 1 / 58 |
| `nang` → `ning` | 6 | 6 | `nang` 78 / 14; `ning` 68 / 74 |
| `kuwi` → `kui` | 5 | 9 | `kuwi` 1 / 58; `kui` 44 / 25 |
| **Total 11 pasangan** | **101 (2,0 poin)** | **113 (2,3 poin)** | |

- Sebagian pasangan ini mungkin memang beda pelafalan (`kuwi`/`kui`, `biyen`/`mbiyen`, `delok`/`ndelok`), sebagian lagi beda konvensi penulisan (`padha`/`pada`). Bagaimanapun, model tidak bisa menebak bentuk mana yang ditulis transkriber, sehingga sebagian WER berasal dari label yang tidak konsisten, bukan dari kemampuan model mendengar.
- **LM tidak memperbaiki kesalahan ini, malah sedikit menambahnya** (101 → 113), padahal total substitusi turun 237. Karena kedua bentuk ada di train, LM cenderung memilih bentuk yang lebih sering, misalnya `kui` (69 kali di train) daripada `kuwi` (59), dan `iki` (94) daripada `ki` (57).
- Pasangan ini juga muncul pada model XLS-R (misalnya `kuwi` → `kui` 29 kali, `ga` → `gak` 19 kali), jadi polanya bukan khas satu model.
- Penyesuaian ejaan K3 (`lexicon/k3_spelling_map.csv`) hanya menangani pola *o/a*; variasi seperti di atas belum ditangani, termasuk yang ada di dalam transkrip K7 sendiri. Ini perlu disebut sebagai keterbatasan korpus di laporan.

### Kata di luar kosakata train (OOV)

LM hanya boleh dibangun dari transkrip train. Kata yang tidak pernah muncul di train (OOV) tidak bisa dibantu LM:

| Split | Token | Token OOV | Persen |
|---|---:|---:|---:|
| validation | 5.022 | 815 | 16,2% |
| test | 5.256 | 825 | 15,7% |

Kosakata train berisi 2.554 kata unik dari 13.926 token. Rincian per penutur validation ada di tabel per penutur di atas.

Persentase kata referensi yang salah (substitusi atau penghapusan), dipisah berdasarkan apakah katanya ada di train:

| | XLS-R greedy | Final greedy | Final + LM |
|---|---:|---:|---:|
| Kata yang ada di train (4.207) | 37,6% (31,5 poin) | 30,3% (25,4 poin) | **23,7%** (19,8 poin) |
| Kata OOV (815) | 69,1% (11,2 poin) | **60,0%** (9,7 poin) | 65,5% (10,6 poin) |

- Sumber kesalahan terbesar tetap ada pada kata yang dikenal, karena jumlahnya jauh lebih banyak.
- **LM memperbaiki kata yang dikenal, tetapi merusak kata OOV.** Kesalahan pada kata yang ada di train turun dari 30,3% menjadi 23,7%, sedangkan kesalahan pada kata OOV naik dari 60,0% menjadi 65,5%: kata baru "dibetulkan" menjadi kata mirip yang ada di train. Pola yang sama sebelumnya terlihat pada model zero-shot di test (kata dikenal 52,5% → 39,7%, kata OOV 65,9% → 71,1%).
- Ini sejalan dengan temuan per penutur: penutur dengan OOV paling rendah (K3_S02) mendapat keuntungan LM terbesar.
- Implikasinya, selain α dan β, penalti kata OOV (`unk_score_offset` di `pyctcdecode`, bawaan −10) layak ikut dituning. Penalti yang lebih ringan bisa mengurangi kerusakan pada kata OOV.

## 7. Perbandingan dengan Kelompok 7

Informasi dari K7 (lisan, belum tertulis): XLS-R **1B**, split **test**, data gabungan K3+K7, annotation versi terbaru, **CER ±0,16 dan WER ±0,39**. K7 tidak menyebut metode dekodingnya secara eksplisit, tetapi menyatakan hasil greedy mereka "kurang bagus", jadi angka di atas kemungkinan besar dari beam + LM.

| | Model | Split | Dekoding | CER | WER |
|---|---|---|---|---:|---:|
| K3 | XLS-R-300m | validation | greedy | 15,60% | 46,10% |
| K3 | XLS-R-300m | validation | beam + trigram train | 14,75% | 40,76% |
| K3 (final) | `indonesian-nlp` (XLSR-53, ukuran 300m) | validation | greedy | 13,20% | 38,41% |
| K3 (final) | `indonesian-nlp` (XLSR-53, ukuran 300m) | validation | beam + trigram train | **12,74%** | **33,81%** |
| K7 | XLS-R-1B | test | kemungkinan beam + LM | ±16% | ±39% |

Belum bisa dibandingkan langsung karena split berbeda. Yang bisa disimpulkan sementara:

- Dengan model 3× lebih kecil, angka validation model final kita sekitar 5 poin WER dan 3 poin CER lebih baik dari angka test K7. Bahkan greedy kita (38,41%) sudah setara dengan angka K7 yang kemungkinan memakai LM.
- Keuntungan ini terutama datang dari titik awal: model yang sudah dilatih untuk ASR bahasa Jawa lebih berguna daripada model pretraining yang lebih besar. Fine-tune XLS-R-300m kita sendiri (40,76% dengan LM) setara dengan angka K7.
- Apakah keunggulan ini bertahan di test belum diketahui. Pada zero-shot, angka validation dan test hampir sama (greedy 55,12% vs 54,57%), tetapi test berisi dialek Mataraman yang tidak ada di train.
- Model 1B tidak dicoba karena tidak muat nyaman di GPU T4 (bobot dan state optimizer saja ±13–14 GB dari 16 GB).

Untuk perbandingan yang adil di laporan: bandingkan angka test kita (greedy dan beam + LM) dengan angka test K7 untuk metode dekoding yang sama, dan minta WER/CER greedy test serta detail LM K7 (sumber teks, orde n-gram, α/β).

## 8. Catatan untuk evaluasi test

1. **Referensi sudah memakai annotation terbaru.** Anggota 3 sudah membuat ulang prediksi zero-shot dengan referensi baru (`results/predictions/baseline_test_*.csv`), jadi angka zero-shot di `docs/keputusan_model_inferensi.md` bisa langsung dibandingkan dengan model fine-tune.
   - Ejaan K3 di `annotation/K3_annotation.csv` sudah disesuaikan dengan konvensi K7 (`lexicon/k3_spelling_map.csv`, 542 dari 681 transkrip K3 berubah).
   - Timestamp akhir segmen 9 pada `K7/S01/S01_T07_002` (test) diperbaiki menjadi 54,12 detik.
2. **Normalisasi dan skoring mengikuti KESEPAKATAN versi repo bersama:** huruf kecil, tanda hubung menjadi spasi, tanda baca dihapus kecuali apostrof, angka ditulis sebagai kata, WER/CER dihitung di tingkat korpus, dan spasi dihitung dalam CER.
3. **Laporkan rincian per penutur dan per kelompok**, seperti tabel zero-shot di `docs/keputusan_model_inferensi.md` bagian 7. Catat bahwa K3_S06 (Mataraman) adalah dialek yang tidak ada di train. Tingkat OOV per penutur test juga berguna untuk menjelaskan perbedaan keuntungan LM (bagian 6).
4. **Untuk beam + LM, pakai α=0,25 dan β=−0,5** (hasil tuning di validation dengan logit model final, bagian 5), bukan nilai dari zero-shot atau model XLS-R. LM `lm/train_3gram.bin` sudah dibangun ulang dari 852 transkrip train dengan ejaan baru.
   ```bash
   python scripts/model/predict.py --checkpoint <folder model> --split test --decoder greedy \
       --output results/predictions/C_idnlp_lr1e-4_reg_ep50_test_greedy.csv
   python scripts/model/predict.py --checkpoint <folder model> --split test --decoder beam \
       --lm lm/train_3gram.bin --unigrams lm/train_3gram.unigrams.txt --alpha 0.25 --beta -0.5 \
       --output results/predictions/C_idnlp_lr1e-4_reg_ep50_test_beam_train3gram.csv
   ```
   Dekoding dengan LM butuh `kenlm`, yang gagal dikompilasi di Python 3.13. Di Colab, pakai versi runtime dengan Python 3.12 (misalnya 2026.07), lalu `pip install --no-deps pyctcdecode pygtrie` dan `pip install https://github.com/kpu/kenlm/archive/master.zip`. Jalankan instalasi di awal sesi, sebelum mengimpor numpy atau pandas. Jika muncul `ImportError` dari numpy setelah instalasi, cukup **Restart session** (paket tetap terpasang).
5. **`predict.py` berhenti dengan `ValueError` jika `--output` berada di luar folder repo** (misalnya di Google Drive). CSV-nya sudah tersimpan sebelum error, tetapi WER/CER ringkas tidak tercetak. Simpan output di dalam repo, lalu salin.
6. Gunakan `--batch-size 4` jika GPU kehabisan memori.

## 9. Pekerjaan berikutnya

1. ~~Tuning dekoding beam + trigram~~ (selesai: α=0,25; β=−0,5 untuk model final). Penalti kata OOV (`unk_score_offset`) belum bisa dituning karena `tune_decoder.py` belum punya opsinya.
2. ~~Fine-tune dari `indonesian-nlp/wav2vec2-indonesian-javanese-sundanese`~~ (selesai, menjadi model final).
3. ~~Analisis kesalahan dengan prediksi model final~~ (selesai, bagian 6).
4. Evaluasi test (Anggota 5) dengan model dan pengaturan dekoding yang sudah dikunci: greedy dan beam + LM, per penutur dan per kelompok.
5. Opsional: ulangi konfigurasi final dengan seed lain untuk angka variansi.
