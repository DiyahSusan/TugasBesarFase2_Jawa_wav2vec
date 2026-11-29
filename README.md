# Tugas Besar Fase 2 — ASR Bahasa Jawa dengan wav2vec 2.0

Repositori ini berisi implementasi sistem *Automatic Speech Recognition* (ASR) untuk mengenali ujaran Bahasa Jawa menggunakan wav2vec 2.0 dengan pendekatan *Connectionist Temporal Classification* (CTC). Sistem mencakup persiapan data, preprocessing audio dan transkripsi, fine-tuning model, inferensi, serta evaluasi menggunakan Word Error Rate (WER) dan Character Error Rate (CER).

## 1. Ringkasan Dataset

Dataset gabungan terdiri atas Kelompok 3 (K3) dan Kelompok 7 (K7).

| Informasi | K3 | K7 | Total |
|---|---:|---:|---:|
| Penutur | 10 | 10 | 20 |
| File audio | 178 | 149 | 327 |
| Segmen ujaran | 681 | 825 | 1.506 |

Pembagian segmen berdasarkan manifest:

| Kelompok | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| K3 | 393 | 109 | 179 | 681 |
| K7 | 459 | 171 | 195 | 825 |
| **Total** | **852** | **280** | **374** | **1.506** |

Audio yang digunakan memiliki format WAV, sample rate 16.000 Hz, satu channel (mono), dan sumber PCM 16-bit. Pembagian data bersifat *speaker-independent* dan mengikuti `data/split.csv`.

## 2. Instalasi

Disarankan menggunakan Python virtual environment.

```bash
python -m venv .venv
```

Aktifkan environment pada Windows CMD:

```bash
.venv\Scripts\activate
```

Atau pada Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Instal dependensi:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Untuk memasang dependensi pengujian:

```bash
python -m pip install -r requirements-dev.txt
```

Versi `transformers` yang digunakan pada pengembangan adalah `5.23.0`. Instalasi PyTorch dapat disesuaikan dengan perangkat dan dukungan CUDA yang digunakan.

Periksa instalasi:

```bash
python -c "import torch, transformers, soundfile; print('torch:', torch.__version__); print('transformers:', transformers.__version__); print('soundfile:', soundfile.__version__)"
```

Jalankan perintah selanjutnya dari direktori root repository.

## 3. Menjalankan Preprocessing

### 3.1 Validasi Dataset

Untuk memeriksa metadata, anotasi, pembagian data, dan berkas audio:

```bash
python utils/validate_dataset.py --check-audio
```

Perintah ini membutuhkan folder `data/` yang telah disiapkan secara lokal.

### 3.2 Normalisasi Transkripsi

Jika ingin membentuk ulang data transkripsi ternormalisasi, jalankan:

```bash
python utils/normalize_text.py --input annotation/K3_annotation.csv --column transcript_result --output derived/K3_annotation_normalized.csv

python utils/normalize_text.py --input annotation/K7_annotation.csv --column Transkrip --output derived/K7_annotation_normalized.csv
```

Normalisasi mencakup penggunaan huruf kecil, penanganan tanda baca, dan perapian spasi. Ejaan transkripsi mengikuti anotasi dan kesepakatan dataset.

### 3.3 Membuat Manifest

Setelah berkas normalisasi tersedia dan folder metadata serta split sudah disiapkan, jalankan:

```bash
python utils/build_manifest.py
```

Manifest disimpan pada `derived/manifest.csv`. Berkas ini menghubungkan setiap segmen ujaran dengan path audio, timestamp, transkripsi, kelompok, dan split.

### 3.4 Membuat Tokenizer dan Wav2Vec2 Processor

Repository telah menyediakan processor pada `artifacts/wav2vec2_processor/`. Jika perlu membuat ulang processor berdasarkan manifest, jalankan:

```bash
python scripts/build_processor.py --manifest derived/manifest.csv --output artifacts/wav2vec2_processor
```

Tokenizer menggunakan vocabulary berbasis karakter untuk CTC dengan pemisah kata `|`. Teks masukan telah dinormalisasi menjadi huruf kecil, sehingga `do_lower_case` pada tokenizer disetel `False`.

### 3.5 Menjalankan Pengujian Preprocessing

Jalankan unit test:

```bash
python -m pytest -q tests/test_preprocessing.py
```

Untuk menguji seluruh segmen dan seluruh batch, siapkan folder `data/` terlebih dahulu, kemudian jalankan:

```bash
python scripts/validation/check_full_pipeline.py
python scripts/validation/check_all_batches.py
```

Pengujian integrasi yang telah dilakukan mencakup 1.506 segmen K3 dan K7 serta 756 batch dengan `batch_size=2`. Pemeriksaan meliputi token `[UNK]`, kesesuaian hasil decoding dengan transkripsi, validitas waveform, dan pembentukan batch.

## 4. Training Model

Konfigurasi model terdapat pada `models/config.yaml`, sedangkan konfigurasi training terdapat pada `training/config.yaml`.

Untuk menjalankan training menggunakan konfigurasi bawaan:

```bash
python training/train.py
```

Untuk memberikan nama eksperimen dan mengubah parameter tertentu melalui command line:

```bash
python training/train.py --run-name eksperimen-lr3e4 --set training.learning_rate=3e-4
```

Untuk melanjutkan training dari checkpoint terakhir pada folder run yang sama:

```bash
python training/train.py --run-name eksperimen-lr3e4 --resume
```

Pengaturan utama training dapat diubah pada `training/config.yaml`, antara lain:

- `run_name`: nama eksperimen.
- `output_root`: direktori penyimpanan checkpoint dan hasil training.
- `data.group`: kelompok yang digunakan; `null` berarti data K3 dan K7 digabung.
- `training.learning_rate`: learning rate.
- `training.num_train_epochs`: jumlah epoch.
- `training.per_device_train_batch_size`: ukuran batch training.
- `training.gradient_accumulation_steps`: jumlah akumulasi gradien.

Hasil training disimpan pada direktori `checkpoints/<run_name>/` secara default. Folder checkpoint model tidak disertakan dalam arsip repository, sehingga model perlu dilatih terlebih dahulu atau menggunakan checkpoint yang telah disediakan secara terpisah.

## 5. Inferensi dan Transkripsi

### 5.1 Prediksi pada Satu Split

Untuk menghasilkan prediksi pada split test menggunakan checkpoint model:

```bash
python scripts/model/predict.py --checkpoint checkpoints/<nama-run> --split test --output results/predictions/prediksi_test.csv
```

Ganti `checkpoints/<nama-run>` dengan lokasi checkpoint yang digunakan. Pilihan split adalah `train`, `val`, atau `test`.

Untuk uji cepat pada sejumlah segmen:

```bash
python scripts/model/predict.py --checkpoint checkpoints/<nama-run> --split test --limit 10 --output results/predictions/prediksi_sample.csv
```

### 5.2 Transkripsi Berkas Audio

Untuk mentranskripsikan berkas audio secara langsung:

```bash
python scripts/model/transcribe.py rekaman.wav --checkpoint checkpoints/<nama-run>
```

Program juga dapat mengambil ujaran secara acak dari manifest:

```bash
python scripts/model/transcribe.py --random 3 --split test --seed 1 --checkpoint checkpoints/<nama-run>
```

Untuk memilih ujaran tertentu berdasarkan `utterance_id`:

```bash
python scripts/model/transcribe.py --utterance-id <utterance_id> --checkpoint checkpoints/<nama-run>
```

## 6. Evaluasi WER dan CER

Untuk menghitung WER dan CER serta menghasilkan analisis kesalahan dari CSV prediksi:

```bash
python -m evaluation.evaluate --predictions results/predictions/prediksi_test.csv
```

Hasil evaluasi disimpan pada `results/evaluation/`. Berkas hasil mencakup:

- `per_factor.csv`: ringkasan WER dan CER berdasarkan faktor data.
- `utterances.csv`: hasil evaluasi pada setiap ujaran.
- `word_errors.csv`: ringkasan kesalahan pada tingkat kata.
- `error_pairs.csv`: pasangan kesalahan substitusi dan kesalahan batas kata.

Untuk membandingkan beberapa hasil eksperimen:

```bash
python -m evaluation.compare_experiments results/evaluation/nama-run-1 results/evaluation/nama-run-2 --output results/comparison/perbandingan.csv
```

## 7. Menjalankan Pipeline End-to-End

Pipeline end-to-end menjalankan inferensi pada satu split, menyimpan hasil prediksi, lalu menghitung WER dan CER.

Contoh menggunakan greedy decoding:

```bash
python -m pipeline.asr_pipeline --checkpoint checkpoints/<nama-run> --name eksperimen-final --split test
```

Hasil prediksi disimpan pada `results/predictions/`, sedangkan hasil evaluasi disimpan pada `results/evaluation/`.

Untuk menggunakan beam search dengan language model trigram yang tersedia:

```bash
python -m pipeline.asr_pipeline --checkpoint checkpoints/<nama-run> --name eksperimen-final --split test --decoder beam --lm lm/train_3gram.bin --unigrams lm/train_3gram.unigrams.txt --alpha 0.25 --beta -0.5
```

Penggunaan KenLM untuk decoding dengan language model memerlukan dependensi KenLM dan lingkungan yang mendukungnya. Petunjuk evaluasi beam + LM melalui Google Colab tersedia pada `notebooks/beam_lm_evaluation.ipynb`.

## 8. Pengujian Seluruh Program

Untuk menjalankan seluruh unit test:

```bash
python -m pytest -q
```

Pengujian mencakup preprocessing, model, training, inferensi, pipeline, evaluasi, dan penyesuaian ejaan.

## 9. Direktori Hasil

| Direktori | Isi |
|---|---|
| `artifacts/wav2vec2_processor/` | Vocabulary, tokenizer, dan konfigurasi processor. |
| `checkpoints/` | Checkpoint dan hasil training model. Dibuat ketika training dijalankan atau disediakan secara terpisah. |
| `lm/` | Berkas language model n-gram dan daftar unigram. |
| `results/predictions/` | CSV hasil prediksi model. |
| `results/decoding/` | Hasil eksperimen dan tuning decoding. |
| `results/evaluation/` | Hasil evaluasi WER/CER dan analisis kesalahan. |
| `results/comparison/` | Rekap perbandingan hasil eksperimen. |

## 10. Dokumentasi Tambahan

- `KESEPAKATAN.md`: kesepakatan format audio, pembagian data, normalisasi skoring, dan metrik evaluasi.
- `docs/keputusan_model_inferensi.md`: keputusan konfigurasi model dan inferensi.
- `docs/hasil_training.md`: ringkasan eksperimen dan hasil training.
- `docs/hasil_evaluasi.md`: hasil evaluasi dan analisis kesalahan.
- `lexicon/README.md`: penjelasan tabel penyesuaian ejaan transkripsi K3.
- `notebooks/beam_lm_evaluation.ipynb`: notebook evaluasi beam search dengan language model di Google Colab.
