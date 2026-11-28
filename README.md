# Tugas Besar Fase 2 — ASR Bahasa Jawa dengan wav2vec 2.0

Repositori ini berisi pengolahan dataset bersama Kelompok 3 (K3) dan Kelompok 7 (K7), serta pipeline *audio and text preprocessing* untuk eksperimen ASR (*Automatic Speech Recognition*) menggunakan wav2vec 2.0 berbasis CTC. Kode model dan eksperimen training lanjutan dapat dikelola pada modul atau repositori kelompok masing-masing sesuai kesepakatan.

## 1. Ringkasan korpus

| Informasi | K7 | K3 | Total |
|---|---:|---:|---:|
| Penutur | 10 | 10 | 20 |
| File audio | 149 | 178 | 327 |
| Durasi rekaman | ±1,98 jam | ±1,50 jam | ±3,5 jam |
| Segmen pada manifest yang diuji | 825 | 681 | 1.506 |

Spesifikasi audio yang digunakan:

- Format: WAV
- Sample rate: 16.000 Hz
- Channel: mono
- Bit depth sumber: PCM 16-bit
- Waveform yang dikembalikan fungsi preprocessing: `float32`

Pembagian 200 train, 61 validation, dan 66 test pada `split.csv` adalah jumlah **file audio**. Setelah file audio dipetakan ke segmen ujaran pada manifest, jumlah segmennya menjadi:

| Kelompok | Train | Validation (`val`) | Test | Total |
|---|---:|---:|---:|---:|
| K3 | 393 | 109 | 179 | 681 |
| K7 | 459 | 171 | 195 | 825 |
| **Total** | **852** | **280** | **374** | **1.506** |

Pembagian dilakukan berdasarkan file/penutur sesuai `split.csv`. Jangan memindahkan segmen dari satu file atau penutur ke split lain secara terpisah.

## 2. Struktur repositori

Struktur berikut menggambarkan file utama yang digunakan dalam preprocessing. Sesuaikan nama atau lokasi file jika struktur lokal repositori berubah.

```text
TugasBesarFase2_Jawa_wav2vec/
├── annotation/
│   ├── K3_annotation.csv
│   └── K7_annotation.csv
├── data/
│   ├── audio/
│   │   ├── K3/
│   │   │   └── S01/ ... S10/
│   │   └── K7/
│   │       └── S01/ ... S10/
│   ├── metadata.csv
│   └── split.csv
├── derived/
│   ├── manifest.csv
│   └── ... (file turunan lainnya)
├── preprocessing/
│   ├── __init__.py
│   ├── audio.py
│   ├── text.py
│   ├── tokenizer.py
│   ├── dataset.py
│   └── collator.py
├── scripts/
│   ├── build_processor.py
│   └── validation/
│       ├── check_full_pipeline.py
│       └── check_all_batches.py
├── tests/
│   └── test_preprocessing.py
├── artifacts/
│   └── wav2vec2_processor/
├── utils/
│   ├── validate_dataset.py
│   ├── normalize_text.py
│   └── build_manifest.py
├── models/                      # Anggota 3: model dan inferensi
│   ├── config.yaml
│   ├── model.py
│   └── inference.py
├── scripts/model/               # Anggota 3: prediksi, LM, tuning dekoding
│   ├── inspect_forward_pass.py
│   ├── predict.py
│   ├── transcribe.py
│   ├── build_lm.py
│   └── tune_decoder.py
├── evaluation/                  # Anggota 5: WER/CER dan analisis kesalahan
├── pipeline/                    # Anggota 5: pipeline end-to-end
├── notebooks/                   # Anggota 5: evaluasi beam + LM di Colab
├── lm/                          # LM n-gram dari transkrip train
├── results/
│   ├── predictions/             # CSV prediksi per run
│   └── decoding/                # hasil tuning dekoding
├── docs/
│   └── keputusan_model_inferensi.md
├── KESEPAKATAN.md
├── README.md
├── requirements.txt
└── requirements-dev.txt
```

`artifacts/wav2vec2_processor/` merupakan hasil pembuatan tokenizer dan feature extractor. Folder ini dapat disimpan di repository agar kedua kelompok menggunakan konfigurasi yang sama; folder tersebut juga dapat dibuat ulang melalui perintah pada bagian 5.

## 3. File dataset dan manifest

| File | Keterangan |
|---|---|
| `data/metadata.csv` | Metadata per file audio, termasuk path, speaker, kelompok, dialek, topik, durasi, lingkungan, dan kualitas rekaman. |
| `data/split.csv` | Pembagian tetap train/validation/test pada tingkat file audio. |
| `annotation/K3_annotation.csv` | Anotasi/transkripsi kelompok K3. |
| `annotation/K7_annotation.csv` | Anotasi/transkripsi kelompok K7. |
| `derived/manifest.csv` | Daftar segmen ujaran yang menghubungkan path audio, timestamp, transkripsi, kelompok, dan split untuk preprocessing. |

Gunakan `path` sebagai identitas file audio, bukan nama file saja. Nama file yang sama dapat muncul pada kelompok berbeda. `speaker_id` juga menyertakan prefiks kelompok, misalnya `K3_S01` dan `K7_S01`.

Manifest dibuat dari anotasi, metadata, dan pembagian data. Jika anotasi atau metadata diperbarui, buat ulang manifest sebelum menjalankan preprocessing.

## 4. Lingkungan dan instalasi

Disarankan menggunakan virtual environment agar dependensi proyek terpisah dari Python sistem.

```bash
python -m venv .venv
```

Aktifkan environment:

Windows CMD:
```bash
.venv\Scripts\activate
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```

Instal dependensi utama dan dependensi pengujian:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

Versi `transformers` yang digunakan saat pipeline ini diuji adalah **5.23.0**. `requirements.txt` mengunci versi tersebut agar lingkungan anggota kelompok konsisten. Instalasi PyTorch untuk GPU/CUDA dapat perlu disesuaikan dengan perangkat masing-masing; pastikan `import torch` berhasil pada environment yang digunakan.

Periksa instalasi:

```bash
python -c "import torch, transformers, soundfile; print('torch:', torch.__version__); print('transformers:', transformers.__version__); print('soundfile:', soundfile.__version__)"
```

## 5. Menjalankan preprocessing

Jalankan perintah dari root repositori.

### 5.1 Validasi dataset

```bash
python utils/validate_dataset.py --check-audio
```

Validasi ini digunakan untuk memeriksa kondisi dataset dan karakteristik file audio.

### 5.2 Normalisasi anotasi

```bash
python utils/normalize_text.py --input annotation/K3_annotation.csv --column transcript_result --output derived/K3_annotation_normalized.csv

python utils/normalize_text.py --input annotation/K7_annotation.csv --column "Transkrip" --output derived/K7_annotation_normalized.csv
```

Ikuti aturan normalisasi yang disepakati bersama di `KESEPAKATAN.md`. Jangan mengubah ejaan dialek atau isi ucapan secara sepihak.

### 5.3 Membuat atau memperbarui manifest

```bash
python utils/build_manifest.py
```

Ejaan K3 di `annotation/K3_annotation.csv` sudah disesuaikan dengan konvensi K7 memakai tabel `lexicon/k3_spelling_map.csv` (lihat `lexicon/README.md`), sehingga manifest tidak memerlukan langkah tambahan.

Pastikan `derived/manifest.csv` sudah diperbarui sebelum membuat processor atau menjalankan pengujian pipeline.

### 5.4 Membuat tokenizer dan Wav2Vec2 Processor

```bash
python scripts/build_processor.py --manifest derived/manifest.csv --output artifacts/wav2vec2_processor
```

Script ini membangun vocabulary karakter dan menyimpan tokenizer serta konfigurasi feature extractor ke `artifacts/wav2vec2_processor/`.

Tokenizer menggunakan pendekatan character-level CTC. Teks masukan telah dinormalisasi menjadi lowercase; karena itu `do_lower_case` pada tokenizer disetel `False` agar karakter tidak diubah menjadi uppercase dan menjadi `[UNK]`.

### 5.5 Pengujian unit

```bash
python -m pytest -q
```

Pengujian unit yang telah dijalankan menghasilkan **5 passed** pada environment pengembangan.

### 5.6 Pengujian integrasi seluruh dataset dan batch

Simpan skrip pemeriksaan menyeluruh di `scripts/validation/` (lihat daftar file pada struktur repositori), lalu jalankan:

```bash
python scripts/validation/check_full_pipeline.py
python scripts/validation/check_all_batches.py
```

Pengujian integrasi yang dilakukan pada dataset saat ini mencakup:

- K3 train: 393 segmen; validation: 109; test: 179.
- K7 train: 459 segmen; validation: 171; test: 195.
- Pemeriksaan jumlah token `[UNK]`.
- Pemeriksaan kesesuaian hasil decode dengan transkripsi.
- Pemeriksaan waveform finite.
- Pengujian batch melalui DataLoader dan data collator dengan `batch_size=2`.

Hasil pengujian terakhir yang dilaporkan adalah **1.506 segmen lolos pemeriksaan pipeline** dan **756 batch lolos pengujian data collator**. Hasil ini berlaku untuk versi manifest, audio, dan kode yang diuji; jalankan kembali pengujian setelah ada perubahan data atau kode.

## 6. Ringkasan komponen preprocessing

| Komponen | Tanggung jawab |
|---|---|
| `preprocessing/audio.py` | Membaca WAV dan mengambil segmen berdasarkan `start_time` dan `end_time`; memeriksa sample rate, channel, rentang timestamp, dan waveform. Fungsi tidak melakukan resampling atau downmix otomatis. |
| `preprocessing/text.py` | Menangani normalisasi teks sesuai aturan proyek. |
| `preprocessing/tokenizer.py` | Membuat tokenizer karakter untuk CTC dari vocabulary manifest. |
| `preprocessing/dataset.py` | Menghubungkan segmen audio dan transkripsi menjadi sampel dataset. |
| `preprocessing/collator.py` | Melakukan padding waveform dan label dalam batch; padding label menggunakan `-100`. |
| `scripts/build_processor.py` | Membuat dan menyimpan tokenizer serta Wav2Vec2 Processor. |

Catatan teknis:

- Audio yang diproses diharapkan sudah 16 kHz dan mono. Fungsi audio tidak mengubah sample rate atau jumlah channel secara otomatis.
- Selisih timestamp akhir yang sangat kecil dapat ditangani sesuai toleransi yang diterapkan pada `audio.py`. Selisih yang lebih besar tetap memunculkan error dan perlu diperiksa pada anotasi/audio sumber.
- Pastikan `return_attention_mask` dan konfigurasi feature extractor sesuai dengan checkpoint wav2vec 2.0 yang akhirnya dipilih. Konfigurasi tersebut tidak boleh diasumsikan sama untuk semua checkpoint.
- Pengujian preprocessing bukan hasil evaluasi akurasi model. WER/CER baru dihitung setelah model menghasilkan prediksi pada data evaluasi.

## 7. File yang disarankan untuk di-commit

Commit file kode dan konfigurasi yang dibutuhkan agar anggota lain dapat mengulang preprocessing:

- `preprocessing/`
- `scripts/build_processor.py`
- `scripts/validation/` (skrip integrasi yang sudah dirapikan dan dapat dijalankan ulang)
- `tests/`
- `artifacts/wav2vec2_processor/` jika kelompok ingin berbagi processor hasil build yang sama
- `derived/manifest.csv` dan file turunan yang memang dipakai bersama
- anotasi yang telah dikoreksi, misalnya `annotation/K3_annotation.csv`, beserta manifest hasil regenerasinya
- `README.md`, `requirements.txt`, dan `requirements-dev.txt`

Jangan commit file sementara atau hasil lokal yang tidak diperlukan, seperti `.venv/`, `__pycache__/`, `.pytest_cache/`, file `preview_*.wav`, dan skrip diagnosis sekali pakai. Jangan mengunggah ulang dataset audio besar jika file tersebut sudah dikelola pada repository data bersama.

## 8. Catatan pembagian pekerjaan

Pekerjaan preprocessing menyiapkan pasangan waveform dan label yang dapat digunakan tahap pemodelan dan training. Pemilihan checkpoint, konfigurasi fine-tuning, training, decoding prediksi, serta evaluasi WER/CER merupakan tahap berikutnya dan perlu didokumentasikan oleh anggota yang menangani model/training.

## 9. Model dan inferensi (Anggota 3)

Bagian ini menjelaskan cara memakai modul model, menjalankan prediksi, dan membandingkan metode dekoding. Alasan di balik setiap pilihan (checkpoint, konfigurasi, baseline, dekoding) dicatat di `docs/keputusan_model_inferensi.md`.

### 9.1 Komponen

| Komponen | Tanggung jawab |
|---|---|
| `models/config.yaml` | Konfigurasi model: checkpoint, mode pembekuan, pengaturan CTC, dropout, dan masking. |
| `models/model.py` | `build_model(config)` untuk training, `load_model(checkpoint)` untuk inferensi. Menyesuaikan `return_attention_mask` dengan checkpoint. |
| `models/inference.py` | `Transcriber` dan metode dekoding: greedy, beam, serta beam + LM KenLM. Juga pembacaan berkas audio bebas format dan transkripsi rekaman panjang per potongan. |
| `scripts/model/transcribe.py` | Demo: mentranskripsi berkas audio atau ujaran dari manifest dan menampilkannya di terminal. |
| `scripts/model/inspect_forward_pass.py` | Uji coba satu forward pass untuk melihat bentuk tensor dan alur data. |
| `scripts/model/predict.py` | Mentranskripsi satu split manifest dan menyimpan CSV prediksi. |
| `scripts/model/build_lm.py` | Membangun LM n-gram dari transkrip train (butuh KenLM, jalankan di WSL/Linux). |
| `scripts/model/tune_decoder.py` | Membandingkan dekoding dan menuning α/β pada split validation. |

### 9.2 Memakai model dari kode

```python
from models import build_model, load_config

model, processor = build_model(load_config())                  # fine-tuning utama
model, processor = build_model(load_config(freeze="all_but_head"))  # baseline linear probe
```

`model(input_values=..., attention_mask=..., labels=...)` mengembalikan `loss` dan `logits` berbentuk `(batch, frame, 45)`. Batch dari `DataCollatorCTCWithPadding` bisa langsung dimasukkan.

### 9.3 Prediksi pada satu split

Jalankan dari root repositori:

```bash
# Model zero-shot, dekoding greedy
python scripts/model/predict.py \
    --checkpoint indonesian-nlp/wav2vec2-indonesian-javanese-sundanese \
    --split test --output results/predictions/baseline_test_greedy.csv

# Checkpoint hasil fine-tuning
python scripts/model/predict.py --checkpoint checkpoints/<run> \
    --split test --output results/predictions/<run>_test_greedy.csv
```

Opsi yang berguna:

- `--decoder beam` untuk beam search, `--beam-width` untuk lebar beam (bawaan 50).
- `--lm <berkas .bin>` dan `--unigrams <berkas>` untuk beam + LM; `--lm checkpoint` memakai LM bawaan checkpoint Hub.
- `--alpha` dan `--beta` untuk bobot LM dan bonus per kata.
- `--logits-cache results/cache/<nama>.pt` menyimpan keluaran model akustik supaya percobaan dekoding berikutnya tidak menjalankan model lagi.
- `--limit 8` untuk uji cepat pada beberapa segmen.

CSV keluaran berisi `utterance_id, speaker_id, kelompok, dialek, duration_s, reference, prediction`. WER/CER yang dicetak hanya pemeriksaan cepat; angka resmi dihitung oleh skrip evaluasi.

### 9.4 Dekoding dengan LM (WSL/Linux)

Paket `kenlm` tidak bisa dipasang di Windows tanpa kompiler Microsoft C++, jadi pembuatan LM dan dekoding dengan LM dijalankan di WSL. Penyiapan satu kali di Ubuntu:

```bash
sudo apt-get install -y build-essential cmake libboost-program-options-dev libboost-system-dev \
    libboost-thread-dev libboost-test-dev libeigen3-dev zlib1g-dev libbz2-dev liblzma-dev python3-venv

git clone --depth 1 https://github.com/kpu/kenlm.git ~/kenlm
mkdir -p ~/kenlm/build && cd ~/kenlm/build
cmake .. -DCMAKE_BUILD_TYPE=Release && make -j 8 lmplz build_binary

python3 -m venv ~/venvs/asr-lm && . ~/venvs/asr-lm/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "transformers==5.23.0" pandas soundfile pyyaml pytest pyctcdecode \
    https://github.com/kpu/kenlm/archive/master.zip
pip install "numpy>=2.0.2"   # pyctcdecode menurunkan numpy; pandas 3.x butuh numpy 2
```

Setelah itu, dari folder repositori di WSL (`/mnt/c/...`) dengan venv aktif:

```bash
# Pakai cache Hugging Face milik Windows agar model tidak diunduh ulang
export HF_HUB_CACHE=/mnt/c/Users/<user>/.cache/huggingface/hub

# 1. Bangun trigram dari transkrip train
python scripts/model/build_lm.py --order 3

# 2. Tuning α/β pada validation
python scripts/model/tune_decoder.py --checkpoint checkpoints/<run> \
    --lm lm/train_3gram.bin --unigrams lm/train_3gram.unigrams.txt \
    --logits-cache results/cache/<run>_val.pt --output results/decoding/<run>_val.csv

# 3. Pakai α/β terbaik pada test
python scripts/model/predict.py --checkpoint checkpoints/<run> --split test \
    --decoder beam --lm lm/train_3gram.bin --unigrams lm/train_3gram.unigrams.txt \
    --alpha 0.5 --beta 2.0 --output results/predictions/<run>_test_beam_lm.csv
```

LM hanya boleh dibangun dari transkrip train, dan α/β hanya boleh dituning pada validation. Di Windows, `pyctcdecode` tetap bisa dipakai untuk `--decoder beam` tanpa `--lm`.

### 9.5 Demo dan rekaman panjang

`scripts/model/transcribe.py` dipakai untuk demonstrasi: masukkan audio bahasa Jawa, lalu transkripsinya ditampilkan.

```bash
# Berkas audio apa pun: panjang bebas, sample rate bebas, mono/stereo, WAV/FLAC/OGG/MP3
python scripts/model/transcribe.py rekaman.wav --checkpoint checkpoints/<run>

# Ujaran acak dari test, ditampilkan bersama transkrip referensi dan WER/CER-nya
python scripts/model/transcribe.py --random 3 --split test --seed 1 --checkpoint checkpoints/<run>

# Ujaran tertentu dari manifest
python scripts/model/transcribe.py --utterance-id <utterance_id> --checkpoint checkpoints/<run>
```

Opsi dekoding sama dengan `predict.py` (`--decoder`, `--lm`, `--alpha`, `--beta`). Dari kode:

```python
from models.inference import Transcriber
asr = Transcriber.from_pretrained("checkpoints/<run>")
asr.transcribe_file("rekaman.wav")
```

Audio yang bukan 16 kHz mono otomatis dirata-ratakan menjadi mono dan di-resample. Loader dataset (`preprocessing/audio.py`) sengaja tetap ketat dan menolak berkas seperti itu.

Rekaman yang lebih panjang dari 20 detik dipotong menjadi jendela 20 detik yang saling tumpang tindih 2 detik di tiap sisi (`--chunk-s`, `--stride-s`). Frame di daerah tumpang tindih dibuang karena konteksnya kurang, lalu logit sisanya disambung dan didekode sekaligus. Dengan cara ini kata yang terpotong batas jendela tetap dikenali, dan dekoding dengan LM tetap bisa dipakai.

### 9.6 Pengujian

```bash
python -m pytest -q
```

Pengujian model dan inferensi memakai model wav2vec2 kecil yang dibuat secara acak, sehingga berjalan tanpa unduhan. Hasil terakhir untuk seluruh repositori (termasuk pengujian training dan tabel ejaan): **35 passed**.

## 10. Evaluasi dan pipeline end-to-end (Anggota 5)

Hasil WER/CER pada test, analisis kesalahan, dan panduan Colab ada di `docs/hasil_evaluasi.md`.

| Komponen | Keterangan |
|---|---|
| `evaluation/normalize.py` | Normalisasi skoring sesuai `KESEPAKATAN.md` bagian 3. |
| `evaluation/metrics.py` | WER dan CER corpus-level dengan alignment Levenshtein, dicek ulang dengan `jiwer` (`KESEPAKATAN.md` bagian 4). |
| `evaluation/error_analysis.py` | Kata yang sering salah, pasangan substitusi, kata jarang/OOV, filler, batas kata, dan WER/CER per faktor. |
| `evaluation/evaluate.py` | Evaluasi resmi dari CSV prediksi. |
| `evaluation/compare_experiments.py` | Rekap beberapa hasil evaluasi dalam satu CSV. |
| `pipeline/asr_pipeline.py` | Pipeline end-to-end: manifest → audio → model → dekoding → CSV prediksi → evaluasi. |
| `notebooks/beam_lm_evaluation.ipynb` | Evaluasi beam + LM di Google Colab (butuh `kenlm`). |

Semua perintah dijalankan dari root repo:

```bash
# Evaluasi CSV prediksi -> results/evaluation/<nama file>/
python -m evaluation.evaluate --predictions results/predictions/C_idnlp_lr1e-4_reg_ep50_test_greedy.csv

# Pipeline end-to-end (greedy) -> results/predictions/ dan results/evaluation/
python -m pipeline.asr_pipeline --checkpoint <folder model> --name C_idnlp_lr1e-4_reg_ep50 --split test

# Rekap beberapa run
python -m evaluation.compare_experiments results/evaluation/baseline_test_greedy results/evaluation/baseline_test_beam_train3gram results/evaluation/C_idnlp_lr1e-4_reg_ep50_test_greedy results/evaluation/C_idnlp_lr1e-4_reg_ep50_test_beam_train3gram --output results/comparison/test_final.csv

# Pengujian evaluasi dan pipeline
python -m pytest -q tests/test_evaluation.py tests/test_pipeline.py
```

Setiap run menghasilkan 4 CSV di `results/evaluation/<run>/`: `per_factor.csv` (WER/CER total dan per penutur, dialek, kualitas rekaman, dan faktor lain), `utterances.csv` (hasil per ujaran beserta contoh terbaik, median, dan terburuk), `word_errors.csv`, dan `error_pairs.csv`.

---
