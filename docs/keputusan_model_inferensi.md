# Keputusan desain: model dan inferensi (Anggota 3)

Dokumen ini mencatat pilihan yang diambil pada modul model dan inferensi beserta alasannya, supaya anggota lain dan laporan akhir memakai dasar yang sama. Cara menjalankan kode ada di README bagian 9.

Status per 22 November 2026: modul model, inferensi, dekoding, dan transkripsi berkas audio (untuk demo) sudah jalan dan teruji (24 pengujian lulus). Model hasil fine-tuning belum ada karena masih menunggu modul training (Anggota 4). Semua angka hasil di dokumen ini berasal dari model zero-shot.

## 1. Checkpoint pretrained

| Peran | Checkpoint | Alasan |
|---|---|---|
| Model utama yang di-fine-tune | `facebook/wav2vec2-xls-r-300m` | Pretrained multibahasa (128 bahasa), ukuran 300 juta parameter muat di GPU T4 Colab dengan fp16, dan dipakai oleh Arisaputra dkk. (2024) untuk bahasa Jawa. |
| Pembanding zero-shot | `indonesian-nlp/wav2vec2-indonesian-javanese-sundanese` | Sudah di-fine-tune untuk ASR bahasa Indonesia, Jawa, dan Sunda (Common Voice, OpenSLR, Magic Data), sehingga bisa langsung mentranskripsi tanpa dilatih ulang. Repositorinya juga menyertakan LM 4-gram. |

Kandidat yang tidak dipakai:

- `facebook/mms-1b-all`: 1 miliar parameter, terlalu berat untuk sumber daya kelompok, dan berlisensi nonkomersial.
- `johaness14/wav2vec2-jv-*`: aksesnya dibatasi (gated).
- `cahya/wav2vec2-large-xlsr-javanese`: dari 2021 dan tidak lagi diperbarui.

Sesuai `KESEPAKATAN.md` bagian 4, K3 dan K7 boleh memakai checkpoint berbeda; checkpoint ini adalah pilihan kelompok kita.

## 2. Strategi baseline

XLS-R-300m polos tidak dipakai sebagai baseline "sebelum fine-tuning". Model ini hanya dilatih secara self-supervised pada audio tanpa label, jadi belum punya lapisan keluaran ke huruf. Saat dimuat sebagai `Wav2Vec2ForCTC`, lapisan `lm_head` diinisialisasi acak dan keluarannya tidak bermakna. Uji coba di `scripts/model/inspect_forward_pass.py` memperlihatkan hal ini: kalimat "halo jenengku muhammad raihan ..." diprediksi menjadi `pmpmpmpmpmbmpm...`, dengan WER sekitar 100%.

Sebagai gantinya ada dua baseline:

1. **Linear probe**: XLS-R dibekukan seluruhnya dan hanya `lm_head` yang dilatih (`freeze: all_but_head`). Hasilnya menunjukkan seberapa jauh representasi pretrained saja bisa dipakai, dibanding fine-tuning penuh.
2. **Zero-shot**: model `indonesian-nlp` dipakai langsung pada data uji kita, tanpa pelatihan.

Perbandingan yang direncanakan untuk laporan:

| Run | Model | Status |
|---|---|---|
| A | Zero-shot `indonesian-nlp` | Selesai (bagian 7) |
| B | XLS-R-300m, linear probe | Menunggu training |
| C | XLS-R-300m, fine-tuning (`freeze: feature_encoder`) | Menunggu training |

## 3. Konfigurasi model

Semua nilai ada di `models/config.yaml`. Hiperparameter training (learning rate, batch size, epoch) bukan bagian dari berkas ini; itu wewenang Anggota 4.

| Parameter | Nilai | Alasan |
|---|---|---|
| `vocab_size` | 45 | Diambil dari processor Anggota 2: 43 token di `vocab.json` ditambah `<s>` dan `</s>` yang ditambahkan tokenizer. Dua token terakhir tidak pernah muncul di label, jadi model belajar untuk tidak memprediksinya. |
| `pad_token_id` | 42 (`[PAD]`) | Di Hugging Face, token pad juga berfungsi sebagai blank CTC. |
| `ctc_loss_reduction` | `mean` | Loss dirata-rata per batch, mengikuti tutorial XLS-R Hugging Face. |
| `ctc_zero_infinity` | `true` | Segmen yang jumlah framenya lebih sedikit dari jumlah hurufnya menghasilkan loss tak hingga; opsi ini mengubahnya menjadi nol supaya training tidak rusak. |
| Dropout (semua) | 0,0 | Nilai awal dari tutorial XLS-R. Menaikkan ke 0,1 layak dicoba karena datanya hanya sekitar 3,5 jam. |
| `mask_time_prob` | 0,05 | Masking ala SpecAugment pada fitur encoder, hanya aktif saat training. |
| `gradient_checkpointing` | `true` | Menghemat memori GPU dengan biaya waktu komputasi. |

### Mode pembekuan parameter

| `freeze` | Parameter yang dilatih | Kegunaan |
|---|---|---|
| `feature_encoder` (bawaan) | 311,3 juta dari 315,5 juta | Fine-tuning utama: CNN dibekukan, Transformer dan `lm_head` dilatih. |
| `all_but_head` | 0,046 juta | Baseline linear probe. |
| `none` | 315,5 juta | Melatih semuanya; jarang membantu pada data sekecil ini. |

### Attention mask

XLS-R memakai `feat_extract_norm = "layer"` sehingga perlu `attention_mask` agar padding dalam batch diabaikan. Processor dari Anggota 2 menyimpan `return_attention_mask: false`. Tanpa mask, logit untuk ujaran yang lebih pendek dalam satu batch bergeser hingga 0,32 karena model ikut memperhatikan padding.

Perbaikannya ada di `models/model.py`: `build_model` dan `load_model` menyalakan `return_attention_mask` jika checkpoint memakai layer norm, dan mematikannya untuk checkpoint ber-group norm (misalnya wav2vec2-base) yang memang tidak boleh menerima mask. Collator Anggota 2 mengikuti nilai ini secara otomatis, jadi kodenya tidak perlu diubah.

## 4. Antarmuka antarmodul

Untuk training (Anggota 4):

```python
from models import build_model, load_config
model, processor = build_model(load_config())          # atau load_config(freeze="all_but_head")
out = model(input_values=..., attention_mask=..., labels=...)
out.loss, out.logits                                    # logits: (batch, frame, 45)
```

Untuk inferensi dan evaluasi (Anggota 3 dan 5):

```python
from models.inference import Transcriber, DecodingConfig
asr = Transcriber.from_pretrained("checkpoints/<run>")  # folder lokal atau id Hugging Face Hub
asr.transcribe(waveform)                                # numpy float32 16 kHz -> str
```

Untuk pipeline end-to-end dan demo (Anggota 5):

```python
asr.transcribe_file("rekaman.wav")    # berkas audio panjang bebas -> str
```

`scripts/model/predict.py` menghasilkan CSV dengan kolom `utterance_id, speaker_id, kelompok, dialek, duration_s, reference, prediction`. Referensi dan prediksi sama-sama dinormalisasi dengan `preprocessing.text.normalize_transcript`. WER/CER yang dicetak skrip ini hanya pemeriksaan cepat; angka resmi berasal dari skrip evaluasi Anggota 5.

## 5. Dekoding

Satu frame keluaran mewakili 20 ms audio (stride CNN 320 sampel pada 16 kHz). Ada tiga metode:

| Metode | Kelebihan | Kekurangan |
|---|---|---|
| Greedy | Sederhana, cepat, tanpa dependensi tambahan, deterministik. | Tidak mengenal kata, sehingga salah eja dan salah pemenggalan kata lolos. |
| Beam tanpa LM | Mudah ditambahkan lewat `pyctcdecode`. | Pada CTC hasilnya hampir sama dengan greedy karena distribusi per frame sangat tajam. |
| Beam + LM n-gram | Penurunan WER terbesar; memperbaiki ejaan dan pemenggalan kata. | Perlu teks untuk membangun LM, perlu tuning α dan β, lebih lambat, dan `kenlm` tidak bisa dipasang di Windows biasa. |

Aturan yang dipegang:

- LM hanya dibangun dari transkrip **train**. Transkrip validation dan test tidak boleh masuk karena akan membocorkan jawaban.
- α (bobot LM) dan β (bonus per kata) dituning pada split **validation**, lalu dipakai apa adanya pada test.
- Pada greedy, frame milik padding dibuang sebelum didekode (`Transcriber` menghitung jumlah frame asli dari panjang sampel), supaya ujung ujaran pendek dalam batch tidak menghasilkan huruf liar.

LM kita (`lm/train_3gram.bin`) adalah trigram KenLM dari 852 kalimat train: 13.940 token kata dan 2.613 kata unik. Opsi `--discount_fallback` dipakai karena korpusnya terlalu kecil untuk estimasi diskon Kneser-Ney standar.

### Berkas audio bebas dan rekaman panjang

Demo dan pipeline end-to-end menerima rekaman apa adanya, jadi `load_audio_file` merata-ratakan stereo menjadi mono dan me-resample ke 16 kHz. Resampling memakai FFT dengan numpy: spektrum dipotong atau ditambah nol, sehingga frekuensi di atas batas Nyquist baru dibuang dan tidak menimbulkan aliasing. Cara ini dipilih supaya tidak perlu menambah dependensi (scipy, torchaudio, atau librosa tidak terpasang). Loader dataset milik Anggota 2 tetap ketat dan menolak berkas yang bukan 16 kHz mono, supaya masalah data tidak tersembunyi.

Rekaman di korpus panjangnya hingga sekitar 220 detik. Biaya self-attention naik kuadratik terhadap panjang input, jadi audio panjang dipotong menjadi jendela 20 detik yang tumpang tindih 2 detik di tiap sisi. Frame di daerah tumpang tindih dibuang karena konteksnya kurang, lalu logit yang tersisa disambung dan didekode sebagai satu urutan. Keuntungannya, kata yang terpotong batas jendela tetap dikenali dan dekoding dengan LM tetap bisa dipakai.

Pemeriksaan pada satu berkas test utuh (`K7/S01/S01_T07_002.wav`, 79 detik) dengan model zero-shot:

| Cara | WER | CER |
|---|---:|---:|
| Per segmen anotasi, lalu disambung | 39,3% | 12,6% |
| Berkas utuh, dipotong per jendela | 29,3% | 7,4% |

Pemotongan per jendela tidak merusak hasil. Selisih yang besar sebagian berasal dari segmen bertimestamp rusak (0,14 detik) yang ada di berkas ini: per segmen, audionya tidak pernah sampai ke model, sedangkan pada berkas utuh ucapannya terdengar. Satu berkas tidak cukup untuk menyimpulkan bahwa transkripsi per jendela lebih baik secara umum. Salinan segmen yang diubah ke 44,1 kHz stereo juga menghasilkan transkrip yang sama persis dengan versi 16 kHz mono.

## 6. Lingkungan, versi, dan sumber

Spesifikasi tugas (bagian 5A) meminta nama model, versi, sumber unduhan, dan konfigurasi dicantumkan.

### Model pretrained

| Model | Revisi (commit Hub) | Sumber |
|---|---|---|
| `facebook/wav2vec2-xls-r-300m` | `1a640f32ac3e39899438a2931f9924c02f080a54` | https://huggingface.co/facebook/wav2vec2-xls-r-300m |
| `indonesian-nlp/wav2vec2-indonesian-javanese-sundanese` | `e5e699fa5aa5bdce999276a90a29589587b58ac9` | https://huggingface.co/indonesian-nlp/wav2vec2-indonesian-javanese-sundanese |

Konfigurasi XLS-R ada di `models/config.yaml`. Model zero-shot dipakai dengan processor dan vocabulary bawaannya (30 karakter), tanpa perubahan konfigurasi; dekodingnya dijelaskan di bagian 5.

### Pustaka

| Pustaka | Versi | Kegunaan |
|---|---|---|
| PyTorch | 2.15.0 (CPU) | Komputasi model |
| Hugging Face Transformers | 5.23.0 | `Wav2Vec2ForCTC`, `Wav2Vec2Processor` |
| pyctcdecode | 0.5.0 | Beam search CTC |
| KenLM | commit `36d1523` dari https://github.com/kpu/kenlm, binding Python 0.2.0 | Membangun dan membaca LM n-gram |
| NumPy | 2.5.5 | Resampling FFT, operasi array |
| pandas | 3.1.1 (Windows), 3.0.6 (WSL) | Manifest dan CSV hasil |
| soundfile | 0.14.0 | Membaca berkas audio |
| PyYAML | 6.0.4 | Membaca `config.yaml` |

### Kode dan ide dari sumber luar

Tidak ada kode yang disalin dari repositori lain. Beberapa ide dan nilai awal diambil dari sumber berikut:

- Nilai awal `config.yaml` (dropout 0,0; `mask_time_prob` 0,05; `ctc_loss_reduction` mean; pembekuan feature encoder) mengikuti blog Hugging Face *Fine-tuning XLS-R for multi-lingual ASR with Transformers*.
- Pemotongan rekaman panjang dengan jendela tumpang tindih mengikuti gagasan *chunking with stride* pada pipeline ASR Hugging Face (blog *Making automatic speech recognition work on large files with Wav2Vec2 in Transformers*), ditulis ulang supaya bisa dipakai bersama dekoding beam + LM milik kita.
- Alur pembuatan LM KenLM dan pemakaiannya dengan pyctcdecode mengikuti blog Hugging Face *Boosting Wav2Vec2 with n-grams in Transformers*.

### Lingkungan kerja

- Windows `.venv`: semua modul jalan, termasuk greedy dan beam tanpa LM.
- `kenlm` gagal dipasang di Windows karena butuh kompiler Microsoft C++. Dekoding dengan LM dan pembuatan LM (`lmplz`) dijalankan di WSL Ubuntu 24.04. KenLM dikompilasi di `~/kenlm/build/bin` dan venv Linux ada di `~/venvs/asr-lm`. Keduanya membaca berkas repositori yang sama lewat `/mnt/c/...`.
- `pyctcdecode` 0.5.0 mencantumkan `numpy<2`, tetapi `pandas` 3.x butuh `numpy>=2`. Memasang `pyctcdecode` sempat menurunkan numpy dan merusak pandas. Solusinya, pasang ulang `numpy>=2.0.2` setelah `pyctcdecode`. pip akan memberi peringatan konflik versi, tetapi dekoding berjalan normal dan semua pengujian lulus.
- Laptop Anggota 3 hanya punya CPU. Training perlu GPU (Colab atau Kaggle).

## 7. Hasil sementara (model zero-shot)

### Per penutur pada test, dekoding greedy

| Subset | Segmen | WER | CER |
|---|---:|---:|---:|
| Semua | 374 | 56,7% | 20,1% |
| K3_S01 (Arekan) | 113 | 68,8% | 25,8% |
| K3_S06 (Mataraman) | 66 | 66,7% | 26,1% |
| K7_S01 (Surakarta-Yogyakarta) | 112 | 33,8% | 9,0% |
| K7_S02 (Surakarta-Yogyakarta) | 83 | 57,6% | 20,7% |

Rata-rata makro per penutur adalah WER 56,7% dan CER 20,4%, praktis sama dengan angka gabungan.

### Perbandingan dekoding pada validation (280 segmen)

| Dekoding | WER | CER |
|---|---:|---:|
| Greedy | 56,75% | 20,73% |
| Beam tanpa LM | 56,69% | 20,72% |
| Beam + LM 4-gram bawaan (α=0,5; β=2,0) | 53,62% | 19,85% |
| Beam + trigram train (α=0,5; β=2,0) | 49,24% | 19,03% |

Hasil grid lengkap ada di `results/decoding/`. Untuk trigram train, α=0,75 dengan β=4,0 memberi 49,18%, setara dalam batas derau; α=0,5 dan β=2,0 dipilih karena berada di tengah dataran hasil yang rata.

### Perbandingan dekoding pada test (374 segmen)

α dan β diambil dari hasil tuning validation tanpa diubah.

| Dekoding | Semua | K3_S01 (Arekan) | K3_S06 (Mataraman) | K7_S01 (Sur.-Yog.) | K7_S02 (Sur.-Yog.) |
|---|---:|---:|---:|---:|---:|
| Greedy | 56,72 / 20,12 | 68,80 / 25,78 | 66,67 / 26,08 | 33,82 / 9,04 | 57,64 / 20,68 |
| Beam tanpa LM | 56,39 / 20,02 | 68,93 / 25,70 | 65,32 / 25,87 | 33,51 / 9,03 | 57,50 / 20,58 |
| Beam + LM 4-gram bawaan | 52,80 / 19,55 | 65,18 / 25,43 | 62,11 / 25,56 | 30,97 / 8,34 | 52,87 / 20,01 |
| Beam + trigram train | **47,18 / 18,24** | 58,07 / 23,57 | 56,42 / 24,05 | 27,88 / 8,12 | 46,65 / 18,35 |

Angka dalam persen, ditulis WER / CER. Berkas prediksinya ada di `results/predictions/baseline_test_*.csv`.

Urutan metode pada test sama dengan pada validation, sehingga pilihan α dan β tidak hanya cocok untuk validation. Trigram train juga menurunkan WER penutur Mataraman dari 66,67% menjadi 56,42%, padahal dialek ini tidak ada di train. Penjelasan yang paling mungkin: LM tetap membantu lewat kosakata umum dan topik pertanyaan yang sama, bukan lewat ciri dialek.

### Contoh hasil pengenalan (test)

Satu ujaran per penutur test, dipilih otomatis: ujaran 6 sampai 10 kata yang berada di tengah daftar segmen penutur tersebut. Angka ditulis WER / CER.

| Ujaran | Referensi | Greedy | Beam + trigram train |
|---|---|---|---|
| `K3_S01_T02_S01_T02_007_Q07_003500_008150` (Arekan) | dadi aku pengin nyuantai ngono sak ben dino kerjoane nyantai | traku pengin nyuwante ono saben dina kerjaan nyantai (80,0 / 25,0) | jareku pengin nyuwante ono saben dina kerjaan nyantai (80,0 / 25,0) |
| `K3_S06_T04_S06_T04_002_Q02_000000_002900` (Mataraman) | terus ceritakno koncoku sing ket cilik ya | terus nritakna kancawaku sing kek cilik ya lak (57,1 / 29,3) | sama dengan greedy |
| `K7_S01_T03_S01_T03_005_044110_048850` (Surakarta-Yogyakarta) | lek baline dhisik aku seneng pangonon sing legi nemen | lek mbalekne ndese aku seneng panganen sing legi nemen (33,3 / 18,9) | sama dengan greedy |
| `K7_S02_T01_S02_T01_003_050590_054500` (Surakarta-Yogyakarta) | kadhang baleni film lawas sing tak senengi | nkatang ya boleni pilim lawas sing tak sendengi (71,4 / 23,8) | kadang ya boleni film lawas sing tak senengi (42,9 / 11,9) |

Contoh terakhir memperlihatkan cara kerja LM: `pilim` dan `sendengi` diganti kata yang ada di data train (`film`, `senengi`). Pada contoh lain LM tidak mengubah apa pun karena kandidat dari model akustik tidak menyediakan kata yang lebih baik.

### Pengaruh variasi ejaan

Banyak "kesalahan" pada contoh di atas sebenarnya beda konvensi ejaan, bukan salah dengar: `dino` dan `dina`, `ceritakno` dan `nritakna`, `kerjoane` dan `kerjaan`, serta pemenggalan `sak ben` dan `saben`. Ejaan baku bahasa Jawa menulis *a* untuk bunyi [ɔ], sedangkan sebagian transkrip kita (terutama K3) menulis *o* sesuai bunyinya. Model zero-shot dilatih dengan ejaan baku.

Untuk mengukurnya, WER dihitung ulang setelah *a/o* dianggap huruf yang sama dan *dh/th* disamakan dengan *d/t*, pada referensi maupun prediksi:

| Dekoding | Semua | K3_S01 | K3_S06 | K7_S01 | K7_S02 |
|---|---:|---:|---:|---:|---:|
| Greedy | 56,7 → 52,1 | 68,8 → 61,2 | 66,7 → 63,3 | 33,8 → 30,7 | 57,6 → 54,1 |
| Beam + trigram train | 47,2 → 43,1 | 58,1 → 51,4 | 56,4 → 53,1 | 27,9 → 25,2 | 46,6 → 43,5 |

Variasi ejaan sendiri menyumbang sekitar 4 sampai 5 poin WER, paling besar pada penutur Arekan. Angka ini hanya diagnosis dan **bukan** metrik resmi. `KESEPAKATAN.md` menetapkan ejaan dialek tidak diseragamkan, jadi menormalkan ejaan untuk skoring adalah keputusan bersama K3 dan K7. Untuk model hasil fine-tuning, efek ini diperkirakan mengecil karena model belajar langsung dari ejaan transkrip kita.

## 8. Temuan untuk laporan

1. Beam search tanpa LM nyaris tidak berpengaruh. Keluaran CTC sangat yakin per frame, sehingga 50 hipotesis berujung pada jawaban yang sama dengan greedy.
2. LM terutama memperbaiki kata, bukan bunyi. Pada validation, WER turun 7,5 poin sedangkan CER hanya 1,7 poin.
3. Trigram kecil dari data sendiri mengalahkan 4-gram bawaan yang jauh lebih besar, karena trigram kita mengenal kosakata Arekan dan Semarangan serta topik rekaman. Catatan jujurnya: semua penutur menjawab pertanyaan elisitasi yang sama, sehingga train dan validation berbagi topik dan frasa. Ini bukan kebocoran, karena tidak ada teks validation di LM, tetapi manfaat LM akan lebih kecil pada ujaran bertopik lain.
4. α punya titik optimum. Nilai 0,25 sampai 0,75 membantu; pada α=1,5 WER malah lebih buruk dari greedy (64,6% pada LM bawaan) karena LM mengalahkan bukti akustik.
5. Model zero-shot paling baik pada Surakarta-Yogyakarta, yang paling dekat dengan bahasa Jawa standar, dan jauh lebih buruk pada Arekan dan Mataraman. Contohnya `suroboyo` menjadi `surabaya` dan `teko` menjadi `teku`. Namun, tiap dialek di test hanya diwakili satu atau dua penutur, sehingga efek dialek tidak bisa dipisahkan dari efek penutur. Dua penutur Surakarta-Yogyakarta saja berselisih 24 poin WER.
6. Vocabulary model zero-shot hanya 30 karakter, tanpa angka dan tanpa `è`/`é`. Segmen yang mengandung karakter tersebut tidak mungkin ditranskripsi sempurna oleh model ini.
7. Perbedaan bahasa lisan dan bentuk tulisan terlihat jelas: ejaan *o* untuk bunyi [ɔ] dan pemenggalan seperti `sak ben` dan `saben` menyumbang sekitar 4 sampai 5 poin WER (bagian 7). Singkatan yang dieja juga gagal, misalnya `itb` diprediksi `iletter tletter bletter`.

## 9. Catatan data untuk anggota lain

- Segmen `K7_S01_T07_S01_T07_002_051980_052120` (test) berdurasi 0,14 detik tetapi transkripnya `amarga saka kebanjiran iki cukup parah`. Kemungkinan besar timestamp salah ketik di anotasi K7. Segmen ini akan selalu dihitung salah. Perlu dicek Anggota 1 atau kelompok K7.
- Dialek Mataraman hanya muncul di test (7,2 menit) dan tidak ada sama sekali di train. Model fine-tuning tidak akan pernah mendengar dialek ini, jadi wajar jika penutur tersebut tetap paling buruk. Split tidak diubah sesuai `KESEPAKATAN.md`; temuan ini dilaporkan sebagai keterbatasan.
- Distribusi menit audio per dialek dan split:

| Dialek | Train | Validation | Test |
|---|---:|---:|---:|
| Arekan | 33,1 | 0 | 11,6 |
| Mataraman | 0 | 0 | 7,2 |
| Semarangan | 20,9 | 17,2 | 0 |
| Jawa Timur | 9,0 | 0 | 0 |
| Surakarta-Yogyakarta | 32,2 | 24,8 | 22,4 |
| Tidak dicatat | 19,7 | 0 | 0 |

## 10. Kesesuaian dengan spesifikasi dan pembagian tugas

Dicek terhadap spesifikasi IF4071 Fase 2 (PDF) dan dokumen pembagian tugas (DOCX).

### Tugas Anggota 3 menurut DOCX

| Tugas | Status |
|---|---|
| Mempelajari arsitektur model pretrained | Bahan ada di bagian Referensi; pemahaman tetap tanggung jawab tiap anggota. |
| Menentukan konfigurasi model dan library | Selesai (bagian 3 dan 6). |
| Wrapper model untuk modul training | Selesai: `build_model`, `load_model`. |
| Baseline inference dengan pretrained model | Zero-shot selesai. Linear probe menunggu training. |
| Strategi decoding atau generation | Selesai: greedy, beam, beam + LM, dengan tuning pada validation. |
| Input audio menghasilkan transkripsi lewat interface yang disepakati | Selesai: `Transcriber.transcribe`, `transcribe_file`, `predict.py`, `transcribe.py`. |
| Memimpin satu eksperimen (perbandingan decoding atau baseline pretrained) | Selesai untuk model zero-shot; diulang pada model hasil fine-tuning. |
| Cross-review modul training Anggota 4 | Belum, modulnya belum ada. |
| Struktur repositori (`models/model.py`, `models/inference.py`) | Sesuai contoh di DOCX bagian 5. |
| Kontrak interface (DOCX bagian 4) | Menerima kolom manifest Anggota 1 dan processor Anggota 2; menyediakan interface model, konfigurasi, dan fungsi prediksi ke Anggota 4 dan 5; CSV prediksi memuat `utterance_id, reference, prediction` untuk Anggota 5. |

### Ketentuan PDF yang menyangkut modul ini

| Ketentuan | Status |
|---|---|
| wav2vec 2.0: pretrained self-supervised, fine-tuning dengan CTC (bagian 3) | Model dan CTC head siap. Fine-tuning, yang menurut PDF adalah eksperimen utama, menunggu Anggota 4. |
| Data WAV 16 kHz mono 16-bit, split speaker-independent (bagian 4) | Dipakai apa adanya dari Anggota 1 dan 2. Dicek: 12 penutur train, 4 validation, 4 test, tanpa tumpang tindih. |
| Menjelaskan arsitektur, library, konfigurasi, decoding, dan inferensi (bagian 5A) | Bagian 1 sampai 6 dokumen ini. |
| Mencantumkan nama model, versi, sumber unduhan, konfigurasi, dan sumber kode luar (bagian 5A) | Bagian 6. |
| Tidak hanya menjalankan demo tanpa eksperimen sendiri (bagian 5A) | Eksperimen decoding sendiri dengan tuning di validation dan evaluasi di test (bagian 7). |
| Perbandingan pretrained dan hasil fine-tuning (bagian 5B) | Run A selesai; run B dan C menunggu training. |
| WER dan CER, contoh hasil pengenalan, analisis kesalahan (bagian 5C) | WER/CER cepat dan contoh ada di bagian 7. Angka resmi dan analisis kesalahan lengkap dikerjakan Anggota 5. |
| Kode inferensi atau decoding (bagian 6) | `models/inference.py`, `scripts/model/`. |
| Pretrained tanpa fine-tuning sebagai pembanding: cantumkan nama dan konfigurasi (bagian 6) | Bagian 1 dan 6. |
| Demonstrasi: memasukkan audio bahasa daerah dan menampilkan transkripsi (bagian 8) | `scripts/model/transcribe.py`. |

## 11. Pekerjaan berikutnya

- Menerima checkpoint dari Anggota 4, lalu menjalankan `predict.py` dan `tune_decoder.py` untuk run B dan C. α dan β perlu dituning ulang karena model yang lebih yakin biasanya butuh α lebih kecil.
- Cross-review modul training Anggota 4 setelah tersedia.
- Menyiapkan demo presentasi dengan `scripts/model/transcribe.py` memakai checkpoint terbaik.
- Mengusulkan ke K3 dan K7 dua keputusan yang masih terbuka di `KESEPAKATAN.md`: penulisan angka (bagian 3 nomor 4) dan apakah variasi ejaan *a/o* diseragamkan untuk skoring.
- Opsional: LM dari train ditambah teks bahasa Jawa eksternal (misalnya Wikipedia bahasa Jawa) untuk menguji LM yang tidak sebidang topik dengan data rekaman.

## Referensi

- Baevski, A., Zhou, H., Mohamed, A., & Auli, M. (2020). wav2vec 2.0: A framework for self-supervised learning of speech representations. NeurIPS. arXiv:2006.11477.
- Babu, A., dkk. (2021). XLS-R: Self-supervised cross-lingual speech representation learning at scale. arXiv:2111.09296.
- Conneau, A., dkk. (2020). Unsupervised cross-lingual representation learning for speech recognition (XLSR). arXiv:2006.13979.
- Graves, A., Fernández, S., Gomez, F., & Schmidhuber, J. (2006). Connectionist temporal classification. ICML.
- Hannun, A. (2017). Sequence modeling with CTC. Distill. https://distill.pub/2017/ctc/
- Arisaputra, P., Handoyo, A. T., & Zahra, A. (2024). XLS-R deep learning model for multilingual ASR on low-resource languages: Indonesian, Javanese, and Sundanese. arXiv:2401.06832.
- Heafield, K. (2011). KenLM: Faster and smaller language model queries. Workshop on Statistical Machine Translation. https://github.com/kpu/kenlm
- pyctcdecode (Kensho Technologies). https://github.com/kensho-technologies/pyctcdecode
- Model: https://huggingface.co/facebook/wav2vec2-xls-r-300m
- Model: https://huggingface.co/indonesian-nlp/wav2vec2-indonesian-javanese-sundanese
- Hugging Face blog, Fine-tuning XLS-R for multi-lingual ASR with Transformers. https://huggingface.co/blog/fine-tune-xlsr-wav2vec2
- Hugging Face blog, Boosting Wav2Vec2 with n-grams in Transformers. https://huggingface.co/blog/wav2vec2-with-ngram
- Hugging Face blog, Making automatic speech recognition work on large files with Wav2Vec2 in Transformers. https://huggingface.co/blog/asr-chunking
