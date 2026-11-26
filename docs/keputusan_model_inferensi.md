# Keputusan desain: model dan inferensi (Anggota 3)

Dokumen ini mencatat pilihan yang diambil pada modul model dan inferensi beserta alasannya, supaya anggota lain dan laporan akhir memakai dasar yang sama. Cara menjalankan kode ada di README bagian 9.

Status per 25 November 2026: modul model, inferensi, dekoding, dan transkripsi berkas audio (untuk demo) sudah jalan dan teruji. Modul training Anggota 4 sudah memakai `build_model` dari modul ini; seluruh 35 pengujian repositori lulus. Checkpoint hasil fine-tuning belum ada. Semua angka hasil di dokumen ini berasal dari model zero-shot.

Semua hasil sudah dihitung ulang dengan manifest terbaru (commit `b77c59a` ditambah regenerasi manifest untuk perbaikan timestamp K7). Perubahan data dan dampaknya dicatat di bagian 9.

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

LM kita (`lm/train_3gram.bin`) adalah trigram KenLM dari 852 kalimat train: 13.926 token kata dan 2.557 kata unik (sebelum penyesuaian ejaan K3: 2.613). Opsi `--discount_fallback` dipakai karena korpusnya terlalu kecil untuk estimasi diskon Kneser-Ney standar.

### Berkas audio bebas dan rekaman panjang

Demo dan pipeline end-to-end menerima rekaman apa adanya, jadi `load_audio_file` merata-ratakan stereo menjadi mono dan me-resample ke 16 kHz. Resampling memakai FFT dengan numpy: spektrum dipotong atau ditambah nol, sehingga frekuensi di atas batas Nyquist baru dibuang dan tidak menimbulkan aliasing. Cara ini dipilih supaya tidak perlu menambah dependensi (scipy, torchaudio, atau librosa tidak terpasang). Loader dataset milik Anggota 2 tetap ketat dan menolak berkas yang bukan 16 kHz mono, supaya masalah data tidak tersembunyi.

Rekaman di korpus panjangnya hingga sekitar 220 detik. Biaya self-attention naik kuadratik terhadap panjang input, jadi audio panjang dipotong menjadi jendela 20 detik yang tumpang tindih 2 detik di tiap sisi. Frame di daerah tumpang tindih dibuang karena konteksnya kurang, lalu logit yang tersisa disambung dan didekode sebagai satu urutan. Keuntungannya, kata yang terpotong batas jendela tetap dikenali dan dekoding dengan LM tetap bisa dipakai.

Pemeriksaan pada satu berkas test utuh (`K7/S01/S01_T07_002.wav`, 79 detik) dengan model zero-shot:

| Cara | WER | CER |
|---|---:|---:|
| Per segmen anotasi, lalu disambung | 36,4% | 8,9% |
| Berkas utuh, dipotong per jendela | 29,3% | 7,4% |

Pemotongan per jendela tidak merusak hasil. Pada pemeriksaan pertama, segmen ke-9 berkas ini masih bertimestamp rusak (0,14 detik) dan selisihnya lebih besar (per segmen 39,3% / 12,6%). Setelah timestamp diperbaiki, berkas utuh tetap sedikit lebih baik. Dugaan penyebabnya: batas segmen anotasi bisa memotong awal atau akhir kata, dan pada berkas utuh model mendapat konteks lintas segmen. Satu berkas tidak cukup untuk menyimpulkan bahwa transkripsi per jendela lebih baik secara umum. Salinan segmen yang diubah ke 44,1 kHz stereo juga menghasilkan transkrip yang sama persis dengan versi 16 kHz mono.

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
| Semua | 374 | 54,6% | 19,3% |
| K3_S01 (Arekan) | 113 | 63,0% | 23,9% |
| K3_S06 (Mataraman) | 66 | 64,7% | 25,3% |
| K7_S01 (Surakarta-Yogyakarta) | 112 | 33,5% | 8,6% |
| K7_S02 (Surakarta-Yogyakarta) | 83 | 57,6% | 20,7% |

Rata-rata makro per penutur adalah WER 54,7% dan CER 19,6%, praktis sama dengan angka gabungan.

### Perbandingan dekoding pada validation (280 segmen)

| Dekoding | WER | CER |
|---|---:|---:|
| Greedy | 55,12% | 19,77% |
| Beam tanpa LM | 55,00% | 19,75% |
| Beam + LM 4-gram bawaan (α=0,5; β=2,0) | 51,85% | 18,88% |
| Beam + trigram train (α=0,5; β=2,0) | 46,56% | 17,84% |

Grid yang dicoba: α ∈ {0; 0,25; 0,5; 0,75; 1,0; 1,5} dan β ∈ {0; 0,5; 1,0; 2,0; 3,0; 4,0}. Hasil lengkapnya ada di `results/decoding/`. Untuk trigram train, titik terbaik tunggal adalah α=0,75 dan β=4,0 (46,32%), tetapi hanya 0,2 poin lebih baik dan berada di tepi grid. α=0,5 dan β=2,0 dipakai untuk kedua LM karena berada di tengah dataran hasil yang rata, dan supaya kedua LM dibandingkan pada pengaturan yang sama.

### Perbandingan dekoding pada test (374 segmen)

α dan β diambil dari hasil tuning validation tanpa diubah.

| Dekoding | Semua | K3_S01 (Arekan) | K3_S06 (Mataraman) | K7_S01 (Sur.-Yog.) | K7_S02 (Sur.-Yog.) |
|---|---:|---:|---:|---:|---:|
| Greedy | 54,57 / 19,34 | 62,98 / 23,94 | 64,70 / 25,27 | 33,51 / 8,64 | 57,64 / 20,68 |
| Beam tanpa LM | 54,28 / 19,25 | 63,18 / 23,87 | 63,46 / 25,04 | 33,20 / 8,63 | 57,50 / 20,58 |
| Beam + LM 4-gram bawaan | 50,59 / 18,66 | 59,11 / 23,35 | 60,25 / 24,46 | 30,66 / 7,94 | 52,87 / 20,01 |
| Beam + trigram train | **44,67 / 17,40** | 52,07 / 21,66 | 53,62 / 23,12 | 27,34 / 7,62 | 46,30 / 18,37 |

Angka dalam persen, ditulis WER / CER. Rata-rata makro per penutur untuk beam + trigram train adalah 44,83 / 17,69. Berkas prediksinya ada di `results/predictions/baseline_test_*.csv`.

Urutan metode pada test sama dengan pada validation, sehingga pilihan α dan β tidak hanya cocok untuk validation. Trigram train juga menurunkan WER penutur Mataraman dari 64,70% menjadi 53,62%, padahal dialek ini tidak ada di train. Penjelasan yang paling mungkin: LM tetap membantu lewat kosakata umum dan topik pertanyaan yang sama, bukan lewat ciri dialek.

### Contoh hasil pengenalan (test)

Satu ujaran per penutur test, dipilih otomatis: ujaran 6 sampai 10 kata yang berada di tengah daftar segmen penutur tersebut. Angka ditulis WER / CER.

| Ujaran | Referensi | Greedy | Beam + trigram train |
|---|---|---|---|
| `K3_S01_T02_S01_T02_007_Q07_003500_008150` (Arekan) | dadi aku pengin nyuantai ngono sak ben dina kerjoane nyantai | traku pengin nyuwante ono saben dina kerjaan nyantai (70,0 / 23,3) | jareku pengin nyuwante ono saben dina kerjaan nyantai (70,0 / 23,3) |
| `K3_S06_T04_S06_T04_002_Q02_000000_002900` (Mataraman) | terus ceritakna kancaku sing ket cilik ya | terus nritakna kancawaku sing kek cilik ya lak (57,1 / 22,0) | sama dengan greedy |
| `K7_S01_T03_S01_T03_005_044110_048850` (Surakarta-Yogyakarta) | lek baline dhisik aku seneng pangonon sing legi nemen | lek mbalekne ndese aku seneng panganen sing legi nemen (33,3 / 18,9) | sama dengan greedy |
| `K7_S02_T01_S02_T01_003_050590_054500` (Surakarta-Yogyakarta) | kadhang baleni film lawas sing tak senengi | nkatang ya boleni pilim lawas sing tak sendengi (71,4 / 23,8) | kadang ya boleni film lawas sing tak senengi (42,9 / 11,9) |

Contoh terakhir memperlihatkan cara kerja LM: `pilim` dan `sendengi` diganti kata yang ada di data train (`film`, `senengi`). Pada contoh lain LM tidak mengubah apa pun karena kandidat dari model akustik tidak menyediakan kata yang lebih baik.

### Pengaruh variasi ejaan

Ejaan baku bahasa Jawa menulis *a* untuk bunyi [ɔ] (`dina`, `kaya`), sedangkan transkrip asli K3 menulis *o* sesuai bunyinya (`dino`, `koyo`). Transkrip K7 dan model zero-shot memakai ejaan baku. Pada analisis pertama, perbedaan konvensi ini membuat banyak prediksi yang sebenarnya benar dihitung salah.

Kelompok kemudian menyesuaikan ejaan K3 ke konvensi K7 lewat tabel `lexicon/k3_spelling_map.csv` (lihat `lexicon/README.md`). Tabel ini kini diterapkan langsung ke `annotation/K3_annotation.csv`, sehingga `transcript_raw` dan `transcript_norm` di manifest sama-sama memakai ejaan baru; ejaan asli tetap ada di riwayat git. Sebanyak 542 segmen K3 berubah, misalnya `aku teko suroboyo` menjadi `aku teka surabaya`.

Untuk mengukur sisa pengaruh ejaan, WER dihitung ulang setelah *a/o* dianggap huruf yang sama dan *dh/th* disamakan dengan *d/t*, pada referensi maupun prediksi. Dekoding greedy:

| Penutur | Sebelum penyesuaian | Sesudah penyesuaian |
|---|---|---|
| K3_S01 (Arekan) | 68,8 → 61,2 (selisih 7,6) | 63,0 → 61,4 (selisih 1,6) |
| K3_S06 (Mataraman) | 66,7 → 63,3 (selisih 3,4) | 64,7 → 63,1 (selisih 1,6) |
| K7_S01 (Surakarta-Yogyakarta) | 33,8 → 30,7 (selisih 3,1) | 33,5 → 30,3 (selisih 3,2) |
| K7_S02 (Surakarta-Yogyakarta) | 57,6 → 54,1 (selisih 3,5) | 57,6 → 54,1 (selisih 3,5) |
| Semua | 56,7 → 52,1 (selisih 4,6) | 54,6 → 52,1 (selisih 2,5) |

Penyesuaian ejaan menurunkan WER greedy K3_S01 sebanyak 5,8 poin tanpa ada perubahan pada model. Sisa selisih pada K3 tinggal 1,6 poin, yaitu kata yang belum masuk tabel (misalnya `kerjoane` dan `sak ben` pada contoh di atas). Sisa sekitar 3 poin pada K7 bukan masalah transkrip: itu model zero-shot yang menulis ejaan berbeda dari ejaan baku K7, misalnya `kadang` untuk `kadhang`. Angka terlipat ini hanya diagnosis, bukan metrik resmi.

## 8. Temuan untuk laporan

1. Beam search tanpa LM nyaris tidak berpengaruh. Keluaran CTC sangat yakin per frame, sehingga 50 hipotesis berujung pada jawaban yang sama dengan greedy.
2. LM terutama memperbaiki kata, bukan bunyi. Pada validation, WER turun 8,6 poin sedangkan CER hanya 1,9 poin.
3. Trigram kecil dari data sendiri mengalahkan 4-gram bawaan yang jauh lebih besar, karena trigram kita mengenal kosakata Arekan dan Semarangan serta topik rekaman. Catatan jujurnya: semua penutur menjawab pertanyaan elisitasi yang sama, sehingga train dan validation berbagi topik dan frasa. Ini bukan kebocoran, karena tidak ada teks validation di LM, tetapi manfaat LM akan lebih kecil pada ujaran bertopik lain.
4. α punya titik optimum. Nilai 0,25 sampai 0,75 membantu; pada α=1,5 dengan LM bawaan, WER malah lebih buruk dari greedy (60,4% sampai 63,6%, dibanding 55,1%) karena LM mengalahkan bukti akustik.
5. Model zero-shot paling baik pada Surakarta-Yogyakarta, yang paling dekat dengan bahasa Jawa standar, dan jauh lebih buruk pada Arekan dan Mataraman. Contohnya `teka` diprediksi `teku`. Namun, tiap dialek di test hanya diwakili satu atau dua penutur, sehingga efek dialek tidak bisa dipisahkan dari efek penutur. Dua penutur Surakarta-Yogyakarta saja berselisih 24 poin WER.
6. Vocabulary model zero-shot hanya 30 karakter, tanpa angka dan tanpa `è`/`é`. Segmen yang mengandung karakter tersebut tidak mungkin ditranskripsi sempurna oleh model ini.
7. Perbedaan bahasa lisan dan bentuk tulisan terlihat jelas. Sebelum ejaan K3 disesuaikan, ejaan *o* untuk bunyi [ɔ] menyumbang sekitar 4,6 poin WER; sesudahnya tinggal 2,5 poin (bagian 7). Singkatan yang dieja juga gagal, misalnya `itb` diprediksi `letter tletter bletter`.

## 9. Catatan data untuk anggota lain

- Riwayat perubahan data yang memengaruhi hasil di dokumen ini:
  - Penyesuaian ejaan K3 ke konvensi K7 (commit `65f98c0` dan `b77c59a`): 542 segmen K3 berubah pada `transcript_norm` (311 train, 85 validation, 146 test). Timestamp, split, dan `utterance_id` tidak berubah. Commit `2547dec` kemudian menerapkan tabel yang sama langsung ke `annotation/K3_annotation.csv`; hanya `transcript_raw` yang berubah, `transcript_norm` identik, jadi hasil tidak perlu dijalankan ulang.
  - Sinkronisasi perbaikan anotasi K7 dari repo bersama (commit `f2a982a`), dua segmen berubah:
    - `S08_T06_002.wav` segmen 2 (train): transkrip dipotong menjadi `cara sinau ne ketoke gak enek soale ndek arsitektur i awak dewe sinau`, karena sisa kalimatnya sudah ada di segmen 3. LM trigram dibangun ulang (kini 13.926 token, 2.557 kata unik).
    - `S09_T06_001.wav` segmen 2 (validation): akhir segmen 18,55 menjadi 28,55 detik, sehingga `utterance_id` menjadi `K7_S09_T06_S09_T06_001_012520_028550`. Sebelumnya audio 6 detik dinilai dengan transkrip 16 detik.
    - Yang dijalankan ulang: logits validation, tuning α/β untuk kedua LM, dan prediksi test beam + trigram train. WER validation turun sekitar 0,2 poin pada semua metode, pilihan α=0,5 dan β=2,0 tetap, dan WER test beam + trigram train tetap 44,67% (hanya satu prediksi berubah). Prediksi test lain tidak terpengaruh karena tidak ada segmen test yang berubah.
  - Perbaikan timestamp K7 (commit `36d1523`): segmen ke-9 `S01_T07_002.wav` semula 51,98 sampai 52,12 detik (0,14 detik untuk kalimat 6 kata), kini sampai 54,12 detik. Perbaikan ini baru masuk manifest setelah `derived/K7_annotation_normalized.csv` dibuat ulang, karena `utils/build_manifest.py` membaca berkas turunan tersebut, bukan `annotation/` secara langsung. `utterance_id`-nya berubah menjadi `K7_S01_T07_S01_T07_002_051980_054120`. Kini model zero-shot memprediksinya `amarga saka kebanjiran iki jukupa`.
  - Pelajaran untuk semua anggota: setiap kali `annotation/` diubah, jalankan ulang README bagian 5.2 (normalisasi) lalu 5.3 (manifest), dan periksa diff `derived/manifest.csv`.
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
| Cross-review modul training Anggota 4 | Modul sudah ada (`training/train.py`). Pemeriksaan awal: memakai `build_model`/`load_config`, collator Anggota 2, linear probe lewat `freeze=all_but_head`, dan menyimpan processor ke setiap checkpoint sehingga `load_model` bisa langsung memuatnya. Pengujiannya lulus. Review menyeluruh belum dilakukan. |
| Struktur repositori (`models/model.py`, `models/inference.py`) | Sesuai contoh di DOCX bagian 5. |
| Kontrak interface (DOCX bagian 4) | Menerima kolom manifest Anggota 1 dan processor Anggota 2; menyediakan interface model, konfigurasi, dan fungsi prediksi ke Anggota 4 dan 5; CSV prediksi memuat `utterance_id, reference, prediction` untuk Anggota 5. |

### Ketentuan PDF yang menyangkut modul ini

| Ketentuan | Status |
|---|---|
| wav2vec 2.0: pretrained self-supervised, fine-tuning dengan CTC (bagian 3) | Model, CTC head, dan pipeline training siap. Fine-tuning, yang menurut PDF adalah eksperimen utama, belum dijalankan (butuh GPU). |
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
- Cross-review menyeluruh `training/train.py` milik Anggota 4.
- Menyiapkan demo presentasi dengan `scripts/model/transcribe.py` memakai checkpoint terbaik.
- Konvensi angka sudah diputuskan: angka ditulis sebagai kata. Jika transkrip masih memuat angka, Anggota 1 atau 2 mengubahnya di anotasi lalu membuat ulang manifest; setelah itu LM, tuning α/β, dan prediksi test dijalankan ulang (README bagian 9.4). Angka 0 sampai 9 di vocabulary processor akan menjadi kelas yang tidak terpakai; menghapusnya keputusan Anggota 2. Keputusan ini dan penyesuaian ejaan K3 (`lexicon/`) sebaiknya dicatat di `KESEPAKATAN.md` bagian 3.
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
