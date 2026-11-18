# Korpus Bahasa Jawa: Data Bersama untuk Tugas Besar Fase 2 (ASR)

Repositori ini hanya berisi **data dan pembagian data** yang dipakai bersama oleh Kelompok 7 (K7) dan Kelompok 3 (K3). Kode pelatihan, model, dan hasil eksperimen dikelola di repositori masing-masing kelompok.

## Ringkasan Korpus

| | K7 | K3 | Total |
|---|---|---|---|
| Penutur | 10 | 10 | 20 |
| File audio | 149 | 178 | 327 |
| Durasi | ±1,98 jam | ±1,50 jam | ±3,5 jam |

Format audio: WAV, 16 kHz, mono, 16-bit.

## Struktur Folder

```
├── README.md
├── KESEPAKATAN.md
├── audio/
│   ├── K7/S01 ... S10/
│   └── K3/S01 ... S10/
├── annotation/
│   ├── K7_annotation.csv
│   └── K3_annotation.csv
├── metadata.csv
└── split.csv
```

## Isi File

| File | Isi |
|---|---|
| `metadata.csv` | Satu baris per file audio. Kolom: `path`, `file_asli`, `speaker_id`, `kelompok`, `gender`, `dialek`, `topic_id`, `topic_name`, `duration_s`, `environment`, `quality`, `catatan`. |
| `split.csv` | Split tetap per file (`path`, `speaker_id`, `split`): train 200, val 61, test 66 file. |

Kunci unik tiap file adalah `path` (misalnya `audio/K7/S01/S01_T01_001.wav`). Jangan memakai nama file saja, karena nama yang sama muncul di K7 dan K3. `speaker_id` berprefiks kelompok (`K7_S01`, `K3_S01`).

Transkrip ada di `annotation/`. Gabungkan dengan `metadata.csv` lewat `path` atau pasangan `kelompok` dan `file_asli`.

# Cara menjalankan utils
1. Cara cek kualitas dataset
```
python utils/validate_dataset.py --check-audio 
```
2. Cara menormalisasi anotasi
```
python utils/normalize_text.py --input annotation/K3_annotation.csv --column transcript_result --output derived/K3_annotation_normalized.csv 

python utils/normalize_text.py --input annotation/K7_annotation.csv --column "Transkrip" --output derived/K7_annotation_normalized.csv   
```
3. Cara membuat manifest, atau update manifest setelah perubahan
```
python utils/build_manifest.py  
```