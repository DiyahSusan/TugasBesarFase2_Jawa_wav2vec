from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from normalize_text import normalize_text


def require_columns(frame: pd.DataFrame, required: list[str], filename: str) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            f"{filename}: kolom wajib tidak ditemukan: {missing}. "
            f"Kolom tersedia: {list(frame.columns)}"
        )


def clean_filename(value: object) -> str:
    name = str(value).strip()
    if not name.lower().endswith(".wav"):
        name += ".wav"
    return os.path.basename(name)


def seconds_to_id(value: float) -> str:
    return f"{int(round(float(value) * 1000)):06d}"


def safe_int(value: object):
    if pd.isna(value):
        return pd.NA
    return int(value)


def load_spelling_map(path: Path) -> dict[str, str]:
    """Baca tabel ejaan hasil review (lexicon/k3_spelling_map.csv) menjadi {kata_k3: kata_baru}.

    keputusan: "ya" -> pakai kolom usulan, "ganti:<kata>" -> pakai <kata>,
    "tidak" atau kosong -> kata dibiarkan.
    """
    table = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    require_columns(table, ["kata_k3", "usulan", "keputusan"], str(path))

    mapping: dict[str, str] = {}
    for row_number, row in table.iterrows():
        source = normalize_text(row["kata_k3"])
        decision = row["keputusan"].strip().lower()
        if decision in ("", "tidak"):
            continue
        if decision == "ya":
            target = row["usulan"]
        elif decision.startswith("ganti:"):
            target = row["keputusan"].strip()[len("ganti:"):]
        else:
            raise ValueError(f"{path} baris {row_number + 2}: keputusan tidak dikenal '{row['keputusan']}'")

        # Target dinormalisasi dengan aturan yang sama agar tidak muncul huruf kapital/tanda baca.
        target = normalize_text(target)
        if not source or not target:
            raise ValueError(f"{path} baris {row_number + 2}: kata_k3 atau kata pengganti kosong")
        if source in mapping:
            raise ValueError(f"{path}: kata_k3 '{source}' muncul lebih dari sekali")
        if target != source:
            mapping[source] = target

    # Pemetaan diterapkan satu kali; target yang juga dipetakan berarti tabel belum konsisten.
    chained = {source: target for source, target in mapping.items() if target in mapping}
    if chained:
        raise ValueError(f"{path}: kata pengganti juga dipetakan lagi: {chained}")
    return mapping


def apply_spelling_map(text: str, mapping: dict[str, str]) -> str:
    """Ganti kata per kata pada teks yang sudah dinormalisasi."""
    return " ".join(mapping.get(token, token) for token in text.split())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gabungkan metadata, split, dan anotasi K3/K7 menjadi manifest.csv."
    )
    parser.add_argument("--metadata", default="data/metadata.csv")
    parser.add_argument("--split", default="data/split.csv")
    parser.add_argument("--k3", default="derived/K3_annotation_normalized.csv")
    parser.add_argument("--k7", default="derived/K7_annotation_normalized.csv")
    parser.add_argument("--output", default="derived/manifest.csv")
    parser.add_argument("--spelling-map", default="lexicon/k3_spelling_map.csv",
                        help="Tabel penyesuaian ejaan K3 ke konvensi K7 (lihat lexicon/README.md).")
    parser.add_argument("--no-spelling-map", action="store_true",
                        help="Buat manifest dengan ejaan K3 asli, tanpa tabel ejaan.")
    args = parser.parse_args()

    metadata_path, split_path = Path(args.metadata), Path(args.split)
    k3_path, k7_path = Path(args.k3), Path(args.k7)
    for path in [metadata_path, split_path, k3_path, k7_path]:
        if not path.exists():
            raise SystemExit(f"File sumber tidak ditemukan: {path}")

    # Ejaan K3 disesuaikan hanya di transcript_norm; transcript_raw tetap teks asli anotasi.
    spelling_map: dict[str, str] = {}
    if not args.no_spelling_map:
        spelling_path = Path(args.spelling_map)
        if not spelling_path.exists():
            raise SystemExit(
                f"Tabel ejaan tidak ditemukan: {spelling_path}. "
                "Gunakan --no-spelling-map untuk memakai ejaan asli."
            )
        spelling_map = load_spelling_map(spelling_path)
    changed_tokens = 0
    changed_segments = 0

    metadata = pd.read_csv(metadata_path)
    split = pd.read_csv(split_path)
    k3 = pd.read_csv(k3_path)
    k7 = pd.read_csv(k7_path)

    require_columns(metadata, [
        "path", "file_asli", "speaker_id", "kelompok", "gender", "dialek",
        "topic_id", "duration_s", "environment", "quality"
    ], str(metadata_path))
    require_columns(split, ["path", "speaker_id", "split"], str(split_path))
    require_columns(k3, [
        "file_name", "speaker_id", "topic_id", "question_id", "segment",
        "language", "dialect", "start_time", "end_time", "transcript_result",
        "quality", "events", "annotator", "additional_notes"
    ], str(k3_path))
    require_columns(k7, [
        "File", "Seg", "Start (s)", "End (s)", "Transkrip", "Speaker",
        "Language", "Topic", "Event Label", "Catatan"
    ], str(k7_path))

    # Validasi kunci sumber sebelum merge.
    if metadata["path"].duplicated().any():
        duplicates = metadata.loc[metadata["path"].duplicated(False), "path"].tolist()[:10]
        raise ValueError(f"metadata.csv memiliki path duplikat, contoh: {duplicates}")
    if split["path"].duplicated().any():
        duplicates = split.loc[split["path"].duplicated(False), "path"].tolist()[:10]
        raise ValueError(f"split.csv memiliki path duplikat, contoh: {duplicates}")

    metadata = metadata.copy()
    split = split.copy()
    metadata["path"] = metadata["path"].astype(str).str.strip()
    split["path"] = split["path"].astype(str).str.strip()

    missing_in_split = sorted(set(metadata["path"]) - set(split["path"]))
    extra_in_split = sorted(set(split["path"]) - set(metadata["path"]))
    if missing_in_split or extra_in_split:
        raise ValueError(
            "Path metadata.csv dan split.csv tidak cocok. "
            f"Tidak ada di split: {missing_in_split[:5]}; "
            f"Tidak ada di metadata: {extra_in_split[:5]}"
        )

    split_lookup = split.set_index("path")["split"]
    speaker_lookup = split.set_index("path")["speaker_id"].astype(str)
    metadata["split"] = metadata["path"].map(split_lookup)
    split_speaker = metadata["path"].map(speaker_lookup).astype(str)
    if not (metadata["speaker_id"].astype(str) == split_speaker).all():
        bad = metadata.loc[
            metadata["speaker_id"].astype(str) != split_speaker,
            ["path", "speaker_id"]
        ].head(5)
        raise ValueError(f"speaker_id metadata dan split tidak cocok:\n{bad}")

    metadata["file_key"] = metadata["file_asli"].map(clean_filename)
    metadata["group_key"] = metadata["kelompok"].astype(str).str.strip()
    metadata["speaker_short"] = (
        metadata["speaker_id"].astype(str).str.strip().str.split("_").str[-1]
    )

    # Setiap pasangan kelompok + nama file harus menunjuk tepat satu rekaman metadata.
    meta_key = ["group_key", "file_key"]
    if metadata.duplicated(meta_key).any():
        raise ValueError("Kombinasi kelompok + file_asli tidak unik di metadata.csv.")
    metadata_lookup = metadata.set_index(meta_key, drop=False)

    rows: list[dict] = []

    def metadata_for(group: str, filename: object, speaker_short: object) -> pd.Series:
        key = (group, clean_filename(filename))
        if key not in metadata_lookup.index:
            raise ValueError(
                f"Anotasi tidak ditemukan di metadata: kelompok={group}, file={key[1]}"
            )
        meta_row = metadata_lookup.loc[key]
        expected_speaker = str(meta_row["speaker_short"]).strip()
        actual_speaker = str(speaker_short).strip()
        if expected_speaker != actual_speaker:
            raise ValueError(
                f"Speaker tidak cocok untuk {group}/{key[1]}: "
                f"annotation={actual_speaker}, metadata={expected_speaker}"
            )
        return meta_row

    # K3 annotations.
    for row_number, annotation in k3.iterrows():
        meta_row = metadata_for("K3", annotation["file_name"], annotation["speaker_id"])
        start = float(annotation["start_time"])
        end = float(annotation["end_time"])
        topic = str(annotation["topic_id"]).strip()
        speaker_short = str(annotation["speaker_id"]).strip()
        file_name = clean_filename(annotation["file_name"])
        stem = Path(file_name).stem
        question_id = safe_int(annotation["question_id"])
        segment_number = safe_int(annotation["segment"])
        transcript_norm = normalize_text(annotation["transcript_result"])
        if spelling_map:
            changes = sum(token in spelling_map for token in transcript_norm.split())
            changed_tokens += changes
            changed_segments += changes > 0
            transcript_norm = apply_spelling_map(transcript_norm, spelling_map)

        utterance_id = (
            f"K3_{speaker_short}_{topic}_{stem}_Q{int(question_id):02d}_"
            f"{seconds_to_id(start)}_{seconds_to_id(end)}"
        )
        rows.append({
            "utterance_id": utterance_id,
            "audio_path": meta_row["path"],
            "start_time": start,
            "end_time": end,
            "segment_duration_s": end - start,
            "transcript_raw": str(annotation["transcript_result"]),
            "transcript_norm": transcript_norm,
            "speaker_id": meta_row["speaker_id"],
            "kelompok": meta_row["kelompok"],
            "dialek": meta_row["dialek"],
            "annotation_dialect": annotation["dialect"],
            "language": annotation["language"],
            "topic_id": topic,
            "question_id": question_id,
            "segment_number": segment_number,
            "split": meta_row["split"],
            "quality": meta_row["quality"],
            "annotation_quality": annotation["quality"],
            "environment": meta_row["environment"],
            "gender": meta_row["gender"],
            "audio_duration_s": meta_row["duration_s"],
            "events": annotation["events"],
            "annotator": annotation["annotator"],
            "annotation_notes": annotation["additional_notes"],
            "source_annotation_file": k3_path.name,
            "source_file_name": annotation["file_name"]
        })

    # K7 annotations.
    for row_number, annotation in k7.iterrows():
        meta_row = metadata_for("K7", annotation["File"], annotation["Speaker"])
        start = float(annotation["Start (s)"])
        end = float(annotation["End (s)"])
        topic = str(annotation["Topic"]).strip()
        speaker_short = str(annotation["Speaker"]).strip()
        file_name = clean_filename(annotation["File"])
        stem = Path(file_name).stem
        segment_number = safe_int(annotation["Seg"])

        utterance_id = (
            f"K7_{speaker_short}_{topic}_{stem}_"
            f"{seconds_to_id(start)}_{seconds_to_id(end)}"
        )
        rows.append({
            "utterance_id": utterance_id,
            "audio_path": meta_row["path"],
            "start_time": start,
            "end_time": end,
            "segment_duration_s": end - start,
            "transcript_raw": str(annotation["Transkrip"]),
            "transcript_norm": normalize_text(annotation["Transkrip"]),
            "speaker_id": meta_row["speaker_id"],
            "kelompok": meta_row["kelompok"],
            "dialek": meta_row["dialek"],
            "annotation_dialect": "",
            "language": annotation["Language"],
            "topic_id": topic,
            "question_id": pd.NA,
            "segment_number": segment_number,
            "split": meta_row["split"],
            "quality": meta_row["quality"],
            "annotation_quality": pd.NA,
            "environment": meta_row["environment"],
            "gender": meta_row["gender"],
            "audio_duration_s": meta_row["duration_s"],
            "events": annotation["Event Label"],
            "annotator": pd.NA,
            "annotation_notes": annotation["Catatan"],
            "source_annotation_file": k7_path.name,
            "source_file_name": annotation["File"]
        })

    manifest = pd.DataFrame(rows)

    # Pertahankan ID yang mudah dibaca; tambahkan suffix hanya bila ada benturan ID.
    duplicate_mask = manifest["utterance_id"].duplicated(keep=False)
    if duplicate_mask.any():
        for index in manifest.index[duplicate_mask]:
            source = manifest.at[index, "source_annotation_file"]
            source_row = index + 1
            manifest.at[index, "utterance_id"] = (
                f"{manifest.at[index, 'utterance_id']}_R{source_row:04d}"
            )

    if manifest["utterance_id"].duplicated().any():
        raise ValueError("utterance_id masih duplikat setelah penanganan benturan ID.")
    if manifest["audio_path"].isna().any() or manifest["split"].isna().any():
        raise ValueError("Ada segmen yang tidak memiliki audio_path atau split.")
    if manifest["transcript_raw"].isna().any():
        raise ValueError("Ada segmen yang tidak memiliki transkripsi.")

    manifest["question_id"] = pd.to_numeric(
        manifest["question_id"], errors="coerce"
    ).astype("Int64")
    manifest["segment_number"] = pd.to_numeric(
        manifest["segment_number"], errors="coerce"
    ).astype("Int64")

    manifest = manifest.sort_values(
        ["kelompok", "speaker_id", "topic_id", "source_file_name", "start_time", "end_time"],
        kind="stable"
    ).reset_index(drop=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output, index=False, encoding="utf-8-sig")

    print(f"Manifest berhasil dibuat: {output}")
    print(f"Total segmen: {len(manifest):,}")
    print(f"ID unik: {manifest['utterance_id'].nunique():,}")
    if spelling_map:
        print(
            f"Ejaan K3: {len(spelling_map)} kata dipetakan dari {args.spelling_map}; "
            f"{changed_tokens:,} token diubah di {changed_segments:,} segmen"
        )
    else:
        print("Ejaan K3: asli (tanpa tabel ejaan)")
    print("\nJumlah segmen per kelompok:")
    print(manifest.groupby("kelompok").size().to_string())
    print("\nJumlah segmen per split:")
    print(manifest.groupby("split").agg(
        segmen=("utterance_id", "size"),
        speaker=("speaker_id", "nunique")
    ).to_string())
    missing_segment = int(manifest["segment_number"].isna().sum())
    print(f"\nSegmen tanpa nomor: {missing_segment}")
    overruns = manifest[
        manifest["end_time"] > manifest["audio_duration_s"] + 0.05
    ]
    print(f"Timestamp melewati durasi metadata (>0.05 s): {len(overruns)}")
    if len(overruns):
        print("Periksa kembali baris-baris tersebut; script tidak mengoreksinya otomatis.")


if __name__ == "__main__":
    main()
