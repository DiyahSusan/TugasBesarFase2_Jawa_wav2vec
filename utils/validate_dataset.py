from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"File tidak ditemukan: {path}")
    return pd.read_csv(path)


def clean_filename(value: object) -> str:
    name = str(value).strip()
    if not name.lower().endswith(".wav"):
        name += ".wav"
    return os.path.basename(name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validasi dataset ASR K3 + K7.")
    parser.add_argument("--root", default=".", help="Root repository, default: current directory.")
    parser.add_argument("--metadata", default="data/metadata.csv")
    parser.add_argument("--split", default="data/split.csv")
    parser.add_argument("--k3", default="annotation/K3_annotation.csv")
    parser.add_argument("--k7", default="annotation/K7_annotation.csv")
    parser.add_argument("--report-dir", default="derived")
    parser.add_argument("--check-audio", action="store_true",
                        help="Periksa file audio nyata menggunakan soundfile.")
    parser.add_argument("--duration-tolerance", type=float, default=0.05,
                        help="Toleransi timestamp melewati durasi audio (detik).")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    def resolve(value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else root / path

    metadata_path = resolve(args.metadata)
    split_path = resolve(args.split)
    k3_path = resolve(args.k3)
    k7_path = resolve(args.k7)
    report_dir = resolve(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    metadata = read_csv(metadata_path)
    split = read_csv(split_path)
    k3 = read_csv(k3_path)
    k7 = read_csv(k7_path)

    issues: list[dict] = []

    def add(severity: str, code: str, source: str, row: object,
            file_name: object, detail: str) -> None:
        issues.append({
            "severity": severity,
            "code": code,
            "source": source,
            "row": row,
            "file": file_name,
            "detail": detail
        })

    def require(frame: pd.DataFrame, columns: list[str], source: str) -> bool:
        missing = [col for col in columns if col not in frame.columns]
        if missing:
            add("ERROR", "MISSING_COLUMNS", source, "", "", f"Kolom hilang: {missing}")
            return False
        return True

    metadata_ok = require(metadata, [
        "path", "file_asli", "speaker_id", "kelompok", "duration_s", "quality"
    ], str(metadata_path))
    split_ok = require(split, ["path", "speaker_id", "split"], str(split_path))
    k3_ok = require(k3, [
        "file_name", "speaker_id", "start_time", "end_time", "transcript_result"
    ], str(k3_path))
    k7_ok = require(k7, [
        "File", "Speaker", "Start (s)", "End (s)", "Transkrip"
    ], str(k7_path))

    if not all([metadata_ok, split_ok, k3_ok, k7_ok]):
        report = pd.DataFrame(issues)
        report.to_csv(report_dir / "qc_report.csv", index=False, encoding="utf-8-sig")
        raise SystemExit("Validasi dihentikan karena kolom wajib tidak lengkap.")

    # Duplicates and metadata/split coverage.
    for source, frame, key in [
        ("metadata", metadata, "path"),
        ("split", split, "path")
    ]:
        duplicated = frame[frame[key].duplicated(keep=False)]
        for idx, row in duplicated.iterrows():
            add("ERROR", "DUPLICATE_PATH", source, idx + 2, row[key],
                f"Path muncul lebih dari sekali: {row[key]}")

    metadata_paths = set(metadata["path"].astype(str).str.strip())
    split_paths = set(split["path"].astype(str).str.strip())
    for path in sorted(metadata_paths - split_paths):
        add("ERROR", "MISSING_SPLIT", "metadata/split", "", path,
            "Path metadata tidak ditemukan di split.csv.")
    for path in sorted(split_paths - metadata_paths):
        add("ERROR", "ORPHAN_SPLIT", "metadata/split", "", path,
            "Path split tidak ditemukan di metadata.csv.")

    split_map = split.drop_duplicates("path").set_index("path")
    for idx, row in metadata.iterrows():
        path = str(row["path"]).strip()
        if path in split_map.index:
            split_speaker = str(split_map.loc[path, "speaker_id"])
            if str(row["speaker_id"]) != split_speaker:
                add("ERROR", "SPEAKER_MISMATCH", "metadata/split", idx + 2, path,
                    f"metadata={row['speaker_id']}; split={split_speaker}")

    allowed_splits = {"train", "val", "validation", "test"}
    unexpected = sorted(set(split["split"].dropna().astype(str)) - allowed_splits)
    if unexpected:
        add("ERROR", "UNKNOWN_SPLIT", str(split_path), "", "",
            f"Label split tidak dikenal: {unexpected}")

    # Speaker independence.
    split_speaker_sets = {
        name: set(group["speaker_id"].dropna().astype(str))
        for name, group in split.groupby("split")
    }
    split_names = list(split_speaker_sets)
    for i, first in enumerate(split_names):
        for second in split_names[i + 1:]:
            overlap = split_speaker_sets[first] & split_speaker_sets[second]
            if overlap:
                add("ERROR", "SPEAKER_LEAKAGE", str(split_path), "", "",
                    f"Speaker muncul di {first} dan {second}: {sorted(overlap)}")

    # Speaker split summary.
    summary = (
        split.merge(
            metadata[["path", "kelompok"]],
            on="path", how="left", suffixes=("", "_metadata")
        )
        .groupby(["split", "kelompok"], dropna=False)
        .agg(jumlah_file=("path", "nunique"),
             jumlah_speaker=("speaker_id", "nunique"))
        .reset_index()
    )
    summary.to_csv(report_dir / "speaker_split_summary.csv",
                   index=False, encoding="utf-8-sig")

    # Metadata path lookup.
    meta_lookup = {}
    for _, row in metadata.iterrows():
        key = (str(row["kelompok"]).strip(), clean_filename(row["file_asli"]))
        meta_lookup[key] = row

    # Annotation audits.
    annotation_sets = [
        ("K3", k3, "file_name", "speaker_id", "start_time", "end_time",
         "transcript_result", k3_path),
        ("K7", k7, "File", "Speaker", "Start (s)", "End (s)",
         "Transkrip", k7_path)
    ]
    annotated_audio = set()
    for group, frame, file_col, speaker_col, start_col, end_col, text_col, source_path in annotation_sets:
        per_file_intervals = {}
        for idx, row in frame.iterrows():
            filename = clean_filename(row[file_col])
            speaker_short = str(row[speaker_col]).strip()
            key = (group, filename)
            meta_row = meta_lookup.get(key)
            if meta_row is None:
                add("ERROR", "ANNOTATION_NO_METADATA", source_path.name, idx + 2,
                    filename, f"Tidak ada pasangan metadata untuk {group}/{filename}.")
                continue

            annotated_audio.add(str(meta_row["path"]))
            expected_speaker = str(meta_row["speaker_id"]).split("_")[-1]
            if speaker_short != expected_speaker:
                add("ERROR", "ANNOTATION_SPEAKER_MISMATCH", source_path.name, idx + 2,
                    filename, f"Anotasi={speaker_short}; metadata={expected_speaker}")

            try:
                start = float(row[start_col])
                end = float(row[end_col])
                if start < 0 or end <= start:
                    add("ERROR", "INVALID_TIMESTAMP", source_path.name, idx + 2,
                        filename, f"start={start}, end={end}")
                duration = float(meta_row["duration_s"])
                if end > duration + args.duration_tolerance:
                    add("WARNING", "TIMESTAMP_OVERRUN", source_path.name, idx + 2,
                        filename, f"end={end:.3f}s, durasi metadata={duration:.3f}s")
                per_file_intervals.setdefault(filename, []).append((start, end, idx + 2))
            except (TypeError, ValueError):
                add("ERROR", "NON_NUMERIC_TIMESTAMP", source_path.name, idx + 2,
                    filename, "Timestamp tidak dapat dibaca sebagai angka.")

            if pd.isna(row[text_col]) or not str(row[text_col]).strip():
                add("ERROR", "EMPTY_TRANSCRIPT", source_path.name, idx + 2,
                    filename, "Transkripsi kosong.")

            if group == "K7" and ("Seg" in frame.columns) and pd.isna(row.get("Seg")):
                add("WARNING", "MISSING_SEGMENT_NUMBER", source_path.name, idx + 2,
                    filename, "Nomor segmen kosong; segmen tetap dipertahankan.")

        for filename, intervals in per_file_intervals.items():
            intervals.sort(key=lambda item: (item[0], item[1]))
            for previous, current in zip(intervals, intervals[1:]):
                if current[0] < previous[1] - 1e-6:
                    add("WARNING", "TIMESTAMP_OVERLAP", source_path.name, current[2],
                        filename,
                        f"Segmen bertumpang tindih: [{previous[0]:.3f}, {previous[1]:.3f}] "
                        f"dan [{current[0]:.3f}, {current[1]:.3f}].")

    for path in sorted(metadata_paths - annotated_audio):
        add("WARNING", "NO_ANNOTATION", str(metadata_path), "", path,
            "Rekaman metadata tidak memiliki segmen anotasi.")

    def repo_relative_path(path):
        """Mengubah path menjadi relatif terhadap root repository."""
        try:
            return Path(path).resolve().relative_to(root).as_posix()
        except ValueError:
            return Path(path).name


    metadata_label = repo_relative_path(metadata_path)

    if args.check_audio:
        try:
            import soundfile as sf
        except ImportError:
            add("ERROR", "MISSING_SOUNDFILE", "environment", "", "",
                "Install soundfile: pip install soundfile")
        else:
            for idx, row in metadata.iterrows():

                audio_rel = Path(
                    str(row["path"]).replace("\\", "/")
                )

                audio_path = (root / audio_rel).resolve()

                try:
                    audio_path.relative_to(root)
                except ValueError:
                    add(
                        "ERROR", "PATH_OUTSIDE_REPOSITORY",
                        metadata_label, idx + 2,
                        audio_rel.as_posix(),
                        "Audio path berada di luar root repository."
                    )
                    continue

                relative_path = audio_rel.as_posix()

                if not audio_path.exists():
                    add(
                        "ERROR", "AUDIO_NOT_FOUND",
                        metadata_label, idx + 2,
                        relative_path,
                        f"File audio tidak ditemukan: {relative_path}"
                    )
                    continue

                try:
                    info = sf.info(str(audio_path))

                    if info.samplerate != 16000:
                        add(
                            "ERROR", "AUDIO_SAMPLE_RATE",
                            metadata_label, idx + 2,
                            relative_path,
                            f"Sample rate={info.samplerate}, seharusnya 16000."
                        )

                    if info.channels != 1:
                        add(
                            "ERROR", "AUDIO_CHANNELS",
                            metadata_label, idx + 2,
                            relative_path,
                            f"Channels={info.channels}, seharusnya mono (1)."
                        )

                    if info.subtype != "PCM_16":
                        add(
                            "ERROR", "AUDIO_SUBTYPE",
                            metadata_label, idx + 2,
                            relative_path,
                            f"Subtype={info.subtype}, seharusnya PCM_16."
                        )

                    metadata_duration = float(row["duration_s"])

                    if abs(info.duration - metadata_duration) > args.duration_tolerance:
                        add(
                            "WARNING", "AUDIO_DURATION_MISMATCH",
                            metadata_label, idx + 2,
                            relative_path,
                            f"Durasi WAV={info.duration:.3f}s; "
                            f"metadata={metadata_duration:.3f}s."
                        )

                except Exception as exc:
                    add(
                        "ERROR", "AUDIO_READ_ERROR",
                        metadata_label, idx + 2,
                        relative_path,
                        str(exc)
                    )

    report = pd.DataFrame(issues, columns=[
        "severity", "code", "source", "row", "file", "detail"
    ])
    report_path = report_dir / "qc_report.csv"
    report.to_csv(report_path, index=False, encoding="utf-8-sig")

    errors = int((report["severity"] == "ERROR").sum()) if len(report) else 0
    warnings = int((report["severity"] == "WARNING").sum()) if len(report) else 0

    print("=== HASIL VALIDASI DATASET ===")
    print(f"Metadata audio : {len(metadata)}")
    print(f"Anotasi K3     : {len(k3)}")
    print(f"Anotasi K7     : {len(k7)}")
    print(f"Total segmen   : {len(k3) + len(k7)}")
    print(f"Speaker        : {metadata['speaker_id'].nunique()}")
    print(f"ERROR          : {errors}")
    print(f"WARNING        : {warnings}")
    print(f"QC report      : {report_path}")
    print(f"Split summary  : {report_dir / 'speaker_split_summary.csv'}")

    if len(report):
        print("\nRingkasan isu:")
        print(report.groupby(["severity", "code"]).size().to_string())
    else:
        print("Tidak ditemukan masalah pada pemeriksaan CSV.")

    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
