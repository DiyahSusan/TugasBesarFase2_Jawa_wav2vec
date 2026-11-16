from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

APOSTROPHES = {"'", "’"}


def normalize_text(text: object) -> str:
    """Normalisasi satu transkripsi tanpa mengubah ejaan/dialek atau digit."""
    if text is None:
        return ""
    # Tangani NaN dari pandas tanpa mewajibkan pandas di modul ini.
    try:
        if text != text:  # NaN
            return ""
    except Exception:
        pass

    value = str(text).lower()
    output = []
    for char in value:
        if char in APOSTROPHES:
            output.append(char)
        elif unicodedata.category(char).startswith("P"):
            # Ganti tanda baca dengan spasi agar dua kata tidak tergabung.
            output.append(" ")
        else:
            output.append(char)

    return re.sub(r"\s+", " ", "".join(output)).strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalisasi kolom transkripsi pada file CSV."
    )
    parser.add_argument("--input", help="CSV sumber, misalnya annotation.csv")
    parser.add_argument("--column", default="transcript_raw",
                        help="Kolom teks yang dinormalisasi (default: transcript_raw)")
    parser.add_argument("--output", help="CSV keluaran. Jika kosong, gunakan <nama>_normalized.csv.")
    parser.add_argument("--text", help="Normalisasi satu teks langsung dari command line.")
    args = parser.parse_args()

    if args.text is not None:
        print(normalize_text(args.text))
        return

    if not args.input:
        parser.error("Gunakan --input FILE.csv atau --text 'teks'.")

    try:
        import pandas as pd
    except ImportError as exc:
        raise SystemExit("Pandas belum terpasang. Jalankan: pip install pandas") from exc

    source = Path(args.input)
    if not source.exists():
        raise SystemExit(f"File tidak ditemukan: {source}")

    frame = pd.read_csv(source)
    if args.column not in frame.columns:
        raise SystemExit(
            f"Kolom '{args.column}' tidak ditemukan. Kolom tersedia: {list(frame.columns)}"
        )

    frame["transcript_norm"] = frame[args.column].map(normalize_text)
    destination = Path(args.output) if args.output else source.with_name(
        source.stem + "_normalized.csv"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False, encoding="utf-8-sig")
    print(f"Disimpan: {destination}")
    print(f"Baris diproses: {len(frame)}")


if __name__ == "__main__":
    main()
