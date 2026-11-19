from __future__ import annotations

import re
import unicodedata


APOSTROPHES = {"'", "’"}


def normalize_transcript(text: object) -> str:
    """Apply the current shared transcript normalization convention.

    - lowercase
    - remove punctuation (replace with spaces so words do not merge)
    - preserve apostrophes
    - collapse repeated whitespace

    Digits are intentionally left unchanged. If both groups later agree to
    spell out numbers, update the source annotations and this policy together.
    Dialect words and spelling are not standardized or rewritten here.
    """
    if text is None:
        return ""
    try:
        if text != text:  # handles float NaN without importing pandas
            return ""
    except Exception:
        pass

    value = unicodedata.normalize("NFC", str(text)).lower()
    output: list[str] = []
    for char in value:
        if char in APOSTROPHES:
            output.append(char)
        elif unicodedata.category(char).startswith("P"):
            output.append(" ")
        else:
            output.append(char)

    return re.sub(r"\s+", " ", "".join(output)).strip()
