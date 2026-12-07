"""Digit conversion between ASCII, Persian (۰-۹) and Arabic-Indic (٠-٩) forms."""

from __future__ import annotations

import re

_ASCII = "0123456789"
_PERSIAN = "۰۱۲۳۴۵۶۷۸۹"
_ARABIC_INDIC = "٠١٢٣٤٥٦٧٨٩"
_PERSIAN_DECIMAL_SEPARATOR = "٫"

_TO_ASCII = str.maketrans(_PERSIAN + _ARABIC_INDIC, _ASCII * 2)
_TO_PERSIAN = str.maketrans(_ASCII, _PERSIAN)
_DECIMAL_POINT = re.compile(r"(?<=\d)\.(?=\d)")


def to_ascii_digits(text: str) -> str:
    """Convert Persian and Arabic-Indic digits to ASCII digits."""
    return text.translate(_TO_ASCII)


def to_persian_digits(text: str) -> str:
    """Convert ASCII digits to Persian digits and decimal points to '٫'."""
    return _DECIMAL_POINT.sub(_PERSIAN_DECIMAL_SEPARATOR, text).translate(_TO_PERSIAN)
