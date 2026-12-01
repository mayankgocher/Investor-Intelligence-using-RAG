"""Deterministic number parsing for Indian financial statements.

The LLM copies values exactly as printed; this code does all the arithmetic:
- Indian digit grouping: 10,75,675
- negatives in brackets: (1,246) -> -1246; a dash means zero
- unit conversion to Rs crore: lakh / 100, million / 10, billion x 100, thousand / 10,000
"""

import re

_DASHES = {"-", "–", "—", "‑", "nil", "Nil"}


def parse_indian_number(text: str) -> float | None:
    """'10,75,675' -> 1075675.0, '(1,246)' -> -1246.0, '-' -> 0.0. None if not a number."""
    if text is None:
        return None
    s = re.sub(r"[*_`₹]|<[^>]+>", "", str(text)).strip()
    s = re.sub(r"^(rs\.?|inr)\s*", "", s, flags=re.IGNORECASE)
    if s in _DASHES:
        return 0.0
    negative = s.startswith("(") and s.endswith(")") or s.startswith("-") or s.startswith("−")
    s = s.strip("()-− ")
    s = s.replace(",", "").replace(" ", "")
    if not re.fullmatch(r"\d+(\.\d+)?", s):
        return None
    value = float(s)
    return -value if negative else value


def to_crore(value: float, unit_text: str | None) -> float | None:
    """Convert an amount to Rs crore based on the unit as printed. None if the unit is unknown."""
    unit = (unit_text or "").lower()
    if "crore" in unit or re.search(r"\bcr\b", unit):
        return value
    if "lakh" in unit or "lac" in unit:
        return value / 100
    if "billion" in unit or re.search(r"\bbn\b", unit):
        return value * 100
    if "million" in unit or re.search(r"\bmn\b", unit):
        return value / 10
    if "thousand" in unit or "'000" in unit:
        return value / 10_000
    return None


def digits_key(text: str) -> str:
    """Digits and decimal point only: used to compare a printed value with chunk text."""
    return re.sub(r"[^\d.]", "", text or "").strip(".")


def numbers_in_text(text: str) -> set[str]:
    """Every number-looking token in `text`, reduced to digits_key form."""
    tokens = re.findall(r"\d[\d,]*(?:\.\d+)?", text or "")
    return {digits_key(t) for t in tokens if digits_key(t)}
