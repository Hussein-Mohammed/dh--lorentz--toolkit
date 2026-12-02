"""The automatic transcriptions' text, folded for comparison: lower case, the abbreviation marks as plain letters,
combining marks dropped."""

import re
import unicodedata
from collections.abc import Iterable

# The transcription's abbreviation marks, as plain letters.
ABBREVIATIONS = str.maketrans(
    {"ſ": "s", "ꝑ": "p", "ꝓ": "p", "ꝗ": "q", "ꝙ": "q", "ꝛ": "r", "ꝰ": "us", "ꝯ": "con", "⁊": "et"}
)


def fold(text: str) -> str:
    """The text in lower case, with the transcription's abbreviation marks as plain letters (`ſ` s, `ꝑ` p, `⁊` et,
    ...) and combining marks dropped."""
    decomposed = unicodedata.normalize("NFD", text.lower().translate(ABBREVIATIONS))
    return "".join(character for character in decomposed if not unicodedata.combining(character))


def words(text: str) -> str:
    """The folded text's words, separated by single spaces."""
    return " ".join(re.findall(r"\w+", fold(text)))


def has_word(text: str, phrases: Iterable[str]) -> bool:
    """Whether the text, folded, holds one of `phrases` as whole words."""
    padded = f" {words(text)} "
    return any(f" {phrase} " in padded for phrase in phrases)
