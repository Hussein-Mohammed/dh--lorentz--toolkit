import pytest

from lorentz_toolkit.text import fold, has_word, words


@pytest.mark.parametrize(
    ("text", "folded"),
    [
        ("Explicit", "explicit"),
        ("Ex̾plicit", "explicit"),
        ("ſcripſit ꝑ manus", "scripsit p manus"),
        ("⁊ ꝓ ꝗ ꝙ ꝛ ꝰ ꝯ", "et p q q r us con"),
        ("Fínitꝰ ẽ", "finitus e"),
    ],
)
def test_fold(text: str, folded: str) -> None:
    assert fold(text) == folded


def test_words_are_the_folded_texts_words() -> None:
    assert words("  Incipit, ſermo  beati! ") == "incipit sermo beati"


@pytest.mark.parametrize(
    ("text", "found"),
    [("Incipit ſermo", True), ("in deo gracias", True), ("incipiunt", False), ("deo", False)],
)
def test_has_word_matches_whole_words_and_phrases(text: str, found: bool) -> None:
    assert has_word(text, ("incipit", "deo gracias")) is found
