import random
import re

import pytest

from lorentz_toolkit.runs import ADJECTIVES, NOUNS, leiden_time, run_name


def test_the_word_lists() -> None:
    for words in (ADJECTIVES, NOUNS):
        assert len(words) == len(set(words)) == 100
        assert all(re.fullmatch(r"[a-z]+", word) for word in words)


def test_a_run_name_is_an_adjective_and_a_noun() -> None:
    adjective, noun = run_name().split("-")
    assert adjective in ADJECTIVES
    assert noun in NOUNS


def test_run_names_are_deterministic_with_a_seed() -> None:
    first = [run_name(generator=random.Random(7)) for _ in range(3)]
    assert first == [run_name(generator=random.Random(7)) for _ in range(3)]
    generator = random.Random(7)
    assert len({run_name(generator=generator) for _ in range(20)}) > 1


def test_a_run_name_is_never_one_taken() -> None:
    taken = {run_name(generator=random.Random(7))}
    assert run_name(taken, random.Random(7)) not in taken


def test_the_last_free_name_is_found() -> None:
    every = {f"{adjective}-{noun}" for adjective in ADJECTIVES for noun in NOUNS}
    assert run_name(every - {"quiet-quill"}, random.Random(1)) == "quiet-quill"
    with pytest.raises(ValueError, match="Every run name is taken"):
        run_name(every)


def test_leiden_time() -> None:
    assert leiden_time("2026-12-07T10:15:30+00:00") == "2026-12-07 11:15 CET"
    assert leiden_time("2026-12-11T23:30:00+00:00") == "2026-12-12 00:30 CET"
