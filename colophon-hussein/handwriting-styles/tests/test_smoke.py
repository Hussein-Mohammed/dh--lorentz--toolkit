"""fit, slim-state, info and lines on the stand-in model (CPU)."""

from __future__ import annotations

import csv
import shutil

import pytest
import torch
from hsi.cli import main

from conftest import common_args


def _rows(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _lines(fake_env, state, meta, out, *extra):
    return main(
        ["lines", "--metadata", str(meta), "--out", str(out), "--min-positions", "20", *extra]
        + common_args(fake_env, state)
    )


@pytest.fixture(scope="module")
def meta(tmp_path_factory):
    import lines_data

    return lines_data.make_split(tmp_path_factory.mktemp("smoke") / "dev", n_pages=2)


@pytest.fixture(scope="module")
def slim(fake_env, fitted_state, tmp_path_factory):
    out = tmp_path_factory.mktemp("slim") / "slim.pt"
    rc = main(["slim-state", "--state", str(fitted_state), "--out", str(out), "--model", str(fake_env["ckpt"])])
    assert rc == 0
    return out


def test_slim_state_is_small_and_codebook_only(fitted_state, slim):
    from hsi.state import FitState

    full, small = FitState.load(fitted_state), FitState.load(slim)
    assert small.slim and not full.slim
    assert torch.equal(full.codebook, small.codebook)
    assert full.settings.to_dict() == small.settings.to_dict()
    assert small.fit_descriptors.shape[0] == 0 and small.pca is None
    assert slim.stat().st_size < fitted_state.stat().st_size


def test_lines_same_with_full_and_slim_state(fake_env, fitted_state, slim, meta, tmp_path):
    assert _lines(fake_env, fitted_state, meta, tmp_path / "full", "--no-cache") == 0
    assert _lines(fake_env, slim, meta, tmp_path / "slim", "--no-cache") == 0
    assert _rows(tmp_path / "full" / "lines.csv") == _rows(tmp_path / "slim" / "lines.csv")
    assert _rows(tmp_path / "full" / "pages.csv") == _rows(tmp_path / "slim" / "pages.csv")


def test_slim_state_needs_pca_none(fake_env, slim, meta, tmp_path):
    with pytest.raises(SystemExit):
        _lines(fake_env, slim, meta, tmp_path / "o", "--pca", "state", "--no-cache")


def test_model_matched_by_weights_not_file(fake_env, slim, meta, tmp_path):
    """A copy of the checkpoint without its training metadata (as published)
    still matches the state; a model with other weights does not."""
    ck = torch.load(fake_env["ckpt"], map_location="cpu", weights_only=True)
    ck.pop("distill_meta")
    stripped = tmp_path / "student_stripped.pth"
    torch.save(ck, stripped)
    args = common_args(fake_env, slim)
    args[args.index("--model") + 1] = str(stripped)
    rc = main(["lines", "--metadata", str(meta), "--out", str(tmp_path / "o"), "--no-overlays", "--no-cache"] + args)
    assert rc == 0
    other = {k: dict(v) for k, v in ck.items()}
    other["distill_proj"]["weight"] = other["distill_proj"]["weight"] + 1.0
    changed = tmp_path / "student_other.pth"
    torch.save(other, changed)
    args[args.index("--model") + 1] = str(changed)
    with pytest.raises(SystemExit):
        main(["lines", "--metadata", str(meta), "--out", str(tmp_path / "o2"), "--no-cache"] + args)


def test_slim_state_refuses_another_model(fake_env, fitted_state, tmp_path):
    ck = torch.load(fake_env["ckpt"], map_location="cpu", weights_only=True)
    ck["distill_proj"]["weight"] = ck["distill_proj"]["weight"] * 2.0
    other = tmp_path / "other.pth"
    torch.save(ck, other)
    with pytest.raises(SystemExit):
        main(["slim-state", "--state", str(fitted_state), "--out", str(tmp_path / "s.pt"), "--model", str(other)])


def test_info(fake_env, slim):
    assert main(["info"] + common_args(fake_env, slim)) == 0


def test_defaults_come_from_the_folder(fake_env, slim, meta, tmp_path, monkeypatch):
    import hsi.cli as cli

    folder = tmp_path / "folder"
    (folder / "models").mkdir(parents=True)
    (folder / "states").mkdir()
    shutil.copy(fake_env["ckpt"], folder / "models" / "student.pth")
    shutil.copy(slim, folder / "states" / "colophons_train.pt")
    monkeypatch.setattr(cli, "FOLDER", str(folder))
    for name in ("HSI_MODEL", "HSI_STATE"):
        monkeypatch.delenv(name, raising=False)
    rc = main(
        [
            "lines",
            "--metadata",
            str(meta),
            "--out",
            str(tmp_path / "o"),
            "--min-positions",
            "20",
            "--dinov3-repo",
            str(fake_env["repo"]),
            "--device",
            "cpu",
            "--quiet",
            "--no-overlays",
            "--no-cache",
        ]
    )
    assert rc == 0
