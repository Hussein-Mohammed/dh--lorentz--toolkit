"""Test fixtures: synthetic handwriting pages, a stand-in DINOv3 package and
a stand-in student checkpoint, so every command runs on the CPU without the
real model or data."""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FAKE_BACKBONES = textwrap.dedent('''
    import torch
    import torch.nn as nn


    class FakeViT(nn.Module):
        """Patch embedding + layer norm with the DINOv3 forward_features dict."""

        def __init__(self, dim=48, patch=16):
            super().__init__()
            self.patch_embed = nn.Conv2d(3, dim, patch, stride=patch)
            self.norm = nn.LayerNorm(dim)
            self.cls_proj = nn.Linear(dim, dim)
            self.head = nn.Identity()
            self.embed_dim = dim

        def forward_features(self, x, masks=None):
            t = self.patch_embed(x).flatten(2).transpose(1, 2)
            t = self.norm(torch.tanh(t))
            return {"x_norm_clstoken": self.norm(self.cls_proj(t.mean(1))),
                    "x_norm_patchtokens": t}


    def dinov3_vitb16(pretrained=False, **kwargs):
        torch.manual_seed(1234)
        return FakeViT()
''')


def make_page(rng: np.random.Generator, writer: int, h: int = 300, w: int = 420, jitter: float = 0.0) -> np.ndarray:
    """A page of random strokes whose shape statistics depend on the writer;
    ``jitter`` adds page-to-page variation of those statistics."""
    import cv2

    w_rng = np.random.default_rng(1000 + writer)
    thickness = int(w_rng.integers(1, 5))
    slant = float(w_rng.uniform(-0.6, 0.6))
    amp = float(w_rng.uniform(4, 14))
    freq = float(w_rng.uniform(0.05, 0.3))
    colour = tuple(int(c) for c in w_rng.integers(0, 90, size=3))
    if jitter:
        thickness = int(np.clip(thickness + rng.integers(-1, 2), 1, 5))
        slant += jitter * float(rng.normal())
        amp *= float(np.exp(jitter * rng.normal()))
        freq *= float(np.exp(jitter * rng.normal()))
    img = np.full((h, w, 3), 235, np.uint8)
    img += rng.integers(0, 15, size=img.shape, dtype=np.uint8)
    for y in range(30, h - 20, 34):
        x = 10
        while x < w - 40:
            n = int(rng.integers(8, 20))
            xs = x + np.arange(n) * 3
            ys = y + amp * np.sin(freq * xs + rng.uniform(0, 6)) + slant * np.arange(n)
            pts = np.stack([xs, ys], 1).astype(np.int32)
            cv2.polylines(img, [pts], False, colour, thickness)
            x += n * 3 + int(rng.integers(6, 18))
    return img


def write_collection(
    root: Path, writers, pages_per_writer: int, seed: int, flat: bool = False, ext: str = ".png", jitter: float = 0.0
) -> Path:
    import cv2

    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    for wid in writers:
        d = root if flat else root / f"writer_{wid:02d}"
        d.mkdir(parents=True, exist_ok=True)
        for k in range(pages_per_writer):
            img = make_page(rng, wid, jitter=jitter)
            cv2.imwrite(str(d / f"w{wid:02d}_p{k}{ext}"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return root


@pytest.fixture(scope="session")
def fake_env(tmp_path_factory):
    """Stand-in DINOv3 repo + student checkpoint + fit collection + pages."""
    base = tmp_path_factory.mktemp("hsi")
    repo = base / "dinov3_repo"
    (repo / "dinov3" / "hub").mkdir(parents=True)
    (repo / "dinov3" / "__init__.py").write_text("")
    (repo / "dinov3" / "hub" / "__init__.py").write_text("")
    (repo / "dinov3" / "hub" / "backbones.py").write_text(FAKE_BACKBONES)

    sys.path.insert(0, str(repo))
    import importlib

    bb = importlib.import_module("dinov3.hub.backbones")
    net = bb.dinov3_vitb16(pretrained=False)
    torch.manual_seed(7)
    proj = torch.nn.Linear(48, 24)
    ckpt = base / "student.pth"
    torch.save(
        {
            "backbone": {f"backbone.{k}": v for k, v in net.state_dict().items()},
            "distill_proj": proj.state_dict(),
            "distill_meta": {"epoch": 5},
        },
        ckpt,
    )

    fit_dir = write_collection(base / "fit", range(20, 32), 3, seed=1)
    coll = write_collection(base / "coll", range(0, 6), 3, seed=2)
    return {"base": base, "repo": repo, "ckpt": ckpt, "fit": fit_dir, "coll": coll}


@pytest.fixture(scope="session")
def fitted_state(fake_env):
    """A fit state built from the fit collection with the stand-in model."""
    from hsi.cli import main

    state = fake_env["base"] / "states" / "fit.pt"
    rc = main(
        [
            "fit",
            "--fit-dir",
            str(fake_env["fit"]),
            "--state",
            str(state),
            "--model",
            str(fake_env["ckpt"]),
            "--dinov3-repo",
            str(fake_env["repo"]),
            "--device",
            "cpu",
            "--quiet",
            "--batch-size",
            "32",
        ]
    )
    assert rc == 0
    return state


def common_args(fake_env, state):
    return [
        "--model",
        str(fake_env["ckpt"]),
        "--state",
        str(state),
        "--dinov3-repo",
        str(fake_env["repo"]),
        "--device",
        "cpu",
        "--quiet",
        "--batch-size",
        "32",
    ]
