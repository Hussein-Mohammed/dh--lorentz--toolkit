"""Page descriptors: foreground gate + VLAD on the student's patch tokens,
and the unsupervised codebook fit.

VLAD (paper, Sec. 4.4): every kept token x (W-projected, L2-normalised) is
assigned to its nearest centre c; the L2-normalised residual (x - c) is
summed per centre; the K x D sum is signed-power normalised (exponent 0.5),
L2-normalised per centre and then as a whole. A token is kept when the ink
fraction of its patch is at least ``ink_threshold``. A page without any kept
token gets the fallback of the evaluation code: the generalised mean (p 3)
of its window CLS vectors in the first centre's block.

The codebook is fitted without labels: k-means (scikit-learn
MiniBatchKMeans) on at most ``max_per_image`` gated tokens per page taken on
non-overlapping windows. The sampling sequence follows the evaluation code
step by step, so the same pages and tokens give the same codebook.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import StudentModel
from .pages import PagePrefetcher, iter_tile_batches, page_tensor, window_origins
from .settings import CodebookSettings, EncoderSettings


def _progress(iterable, total: int, desc: str, enabled: bool = True):
    if not enabled:
        return iterable
    try:
        from tqdm import tqdm

        return tqdm(iterable, total=total, desc=desc, dynamic_ncols=True)
    except Exception:
        return iterable


def _gem(x: torch.Tensor, p: float = 3.0, eps: float = 1e-6) -> torch.Tensor:
    powered = x.sign() * x.abs().clamp(min=eps).pow(p)
    m = powered.mean(dim=0)
    return m.sign() * m.abs().clamp(min=eps).pow(1.0 / p)


def finalise_vlad(buf: torch.Tensor, power_gamma: float = 0.5) -> torch.Tensor:
    """Signed power, per-centre L2, global L2 of a ``[K, D]`` residual sum."""
    buf = torch.sign(buf) * torch.pow(buf.abs() + 1e-12, float(power_gamma))
    norms = buf.norm(dim=1, keepdim=True)
    buf = torch.where(norms > 1e-12, buf / torch.clamp(norms, min=1e-12), buf)
    return F.normalize(buf.reshape(-1), p=2, dim=0)


class PageEncoder:
    """Page image -> VLAD descriptor ``[K * D]`` (float32, L2-normalised)."""

    def __init__(
        self, model: StudentModel, codebook: torch.Tensor, settings: EncoderSettings, *, batch_size: int = 128
    ):
        self.model = model
        self.settings = settings
        self.batch_size = int(batch_size)
        self.device = model.device
        self.centers = codebook.to(device=self.device, dtype=torch.float32)

    def encode_image(self, img: np.ndarray) -> tuple[np.ndarray, dict]:
        s = self.settings
        page = page_tensor(img, s.input_mean, s.input_std, self.device)
        origins = window_origins(page.shape[1], page.shape[2], s.tile_size, s.overlap)
        K, D = self.centers.shape
        buf = torch.zeros(K, D, dtype=torch.float32, device=self.device)
        cls_all: list[torch.Tensor] = []
        n_tokens = n_kept = 0
        for tiles in iter_tile_batches(page, origins, s.tile_size, self.batch_size):
            tok, cls_vec, ink = self.model.encode(
                tiles, mean=s.input_mean, std=s.input_std, ink_window=s.ink_window, ink_k=s.ink_k
            )
            tok = tok.reshape(-1, tok.shape[-1])
            keep = ink.reshape(-1) >= float(s.ink_threshold)
            n_tokens += int(keep.numel())
            cls_all.append(cls_vec)
            if not bool(keep.any()):
                continue
            x = F.normalize(tok[keep], dim=1)
            n_kept += int(x.shape[0])
            assign = torch.cdist(x, self.centers).argmin(dim=1)
            res = F.normalize(x - self.centers[assign], dim=1)
            buf.index_add_(0, assign, res)
        info = {"windows": len(origins), "tokens": n_tokens, "kept_tokens": n_kept}
        if n_kept == 0:
            buf.zero_()
            if cls_all:
                buf[0] = _gem(torch.cat(cls_all, 0))
            info["fallback"] = True
        vec = finalise_vlad(buf, s.power_gamma)
        return vec.cpu().numpy().astype(np.float32), info


# --------------------------------------------------------------------------
# codebook fit
# --------------------------------------------------------------------------


class _Reservoir:
    """Row reservoir with the exact random-number sequence of the
    evaluation code's sampler."""

    def __init__(self, capacity: int | None, rng: random.Random):
        self.capacity = capacity if capacity and capacity > 0 else None
        self.rng = rng
        self.rows: list[np.ndarray] = []
        self.total_seen = 0

    def add(self, arr: np.ndarray):
        for row in arr:
            self.total_seen += 1
            if self.capacity is None or len(self.rows) < self.capacity:
                self.rows.append(row)
                continue
            j = self.rng.randint(0, self.total_seen - 1)
            if j < self.capacity:
                self.rows[j] = row

    def matrix(self) -> np.ndarray:
        idx = list(range(len(self.rows)))
        self.rng.shuffle(idx)
        return np.stack([self.rows[i] for i in idx], 0).astype(np.float32)


def page_tokens(
    model: StudentModel, img: np.ndarray, settings: EncoderSettings, overlap: float, batch_size: int
) -> torch.Tensor:
    """All gated tokens of a page (CPU float32), windows row-major; when no
    token passes the gate, all tokens (as in the evaluation code)."""
    s = settings
    page = page_tensor(img, s.input_mean, s.input_std, model.device)
    origins = window_origins(page.shape[1], page.shape[2], s.tile_size, overlap)
    toks, inks = [], []
    for tiles in iter_tile_batches(page, origins, s.tile_size, batch_size):
        tok, _, ink = model.encode(tiles, mean=s.input_mean, std=s.input_std, ink_window=s.ink_window, ink_k=s.ink_k)
        toks.append(tok.reshape(-1, tok.shape[-1]).cpu())
        inks.append(ink.reshape(-1).cpu())
    tok = torch.cat(toks, 0)
    keep = torch.cat(inks, 0) >= float(s.ink_threshold)
    if bool(keep.any()):
        tok = tok[keep]
    return tok


def fit_codebook(
    model: StudentModel,
    paths: Sequence[Path],
    settings: EncoderSettings,
    cb: CodebookSettings,
    *,
    batch_size: int = 128,
    threads: int = 2,
    progress: bool = True,
) -> tuple[torch.Tensor, dict]:
    """k-means codebook ``[K, D]`` from the gated tokens of ``paths``."""
    from sklearn.cluster import MiniBatchKMeans

    paths = list(paths)
    if cb.sample_images and len(paths) > int(cb.sample_images):
        random.Random(cb.seed).shuffle(paths)
        paths = paths[: int(cb.sample_images)]
    rng = random.Random(cb.seed)
    reservoir = _Reservoir(cb.max_tokens, rng)
    kept_pages = 0
    failed: list[str] = []
    pf = PagePrefetcher(paths, settings.tile_size, threads=threads)
    for _, p, img, err in _progress(pf, len(paths), "codebook", progress):
        if err is not None:
            failed.append(f"{p}: {err}")
            continue
        tok = page_tokens(model, img, settings, cb.overlap, batch_size)
        if tok.numel() == 0:
            continue
        arr = tok.numpy().astype(np.float32)
        if cb.max_per_image and arr.shape[0] > int(cb.max_per_image):
            idx = list(range(arr.shape[0]))
            rng.shuffle(idx)
            arr = arr[idx[: int(cb.max_per_image)]]
        reservoir.add(arr)
        kept_pages += 1
    K = int(settings.vlad_clusters)
    if len(reservoir.rows) < K:
        raise SystemExit(
            f"[ERROR] codebook: only {len(reservoir.rows)} tokens from {kept_pages} pages, fewer than k={K}"
        )
    X = reservoir.matrix()
    X = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)
    km = MiniBatchKMeans(
        n_clusters=K, max_iter=300, batch_size=8192, reassignment_ratio=0.01, random_state=rng.randint(0, 2**31 - 1)
    )
    km.fit(X.astype(np.float32))
    info = {"pages": kept_pages, "tokens": int(X.shape[0]), "pages_sampled": len(paths), "failed": failed}
    return torch.from_numpy(km.cluster_centers_.astype(np.float32)), info
