"""Sliding-window tiling and background page reading.

Windows of ``tile_size`` pixels are taken on a grid of stride
``int(tile_size * (1 - overlap))`` from the top-left corner; windows that
would cross the right or bottom border are not used.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch

_cv2 = None


def _cv():
    global _cv2
    if _cv2 is None:
        import cv2

        cv2.setNumThreads(0)
        _cv2 = cv2
    return _cv2


def window_stride(tile_size: int, overlap: float) -> int:
    return max(int(tile_size * (1 - overlap)), 1)


def window_origins(h: int, w: int, tile_size: int, overlap: float) -> list[tuple[int, int]]:
    """Top-left corners of every full window, row-major."""
    step = window_stride(tile_size, overlap)
    t = int(tile_size)
    return [(i, j) for i in range(0, max(h - t, 0) + 1, step) for j in range(0, max(w - t, 0) + 1, step)]


def page_tensor(img: np.ndarray, mean, std, device: torch.device) -> torch.Tensor:
    """``[3, H, W]`` float32 page on ``device``, scaled to [0, 1] and
    normalised per channel (element-wise, so cropping afterwards gives the
    same values as normalising each window)."""
    x = torch.from_numpy(np.ascontiguousarray(img)).to(device)
    x = x.permute(2, 0, 1).to(torch.float32).div(255)
    m = torch.as_tensor(mean, dtype=torch.float32, device=device).view(3, 1, 1)
    s = torch.as_tensor(std, dtype=torch.float32, device=device).view(3, 1, 1)
    return (x - m) / s


def iter_tile_batches(
    page: torch.Tensor, origins: Sequence[tuple[int, int]], tile_size: int, batch_size: int
) -> Iterator[torch.Tensor]:
    t = int(tile_size)
    for b in range(0, len(origins), batch_size):
        yield torch.stack([page[:, i : i + t, j : j + t] for i, j in origins[b : b + batch_size]])


class PagePrefetcher:
    """Reads pages in background threads, in order, a few pages ahead.

    Yields ``(index, path, image or None, error or None)``; ``loader`` maps
    a path to an image.
    """

    def __init__(self, paths: Sequence[Path], loader, threads: int = 2, lookahead: int = 4):
        self.paths = list(paths)
        self.threads = max(0, int(threads))
        self.lookahead = max(1, int(lookahead))
        self.loader = loader

    def _load(self, i):
        p = self.paths[i]
        try:
            img = self.loader(p)
            return i, p, img, None
        except Exception as exc:  # reported by the caller
            return i, p, None, exc

    def __iter__(self):
        if self.threads == 0:
            for i in range(len(self.paths)):
                yield self._load(i)
            return
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=self.threads) as ex:
            pending = []
            nxt = 0
            while nxt < len(self.paths) and len(pending) < self.lookahead:
                pending.append(ex.submit(self._load, nxt))
                nxt += 1
            while pending:
                fut = pending.pop(0)
                if nxt < len(self.paths):
                    pending.append(ex.submit(self._load, nxt))
                    nxt += 1
                yield fut.result()
