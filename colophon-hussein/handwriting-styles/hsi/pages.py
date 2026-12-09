"""Page discovery, labels, loading and sliding-window tiling.

Geometry: the page is read in colour at its native
resolution, without resizing or padding; a page smaller than one window is
padded with white at the bottom and right to the window size. Windows of
``tile_size`` pixels are taken on a grid of stride
``int(tile_size * (1 - overlap))`` from the top-left corner; windows that
would cross the right or bottom border are not used, and every full window
is kept (patch selection is left to the foreground gate).
"""

from __future__ import annotations

import csv
import hashlib
import locale
import os
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch

from .settings import IMAGE_EXTS

_cv2 = None


def _cv():
    global _cv2
    if _cv2 is None:
        import cv2

        cv2.setNumThreads(0)
        _cv2 = cv2
    return _cv2


# --------------------------------------------------------------------------
# discovery and labels
# --------------------------------------------------------------------------


def find_images(root, recursive: bool = True) -> list[Path]:
    """Image files under ``root`` (or ``root`` itself if it is an image),
    sorted by path."""
    p = Path(root)
    if p.is_file():
        if p.suffix.lower() not in IMAGE_EXTS:
            raise SystemExit(f"[ERROR] not a supported image file: {p}")
        return [p]
    if not p.is_dir():
        raise SystemExit(f"[ERROR] no such file or folder: {root}")
    it = p.rglob("*") if recursive else p.iterdir()
    return sorted(f for f in it if f.is_file() and f.suffix.lower() in IMAGE_EXTS)


_FILE_COLS = ("filename", "file", "image", "page", "path", "filenema")
_LABEL_COLS = ("writer", "label", "id", "scribe", "hand", "writer_id")


def read_labels_csv(path) -> dict[str, str]:
    """``file -> writer`` from a CSV with a file column (filename/file/image/
    page/path) and a label column (writer/label/id/scribe/hand/writer_id).

    UTF-8 is tried first, then the system code page (Excel's 'CSV (Comma
    delimited)'). A file listed twice with different writers is an error.
    """
    text = None
    encodings = ["utf-8-sig"]
    if hasattr(locale, "getencoding"):  # the ANSI code page, even in UTF-8 mode
        encodings.append(locale.getencoding())
    encodings.append("cp1252")
    for enc in dict.fromkeys(encodings):
        try:
            text = Path(path).read_text(encoding=enc)
            if enc != "utf-8-sig":
                print(f"[data] {path}: not UTF-8, read as {enc}", flush=True)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise SystemExit(f"[ERROR] {path}: cannot decode the labels file; save it as 'CSV UTF-8'")
    lines = text.splitlines()
    try:
        dialect = csv.Sniffer().sniff("\n".join(lines[:20]), delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.DictReader(lines, dialect=dialect))
    if not rows:
        raise SystemExit(f"[ERROR] {path}: empty labels file")
    cols = {c.strip().lower(): c for c in rows[0] if c is not None}
    fcol = next((cols[c] for c in _FILE_COLS if c in cols), None)
    lcol = next((cols[c] for c in _LABEL_COLS if c in cols), None)
    if fcol is None or lcol is None:
        raise SystemExit(
            f"[ERROR] {path}: needs a file column ({'/'.join(_FILE_COLS[:5])}) "
            f"and a writer column ({'/'.join(_LABEL_COLS[:5])}); got "
            f"{list(rows[0].keys())}"
        )
    table: dict[str, str] = {}
    for r in rows:
        k, v = str(r[fcol]).strip(), str(r[lcol]).strip()
        if not k:
            continue
        if k in table and table[k] != v:
            raise SystemExit(
                f"[ERROR] {path}: {k!r} is listed with two writers "
                f"({table[k]!r}, {v!r}); give paths relative to the folder"
            )
        table[k] = v
    return table


def _rel(p: Path, root: Path) -> str | None:
    try:
        return p.relative_to(root).as_posix()
    except ValueError:
        return None


def assign_labels(
    paths: Sequence[Path], root, labels_csv: str | None = None, *, require: bool = False
) -> list[str] | None:
    """Writer label of every page, or ``None`` when no labels are available.

    With ``labels_csv`` a page is matched by its path relative to ``root``,
    its absolute path, or (only when unique among the pages) its file name
    or stem; matching falls back to case-insensitive comparison. Otherwise
    the label of a page is its folder relative to ``root`` (``root/A/x.png``
    -> ``A``; ``root/A/scans/x.png`` -> ``A/scans``), so distinct folders are
    never merged; pages directly in ``root`` next to subfolders are an error.
    """
    root = Path(root)
    if labels_csv:
        table = read_labels_csv(labels_csv)
        folded: dict[str, str | None] = {}
        for k, v in table.items():
            kk = k.replace("\\", "/").casefold()
            folded[kk] = v if folded.get(kk, v) == v else None
        names = Counter(p.name.casefold() for p in paths)
        stems = Counter(p.stem.casefold() for p in paths)
        out, missing, ambiguous = [], [], []
        for p in paths:
            rel = _rel(p, root) if root.is_dir() else None
            exact = [c for c in (rel, str(p), str(p.resolve())) if c]
            loose = []
            if names[p.name.casefold()] == 1:
                loose.append(p.name)
            if stems[p.stem.casefold()] == 1:
                loose.append(p.stem)
            label = None
            for c in exact + loose:
                if c in table:
                    label = table[c]
                    break
            if label is None:
                for c in exact + loose:
                    v = folded.get(c.replace("\\", "/").casefold())
                    if v is not None:
                        label = v
                        break
            if label is None:
                if p.name in table and names[p.name.casefold()] > 1:
                    ambiguous.append(p.name)
                else:
                    missing.append(p.name)
                continue
            out.append(label)
        if ambiguous:
            raise SystemExit(
                f"[ERROR] {labels_csv}: file names occur in several folders "
                f"(e.g. {ambiguous[:3]}); list paths relative to {root}"
            )
        if missing:
            raise SystemExit(
                f"[ERROR] {len(missing)} of {len(paths)} pages have no entry in {labels_csv} (e.g. {missing[:3]})"
            )
        return out
    if root.is_dir():
        parents = [p.parent for p in paths]
        if any(par != root for par in parents):
            if any(par == root for par in parents):
                raise SystemExit(
                    f"[ERROR] {root}: some pages lie directly in the folder, "
                    "others in subfolders; put every page in a writer "
                    "subfolder, or pass a labels CSV"
                )
            return [_rel(par, root) for par in parents]
    if require:
        raise SystemExit(f"[ERROR] {root}: no writer labels (use one subfolder per writer, or pass a labels CSV)")
    return None


def display_names(paths: Sequence[Path], root) -> list[str]:
    """Paths relative to ``root`` (forward slashes), for reports."""
    root = Path(root)
    out = []
    for p in paths:
        r = _rel(p, root) if root.is_dir() else None
        out.append(r if r is not None else p.name)
    return out


# --------------------------------------------------------------------------
# loading and tiling
# --------------------------------------------------------------------------


def load_rgb(path, tile_size: int) -> np.ndarray:
    """Colour page as ``H x W x 3`` uint8 RGB at native resolution.

    Read with OpenCV (``IMREAD_COLOR``, as in the evaluation code); paths
    OpenCV cannot open by name (non-ASCII paths on Windows) are decoded from
    the file bytes. A page smaller than one window is padded with white at
    the bottom and right.
    """
    cv2 = _cv()
    s = str(path)
    img = None
    if not (os.name == "nt" and not s.isascii()):
        img = cv2.imread(s, cv2.IMREAD_COLOR)
    if img is None:
        buf = np.fromfile(s, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    if img is None:
        raise OSError(f"could not read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    t = int(tile_size)
    if h < t or w < t:
        img = cv2.copyMakeBorder(
            img, 0, max(0, t - h), 0, max(0, t - w), borderType=cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
    return img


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

    Yields ``(index, path, image or None, error or None)``. ``loader``
    (path -> image) replaces ``load_rgb`` when given.
    """

    def __init__(self, paths: Sequence[Path], tile_size: int, threads: int = 2, lookahead: int = 4, loader=None):
        self.paths = list(paths)
        self.tile_size = int(tile_size)
        self.threads = max(0, int(threads))
        self.lookahead = max(1, int(lookahead))
        self.loader = loader

    def _load(self, i):
        p = self.paths[i]
        try:
            img = self.loader(p) if self.loader else load_rgb(p, self.tile_size)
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


def page_digest(path) -> str:
    """Content key of a page file: its size and the SHA-1 of all its bytes.

    Identifies the same page across machines and renamed copies. Callers
    compare sizes first, so only size-matched files are read in full.
    """
    size = os.path.getsize(path)
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return f"{size}:{h.hexdigest()}"
