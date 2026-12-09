"""Text-line descriptors: VLAD of the patch tokens inside each text-line
polygon of a page (for example Kraken lines).

The page is embedded once, with the windows of the page descriptor
(``encoder.PageEncoder``). Every patch token goes to the unit (a line, or a
horizontal piece of a line) whose label covers the token's patch centre,
and is kept when it also passes the foreground gate. Pixels inside the
polygons of two lines go to the line with the nearer baseline (or to none,
with ``overlap="exclude"``). A single polygon covering the whole page gives
the page VLAD.

A token is computed by the network from its whole 224-pixel window, which
holds several neighbouring lines; ``isolated`` embeds each unit alone
instead (its windows with every pixel outside the unit, dilated by 4
pixels, set to the page's background colour), as a check of that context.

Pages are read without applying an EXIF orientation tag, so pixel
coordinates are those of the stored image, as line segmenters (which read
images with PIL) report them.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import StudentModel
from .pages import _cv, iter_tile_batches, page_tensor, window_origins
from .settings import EncoderSettings

LINE_FORMAT = 2  # bump when the cached per-unit arrays change
ISOLATION_MARGIN = 4  # pixels kept around a unit in isolated mode


# --------------------------------------------------------------------------
# reading pages
# --------------------------------------------------------------------------


def load_rgb_raw(path) -> np.ndarray:
    """Colour page ``H x W x 3`` uint8 RGB as stored: no EXIF rotation, no
    padding. Paths OpenCV cannot open by name are decoded from the bytes."""
    cv2 = _cv()
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    s = str(path)
    img = None
    if not (os.name == "nt" and not s.isascii()):
        img = cv2.imread(s, flags)
    if img is None:
        buf = np.fromfile(s, dtype=np.uint8) if os.path.isfile(s) else np.zeros(0, np.uint8)
        img = cv2.imdecode(buf, flags) if buf.size else None
    if img is None:
        raise OSError(f"could not read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def prepare_page(img: np.ndarray, scale: float, tile_size: int, gray: bool = False, stride: int = 0) -> np.ndarray:
    """Optionally grey (channel mean, in all three channels), resize by
    ``scale`` (area interpolation down, cubic up), pad with white at the
    bottom and right to at least one window and, with ``stride``, until the
    windows reach the bottom and right edges (the page encoder leaves a
    strip narrower than the stride there)."""
    cv2 = _cv()
    if gray:
        g = np.round(img.astype(np.float32).mean(axis=2)).astype(np.uint8)
        img = np.repeat(g[:, :, None], 3, axis=2)
    if scale != 1.0:
        h, w = img.shape[:2]
        size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    t = int(tile_size)

    def target(n):
        if n <= t or stride <= 0:
            return max(n, t)
        return t + -(-(n - t) // int(stride)) * int(stride)

    th, tw = target(h), target(w)
    if th > h or tw > w:
        img = cv2.copyMakeBorder(img, 0, th - h, 0, tw - w, borderType=cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return np.ascontiguousarray(img)


def lattice_counts(labels: np.ndarray, n_units: int, tile_size: int, patch_size: int, stride: int) -> np.ndarray:
    """Per unit: the patch-centre positions of the window grid inside it
    (centres lie on a grid of pitch gcd(stride, patch))."""
    import math

    pitch = math.gcd(int(stride), int(patch_size)) or 1
    phase = (int(patch_size) // 2) % pitch
    lat = labels[phase::pitch, phase::pitch]
    return np.bincount(lat[lat >= 0], minlength=n_units)[:n_units].astype(np.int64)


# --------------------------------------------------------------------------
# units and their label map
# --------------------------------------------------------------------------


def _points(v) -> np.ndarray | None:
    try:
        P = np.asarray(v, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if P.ndim != 2 or P.shape[1] != 2 or P.shape[0] < 2 or not np.isfinite(P).all():
        return None
    return P


@dataclass
class Unit:
    """A text line, or the ``segment``-th of ``segments`` equal-width
    horizontal pieces of it; coordinates in page pixels."""

    line: int
    segment: int
    segments: int
    polygon: np.ndarray  # [P, 2], the whole line's polygon
    baseline: np.ndarray | None  # [B, 2] or None
    x0: float  # horizontal range of this unit
    x1: float

    def bbox(self) -> tuple[int, int, int, int]:
        """``(x, y, w, h)``: the unit's x-range and the polygon's y-range."""
        ys = self.polygon[:, 1]
        x = int(np.floor(self.x0))
        y = int(np.floor(ys.min()))
        return x, y, max(1, int(np.ceil(self.x1)) - x), max(1, int(np.ceil(ys.max())) - y)

    def baseline_y(self, xs: np.ndarray) -> np.ndarray:
        """Baseline height at ``xs`` (page pixels); the middle of the
        polygon's y-range without a baseline."""
        if self.baseline is None:
            ys = self.polygon[:, 1]
            return np.full(np.shape(xs), (ys.min() + ys.max()) / 2.0)
        b = self.baseline[np.argsort(self.baseline[:, 0], kind="stable")]
        return np.interp(xs, b[:, 0], b[:, 1])


def page_units(lines: Sequence[dict], segment_width: float = 0.0) -> tuple[list[Unit], dict[int, str]]:
    """Units of a page's lines (``lines[i]["polygon"]``, a list of [x, y];
    ``lines[i]["baseline"]`` optional).

    With ``segment_width`` > 0 each line is cut into
    ``max(1, round(width / segment_width))`` equal-width pieces along x.
    Returns the units and the skipped lines (index -> reason).
    """
    units: list[Unit] = []
    skipped: dict[int, str] = {}
    for i, ln in enumerate(lines):
        P = _points(ln.get("polygon")) if isinstance(ln, dict) else None
        if P is None or P.shape[0] < 3:
            skipped[i] = "no polygon"
            continue
        x0, x1 = float(P[:, 0].min()), float(P[:, 0].max())
        if x1 - x0 < 1 or float(P[:, 1].max() - P[:, 1].min()) < 1:
            skipped[i] = "degenerate polygon"
            continue
        B = _points(ln.get("baseline"))
        n = 1
        if segment_width and segment_width > 0:
            n = max(1, int(round((x1 - x0) / float(segment_width))))
        edges = np.linspace(x0, x1, n + 1)
        for s in range(n):
            units.append(Unit(i, s, n, P, B, float(edges[s]), float(edges[s + 1])))
    return units, skipped


def label_map(
    units: Sequence[Unit], height: int, width: int, scale: float = 1.0, overlap: str = "nearest"
) -> tuple[np.ndarray, np.ndarray]:
    """``int32 [height, width]``: the unit each pixel belongs to (-1: none),
    with the polygons (page pixels) drawn scaled by ``scale``; and per unit
    the fraction of its pixels that also lie in another line's polygon.

    Pixels in the polygons of two or more lines go to the line whose
    baseline is nearest at that column (``overlap="nearest"``) or to no
    line (``"exclude"``). Pieces of one line split it by column.
    """
    cv2 = _cv()
    if overlap not in ("nearest", "exclude"):
        raise ValueError(overlap)
    U = len(units)
    lab = np.full((height, width), -1, np.int32)
    count = np.zeros((height, width), np.int16)
    best = np.full((height, width), np.inf, np.float32)
    by_line: dict[int, list[int]] = {}
    for k, u in enumerate(units):
        by_line.setdefault(u.line, []).append(k)
    drawn = []
    for _line, ks in by_line.items():
        u0 = units[ks[0]]
        P = u0.polygon * float(scale)
        bx0 = max(0, int(np.floor(P[:, 0].min())))
        by0 = max(0, int(np.floor(P[:, 1].min())))
        bx1 = min(width, int(np.ceil(P[:, 0].max())) + 1)
        by1 = min(height, int(np.ceil(P[:, 1].max())) + 1)
        if bx1 <= bx0 or by1 <= by0:
            continue
        mask = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
        cv2.fillPoly(mask, [np.round(P - [bx0, by0]).astype(np.int32)], 1)
        inside = mask.astype(bool)
        if not inside.any():
            continue
        cols = (np.arange(bx0, bx1, dtype=np.float64) + 0.5) / float(scale)
        col_unit = np.full(bx1 - bx0, ks[-1], np.int32)
        for k in reversed(ks):
            col_unit[cols < units[k].x1] = k
        unit_px = np.broadcast_to(col_unit, inside.shape)
        count[by0:by1, bx0:bx1] += mask.astype(np.int16)
        region = lab[by0:by1, bx0:bx1]
        if overlap == "nearest":
            yb = u0.baseline_y(cols) * float(scale)
            ys = np.arange(by0, by1, dtype=np.float64)[:, None] + 0.5
            d = np.abs(ys - yb[None, :]).astype(np.float32)
            reg_best = best[by0:by1, bx0:bx1]
            take = inside & (d < reg_best)
            region[take] = unit_px[take]
            reg_best[take] = d[take]
        else:
            region[inside] = unit_px[inside]
        drawn.append((by0, by1, bx0, bx1, inside, unit_px))
    multi = count >= 2
    over = np.zeros(U, np.float64)
    area = np.zeros(U, np.float64)
    for by0, by1, bx0, bx1, inside, unit_px in drawn:
        area += np.bincount(unit_px[inside], minlength=U)
        m = inside & multi[by0:by1, bx0:bx1]
        over += np.bincount(unit_px[m], minlength=U)
    if overlap == "exclude":
        lab[multi] = -1
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(area > 0, over / np.maximum(area, 1), np.nan)
    return lab, frac


def baseline_fraction(unit: Unit, boxes: Sequence[Sequence[float]], step: float = 2.0) -> float:
    """Fraction of the unit's baseline (its x-range) inside any of ``boxes``
    (``[x, y, w, h]``, edges included); NaN when the unit has no extent."""
    if unit.x1 - unit.x0 < 1e-9:
        return float("nan")
    xs = np.arange(unit.x0, unit.x1 + 1e-9, step)
    if xs.size == 0:
        return float("nan")
    ys = unit.baseline_y(xs)
    inside = np.zeros(xs.size, bool)
    for b in boxes:
        x, y, w, h = (float(v) for v in b)
        inside |= (xs >= x) & (xs <= x + w) & (ys >= y) & (ys <= y + h)
    return float(inside.mean())


def geometry_key(units: Sequence[Unit], overlap: str) -> str:
    """Digest of the units' geometry (cache key part)."""
    h = hashlib.sha1(overlap.encode())
    for u in units:
        h.update(np.ascontiguousarray(u.polygon, dtype=np.float64).tobytes())
        if u.baseline is not None:
            h.update(np.ascontiguousarray(u.baseline, dtype=np.float64).tobytes())
        h.update(np.array([u.line, u.segment, u.segments, u.x0, u.x1], dtype=np.float64).tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------
# encoding
# --------------------------------------------------------------------------


def vlad_from_sums(sums: np.ndarray, power_gamma: float = 0.5, intra: bool = True) -> np.ndarray:
    """``[U, K, D]`` residual sums -> ``[U, K * D]`` VLAD: signed power,
    per-centre L2 (``intra``; the page descriptor's normalisation), global
    L2. Units without tokens stay zero."""
    buf = torch.from_numpy(np.asarray(sums, np.float32))
    buf = torch.sign(buf) * torch.pow(buf.abs() + 1e-12, float(power_gamma))
    if intra:
        norms = buf.norm(dim=2, keepdim=True)
        buf = torch.where(norms > 1e-12, buf / torch.clamp(norms, min=1e-12), buf)
    return F.normalize(buf.reshape(buf.shape[0], -1), p=2, dim=1).numpy()


class LineEncoder:
    """Page image + unit label map -> per-unit residual sums, token sums and
    counts."""

    def __init__(
        self, model: StudentModel, codebook: torch.Tensor, settings: EncoderSettings, *, batch_size: int = 128
    ):
        self.model = model
        self.settings = settings
        self.batch_size = int(batch_size)
        self.device = model.device
        self.centers = codebook.to(device=self.device, dtype=torch.float32)

    def encode(self, img: np.ndarray, labels: np.ndarray, n_units: int, *, isolated: bool = False) -> dict:
        """``img`` (prepared page) and ``labels`` (unit per pixel, same size).

        Returns per unit: ``sums [U, K, D]`` (residual sums of VLAD),
        ``counts [U, K]`` (tokens per centre), ``token_sum [U, D]``,
        ``tokens [U]`` (kept tokens), ``positions [U]`` (distinct patch
        positions of kept tokens) and ``positions_all [U]`` (distinct patch
        positions in the unit before the gate); and the window counts.
        """
        s = self.settings
        if labels.shape != img.shape[:2]:
            raise ValueError(f"label map {labels.shape} does not match the page {img.shape[:2]}")
        dev = self.device
        page = page_tensor(img, s.input_mean, s.input_std, dev)
        H, W = int(page.shape[1]), int(page.shape[2])
        t, ps = int(s.tile_size), int(s.patch_size)
        grid = t // ps
        origins = window_origins(H, W, t, s.overlap)
        K, D = int(self.centers.shape[0]), int(self.centers.shape[1])
        U = int(n_units)
        Ub = max(U, 1)
        buf = torch.zeros(Ub * K, D, dtype=torch.float32, device=dev)
        cnt = torch.zeros(Ub * K, dtype=torch.long, device=dev)
        msum = torch.zeros(Ub, D, dtype=torch.float32, device=dev)
        kept = torch.zeros(Ub, dtype=torch.long, device=dev)
        keys_kept, keys_all = [], []
        out = {"windows_total": len(origins), "windows": 0}
        if origins and U > 0:
            lab = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.int64)).to(dev)
            orig = torch.tensor(origins, dtype=torch.long, device=dev)
            offs = torch.arange(grid, device=dev) * ps + ps // 2
            cy = (orig[:, 0, None] + offs[None, :])[:, :, None].expand(-1, grid, grid)
            cx = (orig[:, 1, None] + offs[None, :])[:, None, :].expand(-1, grid, grid)
            cy = cy.reshape(len(origins), -1)
            cx = cx.reshape(len(origins), -1)
            L = lab[cy, cx]  # [Nw, grid*grid], row-major
            pos_key = cy * W + cx
            if isolated:
                jobs = [(u, torch.nonzero((u == L).any(dim=1)).flatten()) for u in range(U)]
                bg = self._background(img)
            else:
                jobs = [(None, torch.nonzero((L >= 0).any(dim=1)).flatten())]
            for u, idx in jobs:
                if idx.numel() == 0:
                    continue
                out["windows"] += int(idx.numel())
                umask = self._unit_mask(labels, u) if u is not None else None
                sel = [origins[i] for i in idx.tolist()]
                start = 0
                for tiles in iter_tile_batches(page, sel, t, self.batch_size):
                    B = int(tiles.shape[0])
                    bidx = idx[start : start + B]
                    if umask is not None:
                        m = torch.stack([umask[i : i + t, j : j + t] for i, j in sel[start : start + B]])[:, None]
                        tiles = tiles * m + bg.view(1, 3, 1, 1) * (1 - m)
                    start += B
                    lb = L[bidx].reshape(-1)
                    pk = pos_key[bidx].reshape(-1)
                    tok, _, ink = self.model.encode(
                        tiles, mean=s.input_mean, std=s.input_std, ink_window=s.ink_window, ink_k=s.ink_k
                    )
                    if tok.shape[1] != grid * grid:
                        raise ValueError(
                            f"the model returns {tok.shape[1]} patch tokens per window, expected {grid * grid}"
                        )
                    inunit = (lb >= 0) if u is None else (lb == u)
                    keys_all.append(lb[inunit] * (H * W) + pk[inunit])
                    keep = inunit & (ink.reshape(-1) >= float(s.ink_threshold))
                    if not bool(keep.any()):
                        continue
                    x = F.normalize(tok.reshape(-1, tok.shape[-1])[keep], dim=1)
                    uu = lb[keep]
                    keys_kept.append(uu * (H * W) + pk[keep])
                    assign = torch.cdist(x, self.centers).argmin(dim=1)
                    res = F.normalize(x - self.centers[assign], dim=1)
                    buf.index_add_(0, uu * K + assign, res)
                    cnt.index_add_(0, uu * K + assign, torch.ones_like(uu))
                    msum.index_add_(0, uu, x)
                    kept.index_add_(0, uu, torch.ones_like(uu))

        def distinct(keys):
            if not keys:
                return np.zeros(U, np.int64)
            k = torch.unique(torch.cat(keys))
            return torch.bincount(k // (H * W), minlength=Ub)[:U].cpu().numpy().astype(np.int64)

        out.update(
            {
                "sums": buf.view(Ub, K, D)[:U].cpu().numpy(),
                "counts": cnt.view(Ub, K)[:U].cpu().numpy().astype(np.int32),
                "token_sum": msum[:U].cpu().numpy(),
                "tokens": kept[:U].cpu().numpy().astype(np.int64),
                "positions": distinct(keys_kept),
                "positions_all": distinct(keys_all),
            }
        )
        return out

    def _background(self, img: np.ndarray) -> torch.Tensor:
        """The page's median colour, normalised like the page."""
        s = self.settings
        sub = img[::4, ::4].reshape(-1, 3).astype(np.float32) / 255.0
        med = torch.from_numpy(np.median(sub, axis=0).astype(np.float32)).to(self.device)
        return (med - torch.tensor(s.input_mean, device=self.device)) / torch.tensor(s.input_std, device=self.device)

    def _unit_mask(self, labels: np.ndarray, u: int) -> torch.Tensor:
        """Float ``[H, W]`` mask of unit ``u`` dilated by ISOLATION_MARGIN."""
        cv2 = _cv()
        H, W = labels.shape
        ys, xs = np.nonzero(labels == u)
        m = np.zeros((H, W), np.float32)
        if ys.size:
            r = ISOLATION_MARGIN
            y0, y1 = max(0, ys.min() - r), min(H, ys.max() + r + 1)
            x0, x1 = max(0, xs.min() - r), min(W, xs.max() + r + 1)
            crop = (labels[y0:y1, x0:x1] == u).astype(np.uint8)
            k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * r + 1, 2 * r + 1))
            m[y0:y1, x0:x1] = cv2.dilate(crop, k).astype(np.float32)
        return torch.from_numpy(m).to(self.device)


# --------------------------------------------------------------------------
# cache
# --------------------------------------------------------------------------

_ARRAYS = ("sums", "counts", "token_sum", "tokens", "positions", "positions_all", "overlap_frac", "lattice")


class LineCache:
    """One ``.npz`` per page under ``<root>/<space fingerprint>/``; residual
    sums stored as float16."""

    def __init__(self, root: str | None, fingerprint: str):
        self.dir = Path(root) / fingerprint[:16] if root else None
        self.write_ok = True
        if self.dir is not None:
            self.dir.mkdir(parents=True, exist_ok=True)
            meta = self.dir / "descriptor_space.txt"
            if not meta.exists():
                meta.write_text(fingerprint + "\n", encoding="utf-8")

    @staticmethod
    def space(state_fingerprint: str, **settings) -> str:
        h = hashlib.sha256()
        h.update(state_fingerprint.encode())
        h.update(json.dumps({"lines_format": LINE_FORMAT, **settings}, sort_keys=True).encode())
        return h.hexdigest()

    def _file(self, path: Path, geometry: str) -> Path | None:
        if self.dir is None:
            return None
        st = os.stat(path)
        key = f"{Path(path).resolve()}|{st.st_size}|{st.st_mtime_ns}|{geometry}"
        return self.dir / (hashlib.sha1(key.encode("utf-8")).hexdigest()[:24] + ".npz")

    def get(self, path: Path, geometry: str) -> dict | None:
        try:
            f = self._file(path, geometry)
        except OSError:
            return None
        if f is None or not f.exists():
            return None
        try:
            with np.load(f, allow_pickle=False) as z:
                d = {k: z[k] for k in _ARRAYS}
                d.update(json.loads(str(z["info"])))
            d["sums"] = d["sums"].astype(np.float32)
            return d
        except Exception:
            return None

    def put(self, path: Path, geometry: str, enc: dict) -> None:
        if self.dir is None or not self.write_ok:
            return
        tmp = None
        try:
            f = self._file(path, geometry)
            tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npz")
            info = {k: int(enc[k]) for k in ("windows", "windows_total", "width", "height") if k in enc}
            arrays = {k: enc[k] for k in _ARRAYS}
            arrays["sums"] = enc["sums"].astype(np.float16)
            np.savez(tmp, info=np.array(json.dumps(info)), **arrays)
            os.replace(tmp, f)
        except OSError as exc:
            print(
                f"[WARN] line cache write failed ({exc}); continuing without the "
                "cache (free disk space or use --no-cache)",
                flush=True,
            )
            if tmp is not None:
                with contextlib.suppress(OSError):
                    tmp.unlink()
            self.write_ok = False


# --------------------------------------------------------------------------
# grouping and scores (one page at a time)
# --------------------------------------------------------------------------


def cosine_matrix_np(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, np.float64)
    S = np.clip(X @ X.T, -1.0, 1.0)
    return (S + S.T) / 2


def _robust_scale(values: np.ndarray) -> tuple[float, float]:
    med = float(np.median(values))
    mad = 1.4826 * float(np.median(np.abs(values - med)))
    return med, mad


@dataclass
class Grouping:
    groups: np.ndarray  # per unit: 0, 1, ... (A, B, ...) or -1 (ungrouped)
    max_merge_z: float  # largest standardised merge height between two
    #                          clusters of >= min_group units (NaN: none)
    grouped: bool  # False when the page had too few units to split


def _child_sizes(Z: np.ndarray, n: int) -> np.ndarray:
    size = np.ones(n + len(Z))
    for i in range(len(Z)):
        size[n + i] = Z[i, 3]
    return np.stack([size[Z[:, 0].astype(int)], size[Z[:, 1].astype(int)]], 1)


def _merge_z(D: np.ndarray, p: np.ndarray, q: np.ndarray, fallback: tuple[float, float]) -> float:
    """How far apart two clusters are, against the line distances inside them:
    (mean distance between ``p`` and ``q`` - median distance within p and
    within q) / (1.4826 x MAD of those). Small clusters (fewer than 3 pairs
    inside) use ``fallback`` (median, MAD of all the page's pairs)."""
    w = [D[np.ix_(m, m)][np.triu_indices(len(m), 1)] for m in (p, q) if len(m) > 1]
    W = np.concatenate(w) if w else np.zeros(0)
    med, mad = _robust_scale(W) if W.size >= 3 else fallback
    if mad <= 1e-12:
        med, mad = fallback
    if mad <= 1e-12:
        return float("inf") if float(D[np.ix_(p, q)].mean()) > med else 0.0
    return float((D[np.ix_(p, q)].mean() - med) / mad)


def _cut_z(
    Z: np.ndarray, D: np.ndarray, zs: np.ndarray, members: list[np.ndarray], value: float, min_group: int
) -> list[np.ndarray]:
    """The clusters of the ``z`` rule, bottom up over the dendrogram: a merge
    is undone when its z exceeds ``value``. A merge that only adds fewer
    than ``min_group`` units to a larger cluster does not stop the larger
    one from being split: the few units then join the nearest of its parts
    (an odd line merged last would otherwise hide every split below it)."""
    n = len(members) - len(Z)
    parts: list[list[np.ndarray]] = [[m] for m in members[:n]]
    for i, (a, b, _, _) in enumerate(Z):
        a, b = int(a), int(b)
        if zs[i] > value:
            parts.append(parts[a] + parts[b])
            continue
        big, small = (a, b) if len(members[a]) >= len(members[b]) else (b, a)
        targets = [j for j, m in enumerate(parts[big]) if len(m) >= min_group]
        if len(members[small]) < min_group and len(targets) > 1:
            sm = members[small]
            j = min(targets, key=lambda j: float(D[np.ix_(sm, parts[big][j])].mean()))
            pb = list(parts[big])
            pb[j] = np.concatenate([pb[j], sm])
            parts.append(pb)
        else:
            parts.append([members[n + i]])
    return parts[-1]


def group_units(
    X: np.ndarray, *, mode: str, value: float, max_groups: int, min_group: int = 2, min_units: int = 6, mass=None
) -> Grouping:
    """Groups of a page's units (rows of ``X``, L2-normalised).

    Average-linkage clustering on cosine distance, cut by ``mode``:

    * ``z``: a cluster is split into its two sub-clusters when they lie
      more than ``value`` robust standard deviations apart, measured against
      the line distances inside the two (see ``_merge_z`` and ``_cut_z``):
      two groups of similar size are split as readily as a small one;
    * ``distance``: at the cosine distance ``value``;
    * ``k``: into ``value`` clusters.

    Clusters of fewer than ``min_group`` units are ungrouped (-1). Of the
    rest, at most ``max_groups`` are kept (the clustering of their units is
    cut again into that many); groups are numbered by ``mass`` (default:
    size), largest first. A page with fewer than ``min_units`` units is one
    group. ``max_merge_z`` is the largest such z over the merges of two
    clusters of at least ``min_group`` units (the page's heterogeneity).
    """
    n = int(X.shape[0])
    mass = np.ones(n) if mass is None else np.asarray(mass, np.float64)
    if n == 0:
        return Grouping(np.zeros(0, int), float("nan"), False)
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    S = cosine_matrix_np(X)
    D = np.clip(1.0 - S, 0.0, 2.0)
    np.fill_diagonal(D, 0.0)
    mz = float("nan")
    Z = None
    members: list[np.ndarray] = []
    zs = np.zeros(0)
    if n >= 3:
        fallback = _robust_scale(D[np.triu_indices(n, 1)])
        Z = linkage(squareform(D, checks=False), method="average")
        members = [np.array([i]) for i in range(n)]
        zs = np.zeros(len(Z))
        for i, (a, b, _, _) in enumerate(Z):
            pa, pb = members[int(a)], members[int(b)]
            zs[i] = _merge_z(D, pa, pb, fallback)
            members.append(np.concatenate([pa, pb]))
        both = (_child_sizes(Z, n) >= min_group).all(1)
        if both.any():
            mz = float(zs[both].max())
    if n < max(3, min_units):
        return Grouping(np.zeros(n, int), mz, False)
    if mode == "k":
        lab = fcluster(Z, t=max(1, min(int(value), n)), criterion="maxclust")
    elif mode == "distance":
        lab = fcluster(Z, t=float(value), criterion="distance")
    elif mode == "z":
        parts = _cut_z(Z, D, zs, members, float(value), min_group)
        lab = np.zeros(n, int)
        for g, m in enumerate(parts, 1):
            lab[m] = g
    else:
        raise ValueError(mode)
    lab = np.asarray(lab, int)
    sizes = {g: int((lab == g).sum()) for g in set(lab.tolist())}
    big = [g for g in sizes if sizes[g] >= min_group]
    if len(big) > max_groups:
        idx = np.flatnonzero(np.isin(lab, big))
        sub = linkage(squareform(D[np.ix_(idx, idx)], checks=False), method="average")
        sl = fcluster(sub, t=int(max_groups), criterion="maxclust")
        lab = np.full(n, -1, int)
        lab[idx] = sl
        sizes = {g: int((lab == g).sum()) for g in set(sl.tolist())}
        big = [g for g in sizes if sizes[g] >= min_group]
    first = {}
    for i, g in enumerate(lab.tolist()):
        first.setdefault(g, i)
    order = sorted(big, key=lambda g: (-float(mass[lab == g].sum()), first[g]))
    remap = {g: r for r, g in enumerate(order)}
    groups = np.array([remap.get(g, -1) for g in lab.tolist()], int)
    return Grouping(groups, mz, True)


def shares_window(boxes: np.ndarray, reach: float) -> np.ndarray:
    """``[n, n]`` True where two boxes (``x, y, w, h``) are closer than
    ``reach`` in both x and y (they can fall in one window)."""
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    x0, y0, x1, y1 = b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    gx = np.maximum(0, np.maximum(x0[:, None], x0[None, :]) - np.minimum(x1[:, None], x1[None, :]))
    gy = np.maximum(0, np.maximum(y0[:, None], y0[None, :]) - np.minimum(y1[:, None], y1[None, :]))
    return (gx < reach) & (gy < reach)


def unit_scores(
    X: np.ndarray, groups: np.ndarray, near: np.ndarray | None = None, min_far: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Per unit: the mean cosine similarity to the other units of its group
    (NaN when ungrouped or alone) and to the other units of the page that
    share no window with it (``near``), or to all other units when fewer
    than ``min_far`` share none (short pages: a few far units would make a
    noisy reference).
    """
    n = int(X.shape[0])
    S = cosine_matrix_np(X)
    sim_group = np.full(n, np.nan)
    sim_page = np.full(n, np.nan)
    for i in range(n):
        ref = np.ones(n, bool)
        ref[i] = False
        if near is not None:
            far = ref & ~near[i]
            if far.sum() >= min_far:
                ref = far
        if ref.any():
            sim_page[i] = float(S[i, ref].mean())
        if groups[i] >= 0:
            m = groups == groups[i]
            m[i] = False
            if m.any():
                sim_group[i] = float(S[i, m].mean())
    return sim_group, sim_page


def robust_z(v: np.ndarray, min_n: int = 8, mad_floor: float = 0.0) -> np.ndarray:
    """(v - median) / max(1.4826 MAD, mad_floor) over the finite values; NaN
    with fewer than ``min_n`` values or no spread."""
    v = np.asarray(v, np.float64)
    out = np.full(v.shape, np.nan)
    f = np.isfinite(v)
    if f.sum() < max(3, min_n):
        return out
    med, mad = _robust_scale(v[f])
    mad = max(mad, float(mad_floor))
    if mad <= 1e-12:
        return out
    out[f] = (v[f] - med) / mad
    return out


def size_fit(log_size: np.ndarray, score: np.ndarray, min_n: int = 20) -> tuple[float, float] | None:
    """Robust (Huber) line ``score = a + b log_size``; None with fewer than
    ``min_n`` finite pairs or no spread in size."""
    log_size = np.asarray(log_size, np.float64)
    score = np.asarray(score, np.float64)
    f = np.isfinite(log_size) & np.isfinite(score)
    if f.sum() < min_n or np.ptp(log_size[f]) < 1e-9:
        return None
    from sklearn.linear_model import HuberRegressor

    try:
        r = HuberRegressor(max_iter=500).fit(log_size[f][:, None], score[f])
    except Exception:
        return None
    return float(r.intercept_), float(r.coef_[0])


def auc(pos: Sequence[float], neg: Sequence[float]) -> float:
    """Probability that a positive scores above a negative (ties count half);
    NaN when either side is empty."""
    pos = np.asarray([p for p in pos if np.isfinite(p)], np.float64)
    neg = np.asarray([q for q in neg if np.isfinite(q)], np.float64)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    from scipy.stats import rankdata

    r = rankdata(np.concatenate([pos, neg]))
    u = r[: pos.size].sum() - pos.size * (pos.size + 1) / 2
    return float(u / (pos.size * neg.size))
