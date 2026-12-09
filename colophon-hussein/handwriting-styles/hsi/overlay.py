"""Page overlays for ``lines``: colour = group, shade = how unlike the page.

Groups take fixed hues in order: A green (the group with the most ink,
usually the main text), B pink, C blue, then orange, violet, aqua. The
solid tabs of A, B and C stay apart for colour-blind readers; the pale
tints may not, so every unit carries a tab with its line number and group
letter, and a group is never told by the tint alone.

The shade of a unit's tint says how unlike the rest of its page it is (its
``z_page``): four clearly separated steps, pale for typical lines and dark
for lines very unlike the page. The page's least typical lines carry a black
badge with their rank (1 = least like the page). Ungrouped units (like no
group of the page) get a grey tint of the same steps, a white tab and a
dashed outline; units with too little ink are hatched grey. The tint is
multiplied onto the page, so the ink stays visible. Reference boxes are
black and white frames.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

GROUP_HUES = ("#008a17", "#ee7fac", "#257de0", "#f47230", "#6a4ce2", "#00b894")
GROUP_NAMES = ("green", "pink", "blue", "orange", "violet", "aqua")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
UNGROUPED = -1
TOO_SMALL = -2
TEXT_INK = (25, 25, 25)
HATCH_RGB = (150, 150, 150)
BADGE_RGB = (0, 0, 0)
TINT_ALPHA = 0.8
SHADE_Z = (-1.0, -2.0, -3.0)  # z_page cuts between the four shades
SHADE_NAMES = ("typical", "somewhat unlike", "unlike", "very unlike")


def shade_of(z: float) -> int:
    """Shade step (0 typical ... 3 very unlike the page) of a ``z_page``;
    0 when it is undefined."""
    if z is None or not np.isfinite(z):
        return 0
    return int(sum(z < c for c in SHADE_Z))


# --------------------------------------------------------------------------
# colour
# --------------------------------------------------------------------------


def _hex(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], np.float64) / 255.0


def _to_linear(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _srgb_from_linear(c):
    c = np.clip(np.asarray(c, np.float64), 0, None)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def srgb_to_oklab(rgb) -> np.ndarray:
    r, g, b = _to_linear(rgb)
    l_ = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m_ = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s_ = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return np.array(
        [
            0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
            1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
            0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
        ]
    )


def oklab_to_linear(lab) -> np.ndarray:
    L, a, b = lab
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    lc, m, s = l_**3, m_**3, s_**3
    return np.array(
        [
            4.0767416621 * lc - 3.3077115913 * m + 0.2309699292 * s,
            -1.2684380046 * lc + 2.6097574011 * m - 0.3413193965 * s,
            -0.0041960863 * lc - 0.7034186147 * m + 1.7076147010 * s,
        ]
    )


def ramp_colour(hue_hex: str, t: float) -> tuple[int, int, int]:
    """RGB (0-255) at ``t`` in [0, 1] of the single-hue ramp of ``hue_hex``:
    0 pale (OKLab L 0.92), 1 dark (L 0.52), chroma rising with ``t`` and
    reduced only as far as needed to stay inside sRGB."""
    L0, a0, b0 = srgb_to_oklab(_hex(hue_hex))
    C0 = float(np.hypot(a0, b0))
    h = float(np.arctan2(b0, a0))
    t = float(np.clip(t, 0.0, 1.0))
    L = 0.92 - 0.40 * t
    C = max(0.05, C0 * (0.45 + 0.55 * t))
    for _ in range(60):
        lin = oklab_to_linear((L, C * np.cos(h), C * np.sin(h)))
        if lin.min() >= -1e-6 and lin.max() <= 1 + 1e-6:
            break
        C *= 0.95
    rgb = _srgb_from_linear(np.clip(lin, 0, 1))
    return tuple(int(round(v)) for v in np.clip(rgb * 255, 0, 255))


def shade_colour(group: int, shade: int) -> tuple[int, int, int]:
    """Tint of a unit of ``group`` at shade step ``shade`` (0-3)."""
    return ramp_colour(GROUP_HUES[group % len(GROUP_HUES)], int(shade) / 3.0)


def neutral_colour(shade: int) -> tuple[int, int, int]:
    """Grey tint at shade step ``shade`` (0-3), for ungrouped units: same
    lightness steps as the group ramps, no hue."""
    L = 0.92 - 0.40 * int(shade) / 3.0
    rgb = _srgb_from_linear(oklab_to_linear((L, 0.0, 0.0)))
    return tuple(int(round(v)) for v in np.clip(rgb * 255, 0, 255))


def hue_rgb(group: int) -> tuple[int, int, int]:
    return tuple(int(round(v * 255)) for v in _hex(GROUP_HUES[group % len(GROUP_HUES)]))


# --------------------------------------------------------------------------
# drawing helpers
# --------------------------------------------------------------------------


def _cv():
    from .pages import _cv as get

    return get()


def _font_for_height(px: float) -> tuple[float, int]:
    cv2 = _cv()
    (_, h), _ = cv2.getTextSize("0A", cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1)
    scale = max(0.3, float(px) / max(h, 1))
    return scale, max(1, int(round(scale * 1.4)))


def _text(img, s, org, scale, thick, halo=True, ink=TEXT_INK):
    cv2 = _cv()
    if halo:
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick + max(2, thick), cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, ink, thick, cv2.LINE_AA)


def _luminance(rgb) -> float:
    c = _to_linear(np.asarray(rgb, np.float64) / 255.0)
    return float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])


def text_ink_on(fill) -> tuple[int, int, int]:
    """Dark or white text, whichever contrasts more with ``fill``."""
    L = _luminance(fill)
    dark = (L + 0.05) / (_luminance(TEXT_INK) + 0.05)
    white = 1.05 / (L + 0.05)
    return (255, 255, 255) if white > dark else TEXT_INK


def _dashed(img, contour: np.ndarray, colour, thick: int, dash: int, offset=(0, 0)):
    """Dashed closed polyline along a contour (``[N, 1, 2]``)."""
    cv2 = _cv()
    pts = contour.reshape(-1, 2).astype(np.float64) + np.array(offset, np.float64)
    if len(pts) < 2:
        return
    pts = np.vstack([pts, pts[:1]])
    seg = np.diff(pts, axis=0)
    lens = np.hypot(seg[:, 0], seg[:, 1])
    total = float(lens.sum())
    if total <= 0:
        return
    s = np.arange(0.0, total, float(dash))
    cum = np.concatenate([[0.0], np.cumsum(lens)])

    def at(d):
        i = int(np.clip(np.searchsorted(cum, d, side="right") - 1, 0, len(lens) - 1))
        f = 0.0 if lens[i] == 0 else (d - cum[i]) / lens[i]
        return pts[i] + f * seg[i]

    for k in range(0, len(s), 2):
        a = at(s[k])
        b = at(min(total, s[k] + dash))
        cv2.line(img, tuple(int(round(v)) for v in a), tuple(int(round(v)) for v in b), colour, thick, cv2.LINE_AA)


def _hatch(shape, spacing: int) -> np.ndarray:
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    return ((xx + yy) // max(2, spacing)) % 3 == 0


def unit_boxes(lab: np.ndarray, U: int) -> list[tuple[int, int, int, int] | None]:
    """Pixel bounding box ``(x0, y0, x1, y1)`` of every unit (None if empty)."""
    out: list[tuple[int, int, int, int] | None] = [None] * U
    if U == 0:
        return out
    ys, xs = np.nonzero(lab >= 0)
    if ys.size == 0:
        return out
    ks = lab[ys, xs]
    big = np.iinfo(np.int64).max
    x0 = np.full(U, big)
    y0 = np.full(U, big)
    x1 = np.full(U, -1)
    y1 = np.full(U, -1)
    np.minimum.at(x0, ks, xs)
    np.minimum.at(y0, ks, ys)
    np.maximum.at(x1, ks, xs)
    np.maximum.at(y1, ks, ys)
    for k in range(U):
        if x1[k] >= 0:
            out[k] = (int(x0[k]), int(y0[k]), int(x1[k]) + 1, int(y1[k]) + 1)
    return out


# --------------------------------------------------------------------------
# the overlay
# --------------------------------------------------------------------------


def render(
    img: np.ndarray,
    lab: np.ndarray,
    groups: Sequence[int],
    shades: Sequence[int],
    labels: Sequence[str],
    ranks: Sequence[int] | None = None,
    boxes: Sequence[Sequence[float]] = (),
    box_scale: float = 1.0,
    legend: Sequence[str] = (),
    group_counts: Sequence[int] = (),
    n_ungrouped: int = 0,
    n_small: int = 0,
    shaded: bool = True,
) -> np.ndarray:
    """Overlay of one page.

    ``img`` RGB uint8 and ``lab`` (unit per pixel, -1 none) of the same
    size; per unit its group (>= 0, UNGROUPED or TOO_SMALL), its shade step
    (0 typical ... 3 very unlike the page), its tab text and its rank badge
    (``ranks``: 1, 2, ... or 0 for none). ``boxes`` (``[x, y, w, h]``,
    multiplied by ``box_scale``) are drawn as frames. ``shaded`` False: the
    page had too few lines to shade (said in the legend). Returns the
    overlay with a legend band on top.
    """
    cv2 = _cv()
    H, W = lab.shape
    U = len(groups)
    ranks = list(ranks) if ranks is not None else [0] * U
    paper = np.median(img[::8, ::8].reshape(-1, 3), axis=0)
    tint = np.ones((U + 1, 3), np.float64)  # last row: no tint
    for k in range(U):
        g = int(groups[k])
        if g >= 0:
            tint[k] = np.array(shade_colour(g, shades[k])) / 255.0
        elif g == UNGROUPED:
            tint[k] = np.array(neutral_colour(shades[k])) / 255.0
    idx = np.where(lab >= 0, lab, U)
    factor = (1.0 - TINT_ALPHA) + TINT_ALPHA * tint[idx]
    small = np.array([int(g) == TOO_SMALL for g in groups] + [False])
    hatch_px = small[idx] & _hatch(lab.shape, max(3, W // 400))
    factor[hatch_px] = (1.0 - TINT_ALPHA) + TINT_ALPHA * np.array(HATCH_RGB) / 255.0
    out = np.clip(img.astype(np.float64) * factor, 0, 255).astype(np.uint8)

    lw = max(1, int(round(W / 1500)))
    # reference boxes first: the line marks stay readable on top of them
    for b in boxes:
        x, y, w, h = (float(v) * box_scale for v in b)
        p0 = (int(round(x)), int(round(y)))
        p1 = (int(round(x + w)), int(round(y + h)))
        cv2.rectangle(out, p0, p1, (0, 0, 0), lw + 2, cv2.LINE_AA)
        cv2.rectangle(out, p0, p1, (255, 255, 255), lw, cv2.LINE_AA)

    bbs = unit_boxes(lab, U)
    heights = [b[3] - b[1] for b in bbs if b is not None]
    med_h = float(np.median(heights)) if heights else 24.0
    for k, bb in enumerate(bbs):
        if bb is None:
            continue
        x0, y0, x1, y1 = bb
        m = (lab[y0:y1, x0:x1] == k).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        g = int(groups[k])
        if g >= 0:
            col = ramp_colour(GROUP_HUES[g % len(GROUP_HUES)], 1.0)
            cv2.drawContours(out, cnts, -1, col, lw, cv2.LINE_AA, offset=(x0, y0))
        elif g == UNGROUPED:
            for c in cnts:
                _dashed(out, c, (0, 0, 0), lw + 1, max(6, int(med_h / 3)), offset=(x0, y0))
        else:
            cv2.drawContours(out, cnts, -1, HATCH_RGB, lw, cv2.LINE_AA, offset=(x0, y0))

    # tabs: solid group hue (white for ungrouped, grey for too small) + text,
    # left of the unit; then the rank badges (black, white number), placed
    # where they cover no tab
    fs, ft = _font_for_height(min(max(med_h * 0.42, 9.0), 36.0))
    pad = max(2, int(round(med_h * 0.08)))
    tabs = []
    for k, bb in enumerate(bbs):
        if bb is None or not labels[k]:
            continue
        x0, y0, x1, y1 = bb
        g = int(groups[k])
        (tw, th), base = cv2.getTextSize(labels[k], cv2.FONT_HERSHEY_SIMPLEX, fs, ft)
        tab_w, tab_h = tw + 2 * pad, th + base + 2 * pad
        tx = x0 - tab_w - pad if x0 - tab_w - pad >= 0 else x0
        ty = int(round((y0 + y1) / 2 - tab_h / 2))
        ty = min(max(ty, 0), max(0, H - tab_h))
        fill = hue_rgb(g) if g >= 0 else ((255, 255, 255) if g == UNGROUPED else (205, 205, 205))
        cv2.rectangle(out, (tx, ty), (tx + tab_w, ty + tab_h), fill, -1)
        cv2.rectangle(out, (tx, ty), (tx + tab_w, ty + tab_h), (0, 0, 0), 1)
        _text(out, labels[k], (tx + pad, ty + pad + th), fs, ft, halo=False, ink=text_ink_on(fill))
        tabs.append((tx, ty, tx + tab_w, ty + tab_h))
    for k, bb in enumerate(bbs):
        if bb is not None and ranks[k]:
            _badge(out, str(int(ranks[k])), bb, med_h, pad, fs, ft, tabs, lab, k)
    return _with_legend(
        out,
        legend,
        group_counts,
        n_ungrouped,
        n_small,
        bool(len(boxes)),
        paper,
        shaded,
        max([int(r) for r in ranks] + [0]),
    )


def _badge(
    img,
    s: str,
    bb,
    med_h: float,
    pad: int,
    fs: float,
    ft: int,
    avoid: Sequence[tuple[int, int, int, int]],
    lab: np.ndarray | None = None,
    k: int = -1,
) -> None:
    """Black badge with a white number for unit ``k`` with box ``bb``: just
    right of it, else inside its right end, else inside its left end (after
    its tab), whichever is first on the page, covers none of the tabs
    ``avoid`` and, along its middle row, no other unit of ``lab`` (the next
    piece of a cut line)."""
    cv2 = _cv()
    H, W = img.shape[:2]
    x0, y0, x1, y1 = bb
    bs, bt = fs * 1.25, max(ft + 1, 2)
    (tw, th), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, bs, bt)
    bw, bh = tw + 3 * pad, th + base + 2 * pad
    by = int(round((y0 + y1) / 2 - bh / 2))
    by = min(max(by, 0), max(0, H - bh))

    def hits(bx):
        return [a for a in avoid if not (bx + bw <= a[0] or bx >= a[2] or by + bh <= a[1] or by >= a[3])]

    ym = int(np.clip(round((y0 + y1) / 2), 0, H - 1))

    def other(bx):
        if lab is None:
            return False
        r = lab[ym, max(0, bx) : max(0, bx + bw)]
        return bool(((r >= 0) & (r != k)).any())

    cands = [int(x1) + pad, int(x1) - bw - pad, int(x0) + pad]
    if hits(int(x0) + pad):  # a tab inside the left end: after it
        cands.append(max(a[2] for a in hits(int(x0) + pad)) + pad)
    ok = [bx for bx in cands if bx >= 0 and bx + bw <= W]
    bx = next(
        (bx for bx in ok if not hits(bx) and not other(bx)),
        next((bx for bx in ok if not hits(bx)), ok[0] if ok else max(0, W - bw)),
    )
    cv2.rectangle(img, (bx, by), (bx + bw, by + bh), BADGE_RGB, -1)
    cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (255, 255, 255), 1)
    cv2.putText(
        img, s, (bx + (bw - tw) // 2, by + pad + th), cv2.FONT_HERSHEY_SIMPLEX, bs, (255, 255, 255), bt, cv2.LINE_AA
    )


def _wrap(lines: Sequence[str], width: int, fs: float, ft: int) -> list[str]:
    """Greedy word wrap to ``width`` pixels."""
    cv2 = _cv()
    out = []
    for s in lines:
        cur = ""
        for w in str(s).split(" "):
            t = f"{cur} {w}" if cur else w
            if cur and cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs, ft)[0][0] > width:
                out.append(cur)
                cur = w
            else:
                cur = t
        out.append(cur)
    return out


def _badge_text(max_rank: int) -> str:
    if max_rank <= 1:
        return "= least like the page"
    if max_rank == 2:
        return "= least like the page, then 2"
    if max_rank == 3:
        return "= least like the page, then 2, 3"
    return f"= least like the page, then 2 to {max_rank}"


def _with_legend(
    img: np.ndarray,
    lines: Sequence[str],
    group_counts: Sequence[int],
    n_ungrouped: int,
    n_small: int,
    has_boxes: bool,
    paper,
    shaded: bool,
    max_rank: int,
) -> np.ndarray:
    """Legend band above the page: the groups, then the shades and badges
    (swatches as they look on this page), then text. Each block wraps onto
    further rows when the page is narrow."""
    cv2 = _cv()
    H, W = img.shape[:2]
    row = max(26, int(round(W / 45)))
    fs, ft = _font_for_height(row * 0.42)
    half = row // 3
    gap, sgap = row // 2, row // 5
    paper = np.asarray(paper, np.float64)

    def on_paper(rgb):
        f = (1.0 - TINT_ALPHA) + TINT_ALPHA * np.asarray(rgb, np.float64) / 255.0
        return tuple(int(v) for v in np.clip(paper * f, 0, 255))

    def tw(s):
        return cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, fs, ft)[0][0]

    # an item = (width, draw(band, x, yc)); a block = items kept on one row
    # where they fit, continued on the next row otherwise
    def text_item(s, after=gap):
        def draw(band, x, yc):
            _text(band, s, (x, yc + half // 2 + 2), fs, ft, halo=False)

        return (tw(s) + after, draw)

    def swatch_item(rgb, outline=(0, 0, 0)):
        def draw(band, x, yc):
            band[yc - half : yc + half, x : x + row] = rgb
            cv2.rectangle(band, (x, yc - half), (x + row, yc + half), outline, 1)

        return (row + sgap, draw)

    def hatch_item():
        def draw(band, x, yc):
            sw = np.full((2 * half, row, 3), 255, np.uint8)
            sw[_hatch(sw.shape[:2], 3)] = HATCH_RGB
            band[yc - half : yc + half, x : x + row] = sw
            cv2.rectangle(band, (x, yc - half), (x + row, yc + half), HATCH_RGB, 1)

        return (row + sgap, draw)

    def box_item():
        def draw(band, x, yc):
            cv2.rectangle(band, (x, yc - half), (x + row, yc + half), (0, 0, 0), 3)
            cv2.rectangle(band, (x, yc - half), (x + row, yc + half), (255, 255, 255), 1)

        return (row + sgap, draw)

    def badge_item():
        def draw(band, x, yc):
            cv2.rectangle(band, (x, yc - half), (x + row, yc + half), BADGE_RGB, -1)
            cv2.putText(
                band,
                "1",
                (x + row // 3, yc + half // 2 + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                fs,
                (255, 255, 255),
                ft + 1,
                cv2.LINE_AA,
            )

        return (row + sgap, draw)

    blocks = []
    b1 = [[text_item("group:", after=sgap)]]
    for g, n in enumerate(group_counts):
        b1.append([swatch_item(hue_rgb(g)), text_item(f"{LETTERS[g % 26]} {n}")])
    if n_ungrouped:
        b1.append([swatch_item((255, 255, 255)), text_item(f"x like no group {n_ungrouped}")])
    if n_small:
        b1.append([hatch_item(), text_item(f"too little ink {n_small}")])
    if has_boxes:
        b1.append([box_item(), text_item("colophon box")])
    blocks.append(b1)
    if shaded:
        b2 = [[text_item("unlike the rest of the page:", after=sgap)]]
        for st, name in enumerate(SHADE_NAMES):
            b2.append([swatch_item(on_paper(shade_colour(0, st)), outline=(120, 120, 120)), text_item(name)])
        if max_rank:
            b2.append([badge_item(), text_item(_badge_text(max_rank))])
        blocks.append(b2)
    elif group_counts or n_ungrouped:
        blocks.append([[text_item("too few lines on this page to shade or rank them")]])
    else:
        blocks.append([[text_item("no line on this page has enough ink to judge")]])

    rows = []  # per row: [(x, draw), ...]
    for block in blocks:
        cur, x = [], gap
        for entry in block:
            w = sum(it[0] for it in entry)
            if cur and x + w > W - gap // 2:
                rows.append(cur)
                cur, x = [], gap + row // 2
            for it in entry:
                cur.append((x, it[1]))
                x += it[0]
        rows.append(cur)
    text = _wrap(lines, W - row, fs, ft)
    band = np.full((row * (len(rows) + len(text)) + row // 2, W, 3), 255, np.uint8)
    for i, items in enumerate(rows):
        yc = row * i + row // 2 + row // 6
        for x, draw in items:
            draw(band, x, yc)
    for i, s in enumerate(text):
        yc = row * (len(rows) + i) + row // 2 + row // 6
        _text(band, s, (gap, yc + half // 2 + 2), fs, ft, halo=False)
    return np.concatenate([band, img], axis=0)


def write_jpeg(path, img_rgb: np.ndarray, quality: int = 90) -> None:
    """JPEG from RGB, via encode + write (works for non-ASCII paths)."""
    cv2 = _cv()
    ok, buf = cv2.imencode(
        ".jpg", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        raise OSError(f"could not encode {path}")
    Path(path).write_bytes(buf.tobytes())
