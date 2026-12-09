"""Synthetic pages in the workshop's metadata.jsonl format: text lines of
random strokes, the last lines of each page in a second hand, with Kraken-
like polygons and a reference (colophon) box around the second hand."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

WIDTH, HEIGHT = 640, 600
LINE_STEP = 46
FIRST = 40


def _style(writer: int):
    r = np.random.default_rng(1000 + writer)
    return dict(
        thickness=int(r.integers(1, 5)),
        slant=float(r.uniform(-0.6, 0.6)),
        amp=float(r.uniform(4, 12)),
        freq=float(r.uniform(0.05, 0.3)),
        colour=tuple(int(c) for c in r.integers(0, 90, size=3)),
    )


def _draw_line(img, rng, y, x0, x1, st):
    import cv2

    x = x0
    while x < x1 - 30:
        n = int(rng.integers(6, 16))
        xs = x + np.arange(n) * 3
        ys = y + st["amp"] * np.sin(st["freq"] * xs + rng.uniform(0, 6)) + st["slant"] * np.arange(n)
        pts = np.stack([xs, np.clip(ys, y - 16, y + 16)], 1).astype(np.int32)
        cv2.polylines(img, [pts], False, st["colour"], st["thickness"])
        x += n * 3 + int(rng.integers(6, 16))


def make_split(
    root: Path,
    n_pages: int = 3,
    main: int = 3,
    second: int = 9,
    n_second: int = 2,
    seed: int = 0,
    with_reference: bool = True,
    paper=(232, 232, 232),
) -> Path:
    """``root/metadata.jsonl`` + ``root/images/<id>.jpg``; returns the jsonl path."""
    import cv2

    rng = np.random.default_rng(seed)
    (root / "images").mkdir(parents=True, exist_ok=True)
    recs = []
    for p in range(n_pages):
        img = np.zeros((HEIGHT, WIDTH, 3), np.uint8) + np.array(paper, np.uint8)
        img += rng.integers(0, 12, size=img.shape, dtype=np.uint8)
        ys = list(range(FIRST, HEIGHT - 30, LINE_STEP))
        lines = []
        for i, y in enumerate(ys):
            writer = second if i >= len(ys) - n_second else main
            _draw_line(img, rng, y, 30, WIDTH - 30, _style(writer))
            poly = [[24, y - 20], [WIDTH - 24, y - 20], [WIDTH - 24, y + 20], [24, y + 20]]
            lines.append(
                {
                    "text": f"line {i}",
                    "baseline": [[24, y + 8], [WIDTH - 24, y + 8]],
                    "polygon": poly,
                    "confidence": 0.9,
                }
            )
        pid = f"{p + 1:04d}"
        cv2.imwrite(str(root / "images" / f"{pid}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        rec = {
            "id": pid,
            "file_name": f"images/{pid}.jpg",
            "width": WIDTH,
            "height": HEIGHT,
            "manuscript": f"m{p // 2 + 1:04d}",
            "lines": lines,
        }
        if with_reference:
            y0 = ys[len(ys) - n_second] - 20
            y1 = ys[-1] + 20
            rec["colophons"] = [
                {
                    "boxes": [[24, y0, WIDTH - 48, y1 - y0]],
                    "lines": list(range(len(ys) - n_second, len(ys))),
                    "features": {"script_change": "yes" if p % 2 == 0 else "no", "script_colour_change": "no"},
                }
            ]
        recs.append(rec)
    meta = root / "metadata.jsonl"
    meta.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return meta
