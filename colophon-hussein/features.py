"""The 28 numbers per line that the learned model reads: layout, recognition confidence and text context."""

from typing import Any

import numpy as np

JUNK_CHARACTERS = 6  # shorter lines are junk
JUNK_WIDTH = 0.2  # narrower lines (share of the median width) are junk

LAYOUT = (
    "gap_before",
    "gap_after",
    "blank_before",
    "blank_after",
    "lines_after",
    "lines_before",
    "share_after",
    "is_tiny",
    "block_lines_before",
    "block_lines_after",
    "block_length",
    "block_position",
)
CONFIDENCE = (
    "confidence",
    "confidence_vs_page",
    "confidence_rank",
    "confidence_vs_previous",
    "confidence_vs_next",
    "confidence_window",
)
TEXT_CONTEXT = (
    "text_score",
    "text_score_previous",
    "text_score_2_before",
    "text_score_next",
    "text_score_2_after",
    "text_score_window_max",
    "text_score_window_mean",
    "text_score_rank",
    "text_score_vs_best",
    "text_score_minus_best",
)
COLUMNS = LAYOUT + CONFIDENCE + TEXT_CONTEXT


def line_features(page: dict[str, Any], text_scores: np.ndarray) -> np.ndarray:
    """One row of `COLUMNS` per line, as float32; missing values are NaN."""
    columns = {**layout_features(page), **confidence_features(page), **text_context_features(text_scores)}
    return np.column_stack([columns[name] for name in COLUMNS]).astype(np.float32)


def layout_features(page: dict[str, Any]) -> dict[str, np.ndarray]:
    """Gaps, place in the reading order and place in the block."""
    lines = page["lines"]
    n = len(lines)
    x0, y0, x1, y1 = np.array([line_bounds(line) for line in lines], dtype=float).reshape(n, 4).T
    mid_y = np.array([baseline_middle_y(line["baseline"]) for line in lines])
    w = np.maximum(x1 - x0, 1.0)
    median_h = max(float(np.median(np.maximum(y1 - y0, 1.0))), 1.0)
    n_characters = np.array([len((line["text"] or "").strip()) for line in lines])
    real = ~((n_characters < JUNK_CHARACTERS) | (w < JUNK_WIDTH * max(float(np.median(w)), 1.0)))
    spacing = line_spacing(x0, x1, w, mid_y, real, median_h)
    lines_before = (np.cumsum(real) - real).astype(float)
    lines_after = (real.sum() - np.cumsum(real)).astype(float)
    return {
        "gap_before": (mid_y - shifted(mid_y, 1)) / spacing,
        "gap_after": (shifted(mid_y, -1) - mid_y) / spacing,
        "blank_before": (y0 - shifted(y1, 1)) / median_h,
        "blank_after": (shifted(y0, -1) - y1) / median_h,
        "lines_after": lines_after,
        "lines_before": lines_before,
        "share_after": lines_after / np.maximum(lines_after + lines_before, 1),
        "is_tiny": (w < 0.05 * float(page["width"])).astype(float),
        **block_features(x0, x1, w, mid_y, real, spacing),
    }


def line_bounds(line: dict[str, Any]) -> tuple[float, float, float, float]:
    """The line's `(x0, y0, x1, y1)`, from its polygon or else its baseline."""
    points = np.asarray(line.get("polygon") or line["baseline"], dtype=float)
    x0, y0 = points.min(0)
    x1, y1 = points.max(0)
    return float(x0), float(y0), float(x1), float(y1)


def baseline_middle_y(baseline: list[list[float]]) -> float:
    """The y of the point halfway along the baseline."""
    points = np.asarray(baseline, dtype=float)
    if len(points) < 2:
        return float(points[0, 1])
    steps = np.hypot(*np.diff(points, axis=0).T)
    half, walked = steps.sum() / 2, 0.0
    for k, step in enumerate(steps):
        if walked + step >= half and step > 0:
            return float(points[k, 1] + (half - walked) / step * (points[k + 1, 1] - points[k, 1]))
        walked += step
    return float(points[0, 1])


def shifted(values: np.ndarray, k: int) -> np.ndarray:
    """`out[i] = values[i - k]`, NaN where there is no such line."""
    out = np.full(len(values), np.nan)
    if k > 0:
        out[k:] = values[:-k]
    elif k < 0:
        out[:k] = values[-k:]
    else:
        out[:] = values
    return out


def line_spacing(x0, x1, w, mid_y, real, median_h) -> float:
    """The median vertical step between consecutive overlapping real lines (else 1.3 line heights)."""
    steps = []
    for i in range(1, len(x0)):
        if real[i] and real[i - 1]:
            overlap = min(x1[i], x1[i - 1]) - max(x0[i], x0[i - 1])
            step = mid_y[i] - mid_y[i - 1]
            if overlap >= 0.5 * min(w[i], w[i - 1]) and 0.3 * median_h < step < 4 * median_h:
                steps.append(step)
    return float(np.median(steps)) if steps else 1.3 * median_h


def block_features(x0, x1, w, mid_y, real, spacing) -> dict[str, np.ndarray]:
    """Place in the block: a run of real lines that overlap and follow at most 1.6 line spacings apart."""
    n = len(x0)
    block = np.full(n, -1)
    current, previous = -1, None
    for i in range(n):
        if not real[i]:
            continue
        continues = False
        if previous is not None:
            overlap = min(x1[i], x1[previous]) - max(x0[i], x0[previous])
            step = mid_y[i] - mid_y[previous]
            continues = overlap >= 0.3 * min(w[i], w[previous]) and 0 < step <= 1.6 * spacing
        if not continues:
            current += 1
        block[i] = current
        previous = i
    before, after, length = (np.full(n, np.nan) for _ in range(3))
    for b in range(current + 1):
        members = np.where(block == b)[0]
        before[members] = np.arange(len(members))
        after[members] = len(members) - 1 - np.arange(len(members))
        length[members] = len(members)
    return {
        "block_lines_before": before,
        "block_lines_after": after,
        "block_length": length,
        "block_position": before / np.maximum(length - 1, 1),
    }


def confidence_features(page: dict[str, Any]) -> dict[str, np.ndarray]:
    """The recognition confidence, compared with the page and the neighbouring lines."""
    confidence = np.array([np.nan if line["confidence"] is None else line["confidence"] for line in page["lines"]])
    n = len(confidence)
    median = float(np.nanmedian(confidence)) if np.isfinite(confidence).any() else np.nan
    rank = np.empty(n)
    rank[np.argsort(np.nan_to_num(confidence, nan=-1.0), kind="stable")] = np.arange(n)
    window = np.vstack([shifted(confidence, k) for k in (-2, -1, 0, 1, 2)])
    window_mean = np.full(n, np.nan)
    known = np.isfinite(window).any(0)
    window_mean[known] = np.nanmean(window[:, known], 0)
    return {
        "confidence": confidence,
        "confidence_vs_page": confidence - median,
        "confidence_rank": rank / max(n - 1, 1),
        "confidence_vs_previous": confidence - shifted(confidence, 1),
        "confidence_vs_next": confidence - shifted(confidence, -1),
        "confidence_window": window_mean - median,
    }


def text_context_features(scores: np.ndarray) -> dict[str, np.ndarray]:
    """The line's text score, its neighbours' scores, and how it compares with the page's best line."""
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    p1, p2, n1, n2 = shifted(scores, 1), shifted(scores, 2), shifted(scores, -1), shifted(scores, -2)
    rank = np.empty(n)
    rank[np.argsort(-scores, kind="stable")] = np.arange(n)
    best = scores.max()
    return {
        "text_score": scores,
        "text_score_previous": p1,
        "text_score_2_before": p2,
        "text_score_next": n1,
        "text_score_2_after": n2,
        "text_score_window_max": np.nanmax(np.vstack([p2, p1, scores, n1, n2]), 0),
        "text_score_window_mean": np.nanmean(np.vstack([p1, scores, n1]), 0),
        "text_score_rank": rank,
        "text_score_vs_best": scores / (best + 1e-9),
        "text_score_minus_best": scores - best,
    }
