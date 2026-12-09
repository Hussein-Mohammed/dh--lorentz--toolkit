"""``lines``: group the text lines of each page by handwriting style.

Input: a JSON-lines file with one page per line, in the format of the
Lorentz workshop's ``metadata.jsonl``: ``file_name`` (relative to the
file's folder, or to ``--images``) and ``lines``, each with a ``polygon``
(a list of [x, y] in page pixels, as Kraken gives it) and optionally a
``baseline``; ``id``, ``width``, ``height`` and ``manuscript`` are used when
present. Pages with ``colophons`` (train and dev) also get their reference
boxes drawn and the measures of ``summary.json``.

Per page, every line (or, with ``--segment-width``, every horizontal piece
of a line) is described by the VLAD of the patch tokens inside it (see
``hsi/lines.py``); the page is embedded once. Units with too little ink
(``--min-positions``) are left out. The other units of a page are grouped
by average-linkage clustering on cosine distance. A cluster is split in
two when the mean distance between its two halves lies more than
``--split-z`` robust standard deviations above the distances between lines
inside the halves. Clusters of one unit are "ungrouped" (x); the group with
the most ink is A, then B, C.

Scores per unit:
  sim_group   mean cosine similarity to the other units of its group
  sim_page    mean cosine similarity to the units of the page that share no
              224-pixel window with it (their tokens share no context)
  typicality  sim_page minus its expected value for the unit's amount of
              ink (a robust line fitted over the run's units; short units
              score lower whatever their hand)
  z_page      typicality as a robust z-score within the page (negative =
              less like the rest of the page)

Overlays: colour = group (A green, B pink, C blue; per page); shade =
how unlike the rest of the page a unit is, from its z_page: typical (z >= -1),
somewhat unlike (-1 to -2), unlike (-2 to -3), very unlike (below -3). The
--mark least typical units of a page (default 3) carry a black badge with
their rank (1 = least like the page). Ungrouped units are shaded in grey.
Pages with fewer than 8 described units are neither shaded nor ranked.

Outputs (in --out):
  overlays/<page>.jpg  the pages with the units tinted by group and shade
  thumbs/<page>.jpg    the same at most 1000 pixels high, for index.html
  index.html           all pages; click for a viewer (arrow keys, space
                       shows the original page)
  lines.csv            per Kraken line (or piece): status, group, scores, text
  pages.csv            per page: groups, their sizes, heterogeneity
  summary.json         settings, fits, label-free checks and, with reference
                       boxes, the measures
  scatter.png          sim_page against ink amount (needs matplotlib)
"""

from __future__ import annotations

import html
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..encoder import _progress
from ..lines import (
    LineCache,
    LineEncoder,
    auc,
    baseline_fraction,
    geometry_key,
    group_units,
    label_map,
    lattice_counts,
    load_rgb_raw,
    page_units,
    prepare_page,
    robust_z,
    shares_window,
    size_fit,
    unit_scores,
    vlad_from_sums,
)
from ..overlay import GROUP_HUES, LETTERS, SHADE_NAMES, SHADE_Z, TOO_SMALL, UNGROUPED, render, shade_of, write_jpeg
from ..pages import PagePrefetcher, _cv, window_stride
from ..postprocess import pca_apply
from ..report import out_dir, print_table, run_record, safe_folder_name, write_csv, write_failed, write_json
from ..runtime import Runtime

OUTPUTS = ("lines.csv", "pages.csv", "summary.json", "index.html", "scatter.png")
FEATURES = ("script_change", "script_colour_change", "highlight")
MIN_UNITS = 6  # pages with fewer described units are not split
MIN_GROUP = 2  # smaller clusters are ungrouped
Z_MIN_UNITS = 8  # z_page needs this many described units
THUMB_HEIGHT = 1000
REF_IN, REF_OUT = 0.8, 0.2  # baseline share inside a reference box


@dataclass
class Page:
    pid: str
    manuscript: str
    order: int
    path: Path
    record: dict
    units: list
    skipped: dict[int, str]
    width: int | None = None
    height: int | None = None
    enc: dict | None = None
    error: str | None = None
    colophons: list[dict] = field(default_factory=list)
    size: np.ndarray | None = None  # ink positions (source scale)
    groups: np.ndarray | None = None  # >= 0, UNGROUPED, TOO_SMALL
    grouped: bool = False
    max_merge_z: float = float("nan")
    sim_group: np.ndarray | None = None
    sim_page: np.ndarray | None = None
    typical: np.ndarray | None = None
    z_page: np.ndarray | None = None
    rank: np.ndarray | None = None
    shade: np.ndarray | None = None  # 0 typical ... 3 very unlike the page
    mark: np.ndarray | None = None  # rank badge (1, 2, ...) or 0
    ref: np.ndarray | None = None  # [n_colophons, U] baseline share in boxes
    overlay: str | None = None
    thumb: str | None = None
    band: float = 0.0  # legend band, share of the overlay height

    @property
    def boxes(self):
        return [b for c in self.colophons for b in c["boxes"]]


# --------------------------------------------------------------------------
# input
# --------------------------------------------------------------------------


def _split_list(values) -> list[str]:
    out = []
    for v in values or []:
        out += [s.strip() for s in str(v).split(",") if s.strip()]
    return out


def _int_or_none(v):
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0 else None


def read_pages(meta, images=None, ids=None, manuscripts=None, limit: int = 0, segment_width: float = 0.0) -> list[Page]:
    meta = Path(meta)
    base = Path(images) if images else meta.resolve().parent
    want_ids = set(_split_list(ids))
    want_ms = set(_split_list(manuscripts))
    pages: list[Page] = []
    seen = set()
    with open(meta, encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"[ERROR] {meta}, line {n}: not JSON ({exc})") from None
            if not isinstance(r, dict):
                raise SystemExit(f"[ERROR] {meta}, line {n}: not a page record")
            pid = str(r.get("id", n))
            ms = str(r.get("manuscript", "") or "")
            if want_ids and pid not in want_ids:
                continue
            if want_ms and ms not in want_ms:
                continue
            if pid in seen:
                raise SystemExit(f"[ERROR] {meta}: page id {pid!r} occurs twice")
            seen.add(pid)
            fn = r.get("file_name")
            lines = r.get("lines") if isinstance(r.get("lines"), list) else []
            units, skipped = page_units(lines, segment_width)
            pg = Page(
                pid,
                ms,
                len(pages),
                (base / str(fn)) if fn else Path(""),
                r,
                units,
                skipped,
                width=_int_or_none(r.get("width")),
                height=_int_or_none(r.get("height")),
            )
            if not fn:
                pg.error = "the record has no file_name"
            for c in (r.get("colophons") or []) if isinstance(r.get("colophons"), list) else []:
                if not isinstance(c, dict):
                    continue
                boxes = [
                    b
                    for b in (c.get("boxes") or [])
                    if isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)
                ]
                feats = c.get("features") if isinstance(c.get("features"), dict) else {}
                lns = [i for i in (c.get("lines") or []) if isinstance(i, int)]
                if boxes:
                    pg.colophons.append(
                        {"boxes": boxes, "lines": lns, "features": {k: str(v) for k, v in feats.items()}}
                    )
            pages.append(pg)
            if limit and len(pages) >= limit:
                break
    if want_ids:
        missing = want_ids - {p.pid for p in pages}
        if missing:
            print(
                f"[WARN] {len(missing)} of the requested page ids are not in {meta}: {sorted(missing)[:5]}", flush=True
            )
    return pages


# --------------------------------------------------------------------------
# embedding
# --------------------------------------------------------------------------


def _empty_enc(K: int, D: int) -> dict:
    return {
        "sums": np.zeros((0, K, D), np.float32),
        "counts": np.zeros((0, K), np.int32),
        "token_sum": np.zeros((0, D), np.float32),
        "tokens": np.zeros(0, np.int64),
        "positions": np.zeros(0, np.int64),
        "positions_all": np.zeros(0, np.int64),
        "overlap_frac": np.zeros(0),
        "lattice": np.zeros(0, np.int64),
        "windows": 0,
        "windows_total": 0,
    }


def _embed(rt: Runtime, pages: list[Page], args) -> None:
    s = rt.state.settings
    K, D = (int(v) for v in rt.state.codebook.shape)
    enc = LineEncoder(rt.model, rt.state.codebook, s, batch_size=args.batch_size)
    root = (
        None if args.no_cache else str(Path(args.cache_dir or (Path(args.state).resolve().parent / "cache")) / "lines")
    )
    cache = LineCache(
        root, LineCache.space(rt.state.fingerprint, scale=float(args.scale), gray=bool(args.gray), context=args.context)
    )
    todo, geos, n_cached = [], {}, 0
    for i, pg in enumerate(pages):
        if pg.error:
            continue
        if not pg.path.is_file():
            pg.error = f"image not found: {pg.path}"
            continue
        if not pg.units:
            pg.enc = _empty_enc(K, D)
            continue
        geos[i] = geometry_key(pg.units, args.overlap)
        hit = cache.get(pg.path, geos[i])
        if hit is not None and hit["tokens"].shape[0] == len(pg.units):
            w, h = hit.get("width"), hit.get("height")
            if pg.width and pg.height and w and h and (w, h) != (pg.width, pg.height):
                pg.error = f"the image is {w} x {h} pixels, its record says {pg.width} x {pg.height}"
                print(f"[skip] {pg.pid}: {pg.error}", flush=True)
                continue
            pg.enc = hit
            pg.width, pg.height = pg.width or w, pg.height or h
            n_cached += 1
        else:
            todo.append(i)
    if n_cached:
        print(f"[cache] {n_cached} of {len(geos)} pages cached" + ("; embedding the rest" if todo else ""), flush=True)
    if not todo:
        return
    stride = window_stride(s.tile_size, s.overlap)
    pf = PagePrefetcher([pages[i].path for i in todo], s.tile_size, threads=args.threads, loader=load_rgb_raw)
    for j, _p, img, err in _progress(pf, len(todo), "lines", not args.quiet):
        pg = pages[todo[j]]
        if err is not None:
            pg.error = str(err)
            print(f"[skip] {pg.pid}: {err}", flush=True)
            continue
        h, w = img.shape[:2]
        if pg.width and pg.height and (w, h) != (pg.width, pg.height):
            pg.error = f"the image is {w} x {h} pixels, its record says {pg.width} x {pg.height}"
            print(f"[skip] {pg.pid}: {pg.error}", flush=True)
            continue
        pg.width, pg.height = w, h
        prep = prepare_page(img, args.scale, s.tile_size, gray=args.gray, stride=stride)
        lab, over = label_map(pg.units, prep.shape[0], prep.shape[1], args.scale, args.overlap)
        e = enc.encode(prep, lab, len(pg.units), isolated=args.context == "isolated")
        e["overlap_frac"] = over
        e["lattice"] = lattice_counts(lab, len(pg.units), s.tile_size, s.patch_size, stride)
        e["width"], e["height"] = w, h
        cache.put(pg.path, geos[todo[j]], e)
        e["sums"] = e["sums"].astype(np.float16).astype(np.float32)  # as a cached run
        pg.enc = e


# --------------------------------------------------------------------------
# descriptors, groups and scores
# --------------------------------------------------------------------------


def _descriptors(pg: Page, args, gamma: float) -> np.ndarray:
    if args.aggregate == "mean":
        return pg.enc["token_sum"].astype(np.float32)
    return vlad_from_sums(pg.enc["sums"], gamma, intra=args.aggregate == "vlad")


def _normalise(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return np.where(n > 0, X / np.maximum(n, 1e-12), 0.0)


def _group(rt: Runtime, pages: list[Page], args, mode, value) -> dict:
    s = rt.state.settings
    stats = None
    if args.pca == "state":
        stats = rt.pca_stats(384)
        print(
            f"[pca] the fit state's PCA-whitening ({int(stats['components'].shape[1])} "
            f"dimensions, fitted on whole pages)",
            flush=True,
        )
    reach = (s.tile_size - s.patch_size) / float(args.scale)
    by_distance: dict[int, list[float]] = {d: [] for d in range(11)}
    for pg in pages:
        if pg.enc is None:
            continue
        U = len(pg.units)
        pg.size = pg.enc["positions"].astype(np.float64) / float(args.scale) ** 2
        pg.groups = np.full(U, TOO_SMALL, int)
        for a in ("sim_group", "sim_page", "typical", "z_page", "rank"):
            setattr(pg, a, np.full(U, np.nan))
        pg.shade = np.zeros(U, int)
        pg.mark = np.zeros(U, int)
        valid = np.flatnonzero((pg.size >= args.min_positions) & (pg.enc["tokens"] > 0))
        if valid.size == 0:
            continue
        X = _descriptors(pg, args, s.power_gamma)[valid]
        if stats is not None:
            X = pca_apply(torch.from_numpy(np.ascontiguousarray(X)), stats, device=rt.device).numpy()
        X = _normalise(X.astype(np.float64))
        gr = group_units(
            X,
            mode=mode,
            value=value,
            max_groups=args.max_groups,
            min_group=MIN_GROUP,
            min_units=MIN_UNITS,
            mass=pg.size[valid],
        )
        near = None
        if args.context == "page":
            near = shares_window(np.array([pg.units[k].bbox() for k in valid]), reach)
        sg, sp = unit_scores(X, gr.groups, near)
        pg.groups[valid] = np.where(gr.groups >= 0, gr.groups, UNGROUPED)
        pg.grouped, pg.max_merge_z = gr.grouped, gr.max_merge_z
        pg.sim_group[valid] = sg
        pg.sim_page[valid] = sp
        S = X @ X.T
        lines = np.array([pg.units[k].line for k in valid])
        iu = np.triu_indices(valid.size, 1)
        d = np.abs(lines[iu[0]] - lines[iu[1]])
        for dd in range(11):
            by_distance[dd] += S[iu][d == dd].tolist()
    # length adjustment over the run
    ls_all, sp_all = [], []
    for pg in pages:
        if pg.groups is not None:
            v = pg.groups != TOO_SMALL
            ls_all += np.log(pg.size[v]).tolist()
            sp_all += pg.sim_page[v].tolist()
    fit_page = size_fit(np.array(ls_all), np.array(sp_all))
    med_all = float(np.nanmedian(sp_all)) if sp_all else float("nan")
    mads = []
    for pg in pages:
        if pg.groups is None:
            continue
        v = pg.groups != TOO_SMALL
        exp = (fit_page[0] + fit_page[1] * np.log(pg.size)) if fit_page else med_all
        pg.typical = np.where(v, pg.sim_page - exp, np.nan)
        t = pg.typical[np.isfinite(pg.typical)]
        if t.size >= Z_MIN_UNITS:
            mads.append(1.4826 * float(np.median(np.abs(t - np.median(t)))))
    mad_floor = 0.25 * float(np.median(mads)) if mads else 0.0
    from scipy.stats import rankdata

    for pg in pages:
        if pg.groups is None:
            continue
        pg.z_page = robust_z(pg.typical, min_n=Z_MIN_UNITS, mad_floor=mad_floor)
        f = np.isfinite(pg.z_page)
        if f.any():
            pg.rank = np.full(len(pg.units), np.nan)
            pg.rank[f] = rankdata(pg.typical[f], method="min")
    # shade: how unlike the rest of the page (z_page); badges: the least typical
    for pg in pages:
        if pg.groups is None:
            continue
        for k in range(len(pg.units)):
            pg.shade[k] = shade_of(pg.z_page[k]) if pg.groups[k] != TOO_SMALL else 0
        if args.mark > 0 and np.isfinite(pg.z_page).any():
            order = [k for k in np.argsort(pg.typical, kind="stable") if np.isfinite(pg.z_page[k])][: args.mark]
            for r, k in enumerate(order, 1):
                pg.mark[k] = r
    return {
        "length_fit_sim_page": (
            {"intercept": fit_page[0], "slope_per_log_positions": fit_page[1]} if fit_page else None
        ),
        "shade_z_cuts": list(SHADE_Z),
        "z_mad_floor": mad_floor,
        "similarity_by_line_distance": {
            str(dd): ({"pairs": len(v), "median": float(np.median(v))} if v else None) for dd, v in by_distance.items()
        },
    }


# --------------------------------------------------------------------------
# measures
# --------------------------------------------------------------------------


def _boot(rows: list[dict], key: str, n_boot: int = 1000, seed: int = 0) -> dict:
    vals = [(r["manuscript"], r[key]) for r in rows if np.isfinite(r.get(key, np.nan))]
    if not vals:
        return {"colophons": 0}
    ms = sorted({m for m, _ in vals})
    by = {m: [v for mm, v in vals if mm == m] for m in ms}
    x = np.array([v for _, v in vals])
    out = {
        "colophons": len(vals),
        "manuscripts": len(ms),
        "mean": float(x.mean()),
        "manuscript_weighted_mean": float(np.mean([np.mean(by[m]) for m in ms])),
    }
    if len(ms) >= 2:
        rng = np.random.default_rng(seed)
        means = []
        for _ in range(n_boot):
            pick = rng.choice(len(ms), len(ms), replace=True)
            means.append(np.mean(np.concatenate([by[ms[i]] for i in pick])))
        out["ci95"] = [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
    return out


def _delta(rows: list[dict], key: str, feat: str, n_boot: int = 1000, seed: int = 0):
    vals = [
        (r["manuscript"], r[key], r["features"].get(feat) == "yes") for r in rows if np.isfinite(r.get(key, np.nan))
    ]
    yes = [v for _, v, f in vals if f]
    no = [v for _, v, f in vals if not f]
    if not yes or not no:
        return None
    ms = sorted({m for m, _, _ in vals})
    by = {m: [(v, f) for mm, v, f in vals if mm == m] for m in ms}
    out = {"yes_minus_no": float(np.mean(yes) - np.mean(no))}
    if len(ms) < 2:
        return out
    rng = np.random.default_rng(seed)
    ds = []
    for _ in range(n_boot):
        pick = [x for i in rng.choice(len(ms), len(ms), replace=True) for x in by[ms[i]]]
        y = [v for v, f in pick if f]
        n = [v for v, f in pick if not f]
        if y and n:
            ds.append(np.mean(y) - np.mean(n))
    if ds:
        out["ci95"] = [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]
    return out


def _any_ref(pg: Page) -> np.ndarray:
    """Per unit: the largest share of its baseline inside one colophon's boxes."""
    if pg.ref is None or not pg.ref.size:
        return np.zeros(len(pg.units))
    return np.nan_to_num(pg.ref, nan=0.0).max(axis=0)


def _measures(pages: list[Page]) -> dict | None:
    """Colophon units (>= 80% of their baseline inside the colophon's boxes)
    against the page's other units (<= 20% inside any colophon's boxes),
    per colophon; units in between are left out."""
    rows = []
    n_col = n_excl_pos = n_excl_neg = 0
    pos_z, neg_z = [], []
    pos_out = pos_n = neg_out = neg_n = 0
    for pg in pages:
        if not pg.colophons or pg.groups is None:
            continue
        v = pg.groups != TOO_SMALL
        anyf = _any_ref(pg)
        neg = v & (anyf <= REF_OUT)
        h = np.array([u.bbox()[3] for u in pg.units], np.float64)
        rel_h = h / np.median(h[v]) if v.any() else h
        allpos = v & (anyf >= REF_IN)
        pos_z += (-pg.z_page[allpos]).tolist()
        neg_z += (-pg.z_page[neg]).tolist()
        pos_out += int((pg.groups[allpos] != 0).sum())
        pos_n += int(allpos.sum())
        neg_out += int((pg.groups[neg] != 0).sum())
        neg_n += int(neg.sum())
        for ci, c in enumerate(pg.colophons):
            n_col += 1
            pos = v & (pg.ref[ci] >= REF_IN)
            if not pos.any():
                n_excl_pos += 1
                continue
            if not neg.any():
                n_excl_neg += 1
                continue
            nl = len(c["lines"])
            rows.append(
                {
                    "manuscript": pg.manuscript or pg.pid,
                    "features": c["features"],
                    "lines": ("unknown" if nl == 0 else "1" if nl == 1 else "2" if nl == 2 else "3+"),
                    "style": auc(-pg.sim_page[pos], -pg.sim_page[neg]),
                    "style_length_adjusted": auc(-pg.typical[pos], -pg.typical[neg]),
                    "control_short": auc(-np.log(pg.size[pos]), -np.log(pg.size[neg])),
                    "control_height": auc(rel_h[pos], rel_h[neg]),
                    "outside_A": float((pg.groups[pos] != 0).mean()),
                }
            )
    if not n_col:
        return None
    scores = ("style", "style_length_adjusted", "control_short", "control_height")
    out = {
        "definition": (
            "per colophon: its units (>= 80% of the baseline inside its boxes) "
            "against the page's units with <= 20% inside any colophon box; "
            "AUC = probability that a colophon unit scores as less like the "
            "page than another unit (0.5 = no separation). style: -sim_page; "
            "style_length_adjusted: -typicality; control_short: shorter "
            "(less ink); control_height: taller polygon. Means over colophons, "
            "manuscript-weighted means and 95% manuscript-bootstrap intervals."
        ),
        "colophons": n_col,
        "colophons_scored": len(rows),
        "excluded_no_colophon_unit": n_excl_pos,
        "excluded_no_other_unit": n_excl_neg,
        "auc": {k: _boot(rows, k) for k in scores},
        "by_feature": {},
        "by_colophon_lines": {},
        "pooled_auc_z_page": auc(pos_z, neg_z),
        "share_not_in_group_A": {
            "colophon_units": pos_out / pos_n if pos_n else None,
            "other_units": neg_out / neg_n if neg_n else None,
        },
    }
    for feat in FEATURES:
        out["by_feature"][feat] = {
            "yes": {
                k: _boot([r for r in rows if r["features"].get(feat) == "yes"], k)
                for k in ("style_length_adjusted", "control_short")
            },
            "no": {
                k: _boot([r for r in rows if r["features"].get(feat) != "yes"], k)
                for k in ("style_length_adjusted", "control_short")
            },
            "difference_style_length_adjusted": _delta(rows, "style_length_adjusted", feat),
        }
    for nl in ("1", "2", "3+", "unknown"):
        out["by_colophon_lines"][nl] = _boot([r for r in rows if r["lines"] == nl], "style_length_adjusted")
    return out


def _label_free(pages: list[Page]) -> dict:
    import warnings

    from scipy.stats import spearmanr

    rho_raw, rho_adj, hz = [], [], []
    n_split = 0
    for pg in pages:
        if pg.groups is None:
            continue
        n_split += int(len(set(pg.groups[pg.groups >= 0].tolist())) >= 2)
        v = pg.groups != TOO_SMALL
        if v.sum() >= Z_MIN_UNITS and np.ptp(pg.size[v]) > 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r1 = spearmanr(pg.sim_page[v], np.log(pg.size[v])).correlation
                r2 = spearmanr(pg.typical[v], np.log(pg.size[v])).correlation
            if np.isfinite(r1):
                rho_raw.append(r1)
            if np.isfinite(r2):
                rho_adj.append(r2)
        if pg.grouped and np.isfinite(pg.max_merge_z):
            hz.append(pg.max_merge_z)
    het = None
    if hz:
        med = float(np.median(hz))
        mad = 1.4826 * float(np.median(np.abs(np.array(hz) - med)))
        het = {"pages": len(hz), "median": med, "mad": mad, "upper_fence": med + 3 * mad}
    return {
        "size_bias_spearman_sim_page": (float(np.mean(rho_raw)) if rho_raw else None),
        "size_bias_spearman_typicality": (float(np.mean(rho_adj)) if rho_adj else None),
        "heterogeneity_max_merge_z": het,
        "pages_with_two_or_more_groups": n_split,
    }


# --------------------------------------------------------------------------
# outputs
# --------------------------------------------------------------------------


def _f4(v):
    return f"{v:.4f}" if v is not None and np.isfinite(v) else ""


def _letter(g: int) -> str:
    return LETTERS[g % 26] if g >= 0 else ("x" if g == UNGROUPED else "")


def _render(pages: list[Page], args, out: Path) -> None:
    cv2 = _cv()
    od, td = out / "overlays", out / "thumbs"
    od.mkdir(parents=True, exist_ok=True)
    td.mkdir(parents=True, exist_ok=True)
    used = set()
    todo = [pg for pg in pages if pg.groups is not None]
    unit_word = "pieces" if args.segment_width else "lines"
    for pg in _progress(todo, len(todo), "overlays", not args.quiet):
        try:
            img = load_rgb_raw(pg.path)
        except OSError as exc:
            print(f"[WARN] {pg.pid}: no overlay ({exc})", flush=True)
            continue
        h, w = img.shape[:2]
        r = 1.0
        if args.max_side and max(h, w) > args.max_side:
            r = args.max_side / float(max(h, w))
            img = cv2.resize(img, (max(1, int(round(w * r))), max(1, int(round(h * r)))), interpolation=cv2.INTER_AREA)
        lab, _ = label_map(pg.units, img.shape[0], img.shape[1], r, args.overlap)
        labels = []
        for k, u in enumerate(pg.units):
            num = str(u.line) if (u.segment == 0 and not args.no_numbers) else ""
            labels.append(num + _letter(int(pg.groups[k])))
        n_groups = int(pg.groups.max()) + 1 if (pg.groups >= 0).any() else 0
        counts = [int((pg.groups == g).sum()) for g in range(n_groups)]
        note = "" if pg.grouped else " | too few lines to split: one group"
        legend = [
            f"page {pg.pid}"
            + (f" | {pg.manuscript}" if pg.manuscript else "")
            + f" | {len(pg.units)} {unit_word}{note}",
            "colour = group of similar hands on this page (A = the group with the most "
            "ink); colours do not carry across pages. Darker = less like the rest of the "
            "page.",
            "tab numbers = line index in the metadata (from 0). The model also sees ink colour and script size.",
        ]
        ov = render(
            img,
            lab,
            pg.groups.tolist(),
            pg.shade.tolist(),
            labels,
            ranks=pg.mark.tolist(),
            boxes=[] if args.no_reference else pg.boxes,
            box_scale=r,
            legend=legend,
            group_counts=counts,
            n_ungrouped=int((pg.groups == UNGROUPED).sum()),
            n_small=int((pg.groups == TOO_SMALL).sum()),
            shaded=bool(np.isfinite(pg.z_page).any()),
        )
        name = safe_folder_name(pg.pid)
        while name.casefold() in used:
            name += "_"
        used.add(name.casefold())
        write_jpeg(od / f"{name}.jpg", ov, quality=args.quality)
        pg.band = (ov.shape[0] - img.shape[0]) / float(ov.shape[0])
        th = ov
        if ov.shape[0] > THUMB_HEIGHT:
            f = THUMB_HEIGHT / float(ov.shape[0])
            th = cv2.resize(ov, (max(1, int(round(ov.shape[1] * f))), THUMB_HEIGHT), interpolation=cv2.INTER_AREA)
        write_jpeg(td / f"{name}.jpg", th, quality=85)
        pg.overlay, pg.thumb = f"overlays/{name}.jpg", f"thumbs/{name}.jpg"


def _colophon_caption(pg: Page) -> list[str]:
    out = []
    for ci, c in enumerate(pg.colophons, 1):
        letters = []
        for ln in c["lines"]:
            ks = [k for k, u in enumerate(pg.units) if u.line == ln]
            if not ks:
                letters.append("-")
                continue
            ls = "".join(_letter(int(pg.groups[k])) or "." for k in ks)
            letters.append(ls)
        lines = (
            f"lines {c['lines'][0]}-{c['lines'][-1]}"
            if len(c["lines"]) > 1
            else (f"line {c['lines'][0]}" if c["lines"] else "no line")
        )
        flags = ", ".join(k.replace("_", " ") for k in FEATURES if c["features"].get(k) == "yes")
        out.append(f"colophon {ci}: {lines} → {' '.join(letters) or '-'}" + (f" ({flags})" if flags else ""))
    return out


_VIEWER_JS = r"""
const main = document.querySelector('main');
const cards = Array.from(document.querySelectorAll('figure'));
const view = document.getElementById('view'), vimg = document.getElementById('vimg');
const vorig = document.getElementById('vorig'), vcap = document.getElementById('vcap');
let cur = -1, orig = false;
// in the order shown on the page (the order menu moves the cards)
function visible() {
  return Array.from(main.querySelectorAll('figure')).filter(c => c.style.display !== 'none');
}
function setOrig(c, on) {
  orig = on;
  if (on) {
    const band = parseFloat(c.dataset.band) || 0;
    vorig.style.top = (100 * band) + '%'; vorig.style.height = (100 * (1 - band)) + '%';
    vorig.src = c.dataset.original;
  }
  vorig.style.display = on ? 'block' : 'none';
}
function show(i) {
  const v = visible(); if (!v.length) return;
  cur = (i + v.length) % v.length; setOrig(v[cur], false);
  vimg.src = v[cur].dataset.overlay; vcap.innerHTML = v[cur].querySelector('figcaption').innerHTML;
  view.style.display = 'flex';
}
cards.forEach(c => c.querySelector('a').addEventListener('click', e => {
  e.preventDefault(); show(visible().indexOf(c)); }));
document.addEventListener('keydown', e => {
  if (view.style.display !== 'flex') return;
  if (e.key === 'ArrowRight') show(cur + 1);
  else if (e.key === 'ArrowLeft') show(cur - 1);
  else if (e.key === 'Escape') view.style.display = 'none';
  else if (e.key === ' ') { e.preventDefault(); setOrig(visible()[cur], !orig); }
});
view.addEventListener('click', e => { if (e.target === view) view.style.display = 'none'; });
function apply() {
  const only = document.getElementById('only').checked;
  const order = document.getElementById('order').value;
  cards.forEach(c => c.style.display = (!only || c.dataset.script === '1') ? '' : 'none');
  const sorted = cards.slice().sort((a, b) => order === 'mixed'
    ? (parseFloat(b.dataset.het) - parseFloat(a.dataset.het)) || (a.dataset.i - b.dataset.i)
    : a.dataset.i - b.dataset.i);
  sorted.forEach(c => main.appendChild(c));
}
document.getElementById('only').addEventListener('change', apply);
document.getElementById('order').addEventListener('change', apply);
"""


def _index_html(path: Path, pages: list[Page], summary: dict, has_ref: bool, mark: int = 3) -> None:
    from urllib.parse import quote

    shown = sorted([p for p in pages if p.thumb], key=lambda p: (p.manuscript, p.order))
    cards = []
    for i, pg in enumerate(shown):
        n_groups = int(pg.groups.max()) + 1 if (pg.groups >= 0).any() else 0
        sizes = " ".join(f"{LETTERS[g]} {int((pg.groups == g).sum())}" for g in range(n_groups))
        nx = int((pg.groups == UNGROUPED).sum())
        if nx:
            sizes += f" x {nx}"
        het = pg.max_merge_z if np.isfinite(pg.max_merge_z) else -1e9
        cap = [
            f"<b>{html.escape(pg.pid)}</b> {html.escape(pg.manuscript)}",
            html.escape(sizes or "no line described")
            + (f" · mixed z {pg.max_merge_z:.1f}" if np.isfinite(pg.max_merge_z) else ""),
        ]
        cap += [html.escape(s) for s in _colophon_caption(pg)]
        script = any(c["features"].get("script_change") == "yes" for c in pg.colophons)
        try:
            orig = pg.path.resolve().as_uri()
        except ValueError:
            orig = ""
        ov, th = html.escape(quote(pg.overlay)), html.escape(quote(pg.thumb))
        cards.append(
            f'<figure data-i="{i}" data-het="{het}" data-script="{int(script)}" '
            f'data-band="{pg.band:.5f}" data-overlay="{ov}" '
            f'data-original="{html.escape(orig)}">'
            f'<a href="{ov}"><img src="{th}" '
            f'loading="lazy" alt="page {html.escape(pg.pid)}"></a>'
            f"<figcaption>{'<br>'.join(cap)}</figcaption></figure>"
        )
    head = ""
    m = summary.get("measures") or {}
    if m and m.get("auc"):

        def fmt(d):
            if not d or not d.get("colophons"):
                return "-"
            s = f"{d['mean']:.3f}"
            if "ci95" in d:
                s += f" [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"
            return s

        a = m["auc"]
        head = (
            f"<p><b>Measures</b> ({m['colophons_scored']} of {m['colophons']} colophons "
            f"scored): AUC style {fmt(a['style'])}; length-adjusted "
            f"{fmt(a['style_length_adjusted'])}; control, shorter line "
            f"{fmt(a['control_short'])}; control, taller line "
            f"{fmt(a['control_height'])}. 0.5 = no separation; see summary.json.</p>"
        )
    scatter = '<p><img src="scatter.png" style="max-width:640px"></p>' if (path.parent / "scatter.png").exists() else ""
    filt = (
        '<label><input type="checkbox" id="only"> only pages with a script change</label>'
        if has_ref
        else '<input type="checkbox" id="only" hidden>'
    )
    path.write_text(
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        "<title>Line groups</title><style>"
        "body{font-family:system-ui,sans-serif;margin:16px;color:#191919}"
        "main{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:16px}"
        "figure{margin:0}img{width:100%;border:1px solid #ccc}"
        "figcaption{font-size:13px;line-height:1.4}"
        "#view{display:none;position:fixed;inset:0;background:rgba(0,0,0,.85);"
        "flex-direction:column;align-items:center;justify-content:center;z-index:9}"
        "#vbox{position:relative;display:inline-block;line-height:0}"
        "#vimg{max-width:96vw;max-height:88vh;width:auto;border:0;background:#fff}"
        "#vorig{position:absolute;left:0;width:100%;border:0;display:none;"
        "background:#fff}"
        "#vcap{color:#fff;font-size:14px;margin-top:6px;text-align:center}"
        ".bar{margin:8px 0 16px}</style></head><body>"
        "<h1>Line groups by handwriting style</h1>"
        "<p>Colour = group of similar hands on the page: A (the group with the most "
        "ink) green, B pink, C blue; x = like no group (grey); hatched = too little "
        "ink. Groups are per page: colours do not carry across pages. Shade = how "
        "unlike the rest of the page a line is: pale = typical, dark = very unlike. "
        + (
            f"Black badges 1 to {mark} = the page's lines least like the rest. "
            if mark > 1
            else "Black badge 1 = the page's line least like the rest. "
            if mark == 1
            else ""
        )
        + "Click a page: arrow keys for the next page (in the order shown), space for "
        "the original page, Esc to close.</p>"
        + head
        + scatter
        + f'<div class="bar">{filt} &nbsp; <label>order <select id="order">'
        '<option value="page">manuscript and page</option>'
        '<option value="mixed">most mixed first</option></select></label></div>'
        "<main>\n" + "\n".join(cards) + "\n</main>"
        '<div id="view"><div id="vbox"><img id="vimg" alt=""><img id="vorig" alt="">'
        '</div><div id="vcap"></div></div>'
        f"<script>{_VIEWER_JS}</script></body></html>\n",
        encoding="utf-8",
    )


def _scatter(path: Path, pages: list[Page], fit) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    xs, ys, cs = [], [], []
    for pg in pages:
        if pg.groups is None:
            continue
        v = pg.groups != TOO_SMALL
        anyf = _any_ref(pg)
        xs += pg.size[v].tolist()
        ys += pg.sim_page[v].tolist()
        cs += (anyf[v] >= REF_IN).tolist()
    if not xs:
        return
    xs, ys, cs = np.array(xs), np.array(ys), np.array(cs, bool)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.scatter(xs[~cs], ys[~cs], s=4, c="#9c9c9c", alpha=0.5, linewidths=0, label="other units")
    if cs.any():
        ax.scatter(xs[cs], ys[cs], s=10, c="#f47230", alpha=0.9, linewidths=0, label="colophon units")
    if fit:
        gx = np.geomspace(xs.min(), xs.max(), 50)
        ax.plot(gx, fit[0] + fit[1] * np.log(gx), c="#191919", lw=1.5, label="expected for the ink amount")
    ax.set_xscale("log")
    from matplotlib.ticker import ScalarFormatter

    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_xlabel("inked patch positions (log scale)")
    ax.set_ylabel("sim_page")
    ax.legend(frameon=False, fontsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# the task
# --------------------------------------------------------------------------


def _mode(args):
    given = [
        m
        for m, v in (("z", args.split_z), ("distance", args.distance_threshold), ("k", args.n_clusters))
        if v is not None
    ]
    if len(given) > 1:
        raise SystemExit("[ERROR] give one of --split-z, --distance-threshold and --n-clusters")
    if not given:
        return "z", 3.0
    m = given[0]
    v = {"z": args.split_z, "distance": args.distance_threshold, "k": args.n_clusters}[m]
    if m == "k" and int(v) < 1:
        raise SystemExit("[ERROR] --n-clusters must be at least 1")
    if m == "distance" and v < 0:
        raise SystemExit("[ERROR] --distance-threshold must not be negative")
    return m, v


def run(args) -> int:
    mode, value = _mode(args)
    if args.pca == "state" and args.aggregate == "mean":
        raise SystemExit(
            "[ERROR] --pca state needs a VLAD aggregate (the fit state's PCA is fitted on VLAD descriptors)"
        )
    if not args.scale > 0:
        raise SystemExit("[ERROR] --scale must be positive")
    if not 1 <= args.max_groups <= len(GROUP_HUES):
        raise SystemExit(f"[ERROR] --max-groups must be between 1 and {len(GROUP_HUES)} (one colour per group)")
    if mode == "k" and int(value) > args.max_groups:
        print(
            f"[warn] --n-clusters {int(value)} is above --max-groups {args.max_groups}: "
            f"pages get at most {args.max_groups} groups",
            flush=True,
        )
    if args.segment_width < 0 or args.min_positions < 0 or args.mark < 0:
        raise SystemExit("[ERROR] --segment-width, --min-positions and --mark must not be negative")
    out = out_dir(args.out, OUTPUTS)
    for sub in ("overlays", "thumbs"):
        d = out / sub
        if d.is_dir():
            for f in d.glob("*.jpg"):
                try:
                    f.unlink()
                except PermissionError:
                    raise SystemExit(f"[ERROR] {f} is open in another program; close it") from None
    pages = read_pages(args.metadata, args.images, args.ids, args.manuscripts, args.limit, args.segment_width)
    if not pages:
        raise SystemExit(f"[ERROR] no pages selected from {args.metadata}")
    n_units = sum(len(p.units) for p in pages)
    print(
        f"[data] {len(pages)} pages, {n_units} {'line pieces' if args.segment_width else 'lines'} from {args.metadata}",
        flush=True,
    )
    rt = Runtime.from_args(args)
    if float(rt.state.settings.ink_threshold) <= 0:
        print(
            "[warn] the fit state has no ink gate (ink_threshold 0): every patch counts "
            "as inked, so --min-positions measures polygon area, not ink",
            flush=True,
        )
    _embed(rt, pages, args)
    for pg in pages:
        if pg.enc is not None:
            pg.ref = np.array([[baseline_fraction(u, c["boxes"]) for u in pg.units] for c in pg.colophons]).reshape(
                len(pg.colophons), len(pg.units)
            )
    fits = _group(rt, pages, args, mode, value)
    has_ref = any(p.colophons for p in pages)
    measures = _measures(pages) if has_ref else None
    label_free = _label_free(pages)
    h = label_free["heterogeneity_max_merge_z"]
    if h:
        print(
            f"[groups] page heterogeneity (largest merge, robust z): median "
            f"{h['median']:.2f}, upper fence (median + 3 MAD) {h['upper_fence']:.2f}",
            flush=True,
        )
    print(f"[groups] {label_free['pages_with_two_or_more_groups']} pages have two or more groups", flush=True)
    described = [p for p in pages if p.groups is not None]
    summary = {
        "pages": len(pages),
        "pages_described": len(described),
        "pages_failed": sum(1 for p in pages if p.error),
        "units": n_units,
        "units_grouped": int(sum((p.groups >= 0).sum() for p in described)),
        "units_ungrouped": int(sum((p.groups == UNGROUPED).sum() for p in described)),
        "units_too_little_ink": int(sum((p.groups == TOO_SMALL).sum() for p in described)),
        "grouping": {
            "mode": mode,
            "value": value,
            "max_groups": args.max_groups,
            "min_group": MIN_GROUP,
            "min_units": MIN_UNITS,
            "linkage": "average",
            "distance": "cosine",
        },
        "descriptor": {
            "aggregate": args.aggregate,
            "pca": args.pca,
            "min_positions": args.min_positions,
            "scale": args.scale,
            "segment_width": args.segment_width,
            "context": args.context,
            "gray": bool(args.gray),
            "overlap": args.overlap,
        },
        "fits": fits,
        "label_free": label_free,
        "measures": measures,
    }
    if (out / "scatter.png").exists():
        (out / "scatter.png").unlink()
    fp = fits.get("length_fit_sim_page")
    _scatter(out / "scatter.png", pages, (fp["intercept"], fp["slope_per_log_positions"]) if fp else None)
    if not args.no_overlays:
        _render(pages, args, out)
        _index_html(out / "index.html", pages, summary, has_ref, args.mark)

    rows = []
    for pg in pages:
        lines = pg.record.get("lines") if isinstance(pg.record.get("lines"), list) else []
        by_line: dict[int, list[int]] = {}
        for k, u in enumerate(pg.units):
            by_line.setdefault(u.line, []).append(k)
        for li, ln in enumerate(lines):
            ln = ln if isinstance(ln, dict) else {}
            text = str(ln.get("text", "") or "")
            conf = ln.get("confidence")
            base = [pg.pid, pg.manuscript, li]
            tail = [len(text), conf if isinstance(conf, (int, float)) else ""]
            if li not in by_line or pg.groups is None:
                status = pg.skipped.get(li) or (f"page not described: {pg.error}" if pg.error else "page not described")
                rows.append(
                    base + ["", "", status] + [""] * 6 + tail + [""] * 9 + ([""] * 5 if has_ref else []) + [text]
                )
                continue
            for k in by_line[li]:
                u = pg.units[k]
                g = int(pg.groups[k])
                status = "grouped" if g >= 0 else "ungrouped" if g == UNGROUPED else "too little ink"
                x, y, w, h = u.bbox()
                lat = float(pg.enc["lattice"][k])
                cov = float(pg.enc["positions_all"][k]) / lat if lat > 0 else np.nan
                row = (
                    base
                    + [
                        u.segment,
                        u.segments,
                        status,
                        _letter(g),
                        int((pg.groups == g).sum()) if g >= 0 else "",
                        x,
                        y,
                        w,
                        h,
                    ]
                    + tail
                    + [
                        f"{pg.size[k]:.1f}",
                        _f4(cov),
                        _f4(float(pg.enc["overlap_frac"][k])),
                        _f4(pg.sim_group[k]),
                        _f4(pg.sim_page[k]),
                        _f4(pg.typical[k]),
                        _f4(pg.z_page[k]),
                        int(pg.rank[k]) if np.isfinite(pg.rank[k]) else "",
                        SHADE_NAMES[int(pg.shade[k])] if np.isfinite(pg.z_page[k]) else "",
                    ]
                )
                if has_ref:
                    ci = ""
                    fr = np.nan
                    if pg.colophons:
                        j = int(np.nanargmax(np.nan_to_num(pg.ref[:, k], nan=-1.0)))
                        fr = float(pg.ref[j, k])
                        if fr >= REF_IN:
                            ci = j + 1
                    feats = pg.colophons[ci - 1]["features"] if ci != "" else {}
                    row += [ci, _f4(fr)] + [feats.get(f, "") for f in FEATURES]
                row.append(text)
                rows.append(row)
    header = (
        [
            "page",
            "manuscript",
            "line",
            "segment",
            "segments",
            "status",
            "group",
            "group_size",
            "x",
            "y",
            "w",
            "h",
            "n_chars",
            "confidence",
            "ink_positions",
            "coverage",
            "overlap_fraction",
            "sim_group",
            "sim_page",
            "typicality",
            "z_page",
            "rank_in_page",
            "shade",
        ]
        + (["colophon", "reference_fraction"] + list(FEATURES) if has_ref else [])
        + ["text"]
    )
    write_csv(out / "lines.csv", header, rows)

    prow = []
    for pg in pages:
        status = pg.error or ("ok" if pg.groups is not None else "not described")
        n_groups = int(pg.groups.max()) + 1 if (pg.groups is not None and (pg.groups >= 0).any()) else 0
        sizes = ";".join(str(int((pg.groups == g).sum())) for g in range(n_groups))

        def cnt(c, pg=pg):
            return int((pg.groups == c).sum()) if pg.groups is not None else 0

        row = [
            pg.pid,
            pg.manuscript,
            str(pg.path),
            len(pg.record.get("lines") or []),
            len(pg.units),
            int((pg.groups != TOO_SMALL).sum()) if pg.groups is not None else 0,
            ("yes" if pg.grouped else "no: too few lines") if pg.groups is not None else "",
            n_groups,
            sizes,
            cnt(UNGROUPED),
            cnt(TOO_SMALL),
            _f4(pg.max_merge_z),
        ]
        if has_ref:
            row += [len(pg.colophons), "; ".join(_colophon_caption(pg)) if pg.groups is not None else ""]
        prow.append(row + [status])
    write_csv(
        out / "pages.csv",
        [
            "page",
            "manuscript",
            "file",
            "lines",
            "units",
            "units_described",
            "split",
            "groups",
            "group_sizes",
            "ungrouped",
            "too_little_ink",
            "heterogeneity_z",
        ]
        + (["colophons", "colophon_groups"] if has_ref else [])
        + ["status"],
        prow,
    )

    failed = [
        (p.path if p.record.get("file_name") else f"page {p.pid} (no file_name)", p.error) for p in pages if p.error
    ]
    write_json(out / "summary.json", summary)
    write_failed(out / "failed_pages.csv", failed)
    write_json(out / "run.json", run_record(args, rt, None, {"summary": summary}))

    print()
    print_table(
        [
            [
                len(pages),
                len(described),
                len(failed),
                n_units,
                summary["units_grouped"],
                summary["units_ungrouped"],
                summary["units_too_little_ink"],
            ]
        ],
        ["pages", "described", "failed", "units", "grouped", "ungrouped", "too little ink"],
    )
    if measures and measures["auc"]["style_length_adjusted"].get("colophons"):
        a = measures["auc"]

        def show(d):
            return f"{d['mean']:.3f}" + (f" [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]" if "ci95" in d else "")

        print(
            f"\n[measures] {measures['colophons_scored']} of {measures['colophons']} "
            "colophons: AUC (0.5 = no separation; 95% manuscript bootstrap)"
        )
        print_table(
            [
                ["style (sim_page)", show(a["style"])],
                ["style, length-adjusted", show(a["style_length_adjusted"])],
                ["control: shorter line", show(a["control_short"])],
                ["control: taller line", show(a["control_height"])],
            ],
            ["score", "AUC"],
        )
    print(f"[done] results in {out}" + ("" if args.no_overlays else f"; open {out / 'index.html'}"))
    return 0
