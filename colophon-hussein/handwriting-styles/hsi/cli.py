"""``python -m hsi <command>``: lines, fit, slim-state, info.

Defaults: models/student.pth and states/colophons_train.pt of this folder
(HSI_MODEL, HSI_STATE, DINOV3_REPO_DIR, HSI_DEVICE override them).
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys


def _fraction(lo: float, hi: float, example: str):
    def check(v: str) -> float:
        try:
            x = float(v)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected a number, got {v!r}") from None
        if not lo <= x <= hi:
            raise argparse.ArgumentTypeError(f"{x:g} is outside [{lo:g}, {hi:g}]; give a fraction, e.g. {example}")
        return x

    return check


FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _default(*parts):
    p = os.path.join(FOLDER, *parts)
    return p if os.path.isfile(p) else None


def _common(p: argparse.ArgumentParser, *, state: bool = True) -> None:
    g = p.add_argument_group("model and runtime")
    g.add_argument(
        "--model",
        default=os.environ.get("HSI_MODEL") or _default("models", "student.pth"),
        help="student checkpoint (student.pth); default: $HSI_MODEL, else models/student.pth of this folder",
    )
    if state:
        g.add_argument(
            "--state",
            default=os.environ.get("HSI_STATE") or _default("states", "colophons_train.pt"),
            help="fit state; default: $HSI_STATE, else states/colophons_train.pt of this folder",
        )
    g.add_argument(
        "--dinov3-repo",
        default=os.environ.get("DINOV3_REPO_DIR"),
        help="local clone of the DINOv3 code; default: found automatically "
        "($DINOV3_REPO_DIR, third_party/dinov3, the torch hub cache)",
    )
    g.add_argument("--device", default=os.environ.get("HSI_DEVICE", "auto"), help="auto (default), cuda, cuda:N or cpu")
    g.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="windows per forward pass (default 256; lower it if the GPU runs out of memory)",
    )
    g.add_argument("--threads", type=int, default=2, help="page-reading threads (default 2)")
    g.add_argument("--cache-dir", default=None, help="descriptor cache (default: <state folder>/cache)")
    g.add_argument("--no-cache", action="store_true", help="do not cache descriptors")
    g.add_argument("--quiet", action="store_true", help="no progress bars")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m hsi",
        description="Group the text lines of manuscript pages by handwriting style "
        "with the distilled raw-input writer-retrieval model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = ap.add_subparsers(dest="command", metavar="command")
    sub.required = True

    # ---------------- fit ----------------
    p = sub.add_parser(
        "fit",
        help="build a fit state from a folder of pages (no labels)",
        description="Fit the VLAD codebook, embed the fit pages and fit "
        "the PCA-whitening; save everything as a fit state.",
    )
    p.add_argument("--fit-dir", required=True, help="folder of fit pages (searched recursively; labels unused)")
    p.add_argument("--state", required=True, help="output file, e.g. states/colophons_train.pt")
    p.add_argument(
        "--codebook-pages",
        type=int,
        default=2000,
        help="codebook from at most this many fit pages (random subset, "
        "seed 42; default 2000, as in the evaluation code)",
    )
    p.add_argument(
        "--max-fit-pages",
        type=int,
        default=0,
        help="PCA and exemplar-SVM negatives from at most this many fit "
        "pages (default 0 = all, as in the evaluation code)",
    )
    p.add_argument(
        "--ink-threshold",
        type=_fraction(0.0, 1.0, "0.04"),
        default=0.04,
        help="foreground gate: minimum ink fraction of a kept patch "
        "(default 0.04; 0 keeps every patch, e.g. for cropped "
        "handwriting fields with faint ink)",
    )
    p.add_argument(
        "--overlap",
        type=_fraction(0.0, 0.95, "0.75"),
        default=0.75,
        help="window overlap of the descriptors (default 0.75, stride 56)",
    )
    _common(p, state=False)

    # ---------------- lines ----------------
    p = sub.add_parser(
        "lines",
        help="group the text lines of each page by handwriting style",
        description="Text lines from a JSON-lines file (the workshop's "
        "metadata.jsonl: file_name + Kraken line polygons); "
        "per page, the lines are grouped by handwriting style "
        "and drawn in colour (A green = the group with the "
        "most ink; darker = less like the page).",
    )
    p.add_argument("--metadata", required=True, help="JSON-lines file, one page per line (file_name, lines[].polygon)")
    p.add_argument("--images", help="folder the file names are relative to (default: the metadata file's folder)")
    p.add_argument("--ids", nargs="*", help="only these page ids (space or comma separated)")
    p.add_argument("--manuscripts", nargs="*", help="only pages of these manuscripts")
    p.add_argument("--limit", type=int, default=0, help="at most this many pages (0 = all)")
    p.add_argument("--out", required=True, help="output folder")
    g = p.add_argument_group("units and descriptors")
    g.add_argument(
        "--segment-width",
        type=float,
        default=0.0,
        help="cut each line into pieces of about this many pixels along x "
        "(0 = whole lines, default); for changes of hand within a line",
    )
    g.add_argument(
        "--min-positions",
        type=int,
        default=50,
        help="units with fewer inked patch positions (one per 8 x 8 page "
        "pixels of inked patches) are not grouped (hatched); default 50, "
        "about 7 characters",
    )
    g.add_argument(
        "--aggregate",
        default="vlad",
        choices=["vlad", "vlad-global", "mean"],
        help="per-unit descriptor: VLAD as for pages (default), VLAD without "
        "the per-centre normalisation, or the mean token",
    )
    g.add_argument(
        "--pca",
        default="none",
        choices=["none", "state"],
        help="PCA-whitening before grouping: none (default) or the fit state's (fitted on whole pages)",
    )
    g.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="resize the pages by this factor before embedding (default 1; time grows with its square)",
    )
    g.add_argument("--gray", action="store_true", help="embed grey pages (channel mean), so ink colour does not count")
    g.add_argument(
        "--context",
        default="page",
        choices=["page", "isolated"],
        help="page: tokens see the neighbouring lines in their window "
        "(default); isolated: each unit is embedded alone, the rest of "
        "the page set to its background colour (one pass per unit, slow)",
    )
    g.add_argument(
        "--overlap",
        default="nearest",
        choices=["nearest", "exclude"],
        help="pixels in two line polygons go to the line with the nearer baseline (default) or to neither",
    )
    g = p.add_argument_group("grouping (per page; one of)")
    g.add_argument(
        "--split-z",
        type=float,
        default=None,
        help="split a cluster when its two halves lie this many robust "
        "standard deviations above the line distances inside them "
        "(default 3; summary.json suggests a value from the run)",
    )
    g.add_argument(
        "--distance-threshold", type=float, default=None, help="cut at this cosine distance (1 - similarity)"
    )
    g.add_argument(
        "--n-clusters",
        type=int,
        default=None,
        help="cut every page into this many clusters (at most --max-groups of them become groups)",
    )
    g.add_argument(
        "--max-groups",
        type=int,
        default=3,
        help="at most this many groups per page (default 3: green, pink, "
        "blue, whose tabs stay apart for colour-blind readers; at most 6)",
    )
    g = p.add_argument_group("overlays")
    g.add_argument("--no-overlays", action="store_true", help="write the tables only")
    g.add_argument(
        "--mark",
        type=int,
        default=3,
        help="badge the page's N lines least like the rest of it with their rank (default 3; 0 = none)",
    )
    g.add_argument(
        "--max-side", type=int, default=0, help="shrink overlays to at most this many pixels (0 = page size)"
    )
    g.add_argument("--quality", type=int, default=90, help="JPEG quality (default 90)")
    g.add_argument("--no-numbers", action="store_true", help="no line numbers (group letters stay)")
    g.add_argument(
        "--no-reference", action="store_true", help="do not draw the reference boxes (colophons) of train/dev pages"
    )
    _common(p)

    # ---------------- slim-state ----------------
    p = sub.add_parser(
        "slim-state",
        help="copy a fit state with only what 'lines' needs",
        description="Write a copy of a fit state with the codebook, the encoder settings and the model "
        "fingerprint only (no fit-page descriptors, no PCA): well under 1 MB, enough for 'lines' with --pca "
        "none (the default). The model checkpoint is read to check that the state belongs to it.",
    )
    p.add_argument("--state", required=True, help="the fit state to copy (built by 'fit')")
    p.add_argument("--out", required=True, help="output file, e.g. states/colophons_train.pt")
    _common(p, state=False)

    # ---------------- info ----------------
    p = sub.add_parser("info", help="show model, fit state and DINOv3 code")
    _common(p)
    return ap


def _console():
    """Never fail on printing a non-ASCII path to a redirected Windows console."""
    for s in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            s.reconfigure(errors="backslashreplace")


def main(argv=None) -> int:
    _console()
    args = build_parser().parse_args(argv)
    if getattr(args, "model", None) is None and args.command != "info":
        print("[ERROR] no model: pass --model <student.pth> or set HSI_MODEL", file=sys.stderr)
        return 2
    if args.command == "lines" and not getattr(args, "state", None):
        print(
            "[ERROR] no fit state: pass --state <file> or set HSI_STATE (see README.md: states/colophons_train.pt)",
            file=sys.stderr,
        )
        return 2
    for opt in ("fit_dir", "model", "state", "metadata", "images"):
        if args.command == "info":  # info reports every component itself
            break
        v = getattr(args, opt, None)
        if v and not (opt == "state" and args.command == "fit") and not os.path.exists(v):
            print(f"[ERROR] --{opt.replace('_', '-')}: no such file or folder: {v}", file=sys.stderr)
            return 2
    from importlib import import_module

    mod = import_module(f".tasks.{args.command.replace('-', '_')}", __package__)
    try:
        return int(mod.run(args) or 0)
    except KeyboardInterrupt:
        print("\n[stopped] interrupted; the descriptors computed so far are cached", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
