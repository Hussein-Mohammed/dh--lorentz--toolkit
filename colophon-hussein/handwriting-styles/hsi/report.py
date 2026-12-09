"""Output helpers: CSV/JSON writing, run records, copying pages."""

from __future__ import annotations

import csv
import json
import re
import shutil
import sys
import time
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np


def out_dir(path, outputs: Sequence[str] = ()) -> Path:
    """Create the output folder and remove the files a previous run of the
    same task left there (only the names in ``outputs``), so a folder never
    mixes two runs. Fails early when one of them is open in another program."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    for name in tuple(outputs) + ("run.json", "failed_pages.csv"):
        f = p / name
        try:
            f.unlink()
        except FileNotFoundError:
            pass
        except PermissionError:
            raise SystemExit(f"[ERROR] {f} is open in another program (e.g. Excel); close it and run again") from None
    return p


def check_copy_dest(dest) -> None:
    """--copy-to must be a new or empty folder (copies of two runs would mix)."""
    if dest and Path(dest).is_dir() and any(Path(dest).iterdir()):
        raise SystemExit(f"[ERROR] --copy-to folder {dest} is not empty; choose a new or empty folder")


def write_csv(path, header: Sequence[str], rows: Iterable[Sequence], *, encoding: str = "utf-8-sig") -> Path:
    """CSV in UTF-8 with a byte-order mark by default, so Excel shows
    non-ASCII names correctly."""
    path = Path(path)
    with open(path, "w", newline="", encoding=encoding) as f:
        w = csv.writer(f)
        w.writerow(list(header))
        for r in rows:
            w.writerow([_fmt(v) for v in r])
    return path


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return ""
        return f"{float(v):.6f}"
    if v is None:
        return ""
    return v


def write_matrix_csv(path, row_names: Sequence[str], col_names: Sequence[str], M: np.ndarray) -> Path:
    return write_csv(path, [""] + list(col_names), ([r] + [float(x) for x in M[i]] for i, r in enumerate(row_names)))


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, Path):
        return str(o)
    return o


def write_json(path, obj: dict) -> Path:
    path = Path(path)
    path.write_text(json.dumps(_jsonable(obj), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def run_record(args, rt=None, pipeline=None, extra: dict = None) -> dict:
    """What produced an output folder (written as run.json)."""
    rec = {
        "command": " ".join(sys.argv),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "arguments": {k: v for k, v in sorted(vars(args).items()) if k != "func"},
    }
    if rt is not None:
        rec["model"] = rt.model.checkpoint
        rec["model_sha256"] = rt.model.file_sha256
        rec["model_weights"] = rt.model.fingerprint
        rec["state"] = rt.state.path
        rec["fit_dir"] = rt.state.fit_dir
        rec["fit_pages"] = int(rt.state.fit_descriptors.shape[0])
        rec["encoder_settings"] = rt.state.settings.to_dict()
    if pipeline is not None:
        rec["pipeline"] = {
            "name": pipeline.name,
            "pca_dim": pipeline.pca_dim,
            "esvm": pipeline.esvm,
            "esvm_C": pipeline.esvm_C,
            "qe_k": pipeline.qe_k,
            "qe_alpha": pipeline.qe_alpha,
            "description": pipeline.description,
        }
    if extra:
        rec.update(extra)
    return rec


def write_failed(path, failed) -> None:
    """List of unreadable pages; an old list is removed when there is none."""
    if failed:
        write_csv(path, ["page", "error"], ((str(p), e) for p, e in failed))
        return
    try:
        Path(path).unlink()
    except FileNotFoundError:
        pass
    except PermissionError:
        raise SystemExit(f"[ERROR] {path} is open in another program; close it") from None


_BAD = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def safe_folder_name(name: str) -> str:
    s = _BAD.sub("_", str(name)).strip().rstrip(".")
    return s if s and s not in (".", "..") else "_"


def copy_into_groups(dest, paths: Sequence[Path], groups: Sequence[str], root=None) -> None:
    """Copy each page into ``dest/<group>/`` (group names made safe for
    Windows); clashing file names are prefixed with the page's parent folder."""
    dest = Path(dest)
    used: dict[Path, int] = {}
    folder: dict[str, str] = {}
    taken = set()
    for g in dict.fromkeys(str(g) for g in groups):
        base = safe_folder_name(g)
        name, n = base, 2
        while name.casefold() in taken:
            name, n = f"{base}_{n}", n + 1
        taken.add(name.casefold())
        folder[g] = name
    for p, g in zip(paths, groups, strict=False):
        d = dest / folder[str(g)]
        d.mkdir(parents=True, exist_ok=True)
        target = d / p.name
        if target in used or target.exists():
            target = d / f"{p.parent.name}__{p.name}"
            n = 1
            while target in used or target.exists():
                target = d / f"{p.parent.name}__{n}__{p.name}"
                n += 1
        used[target] = 1
        shutil.copy2(p, target)


def print_table(rows: list[Sequence], header: Sequence[str]) -> None:
    cols = [list(map(str, c)) for c in zip(*([header] + [list(r) for r in rows]), strict=False)]
    widths = [max(len(x) for x in c) for c in cols]
    for i, r in enumerate([header] + [list(r) for r in rows]):
        print("  ".join(str(v).ljust(w) for v, w in zip(r, widths, strict=False)))
        if i == 0:
            print("  ".join("-" * w for w in widths))
