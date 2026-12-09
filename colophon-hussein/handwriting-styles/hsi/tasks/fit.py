"""``fit``: codebook + fit-set descriptors + PCA -> fit state.

As in the evaluation code, the codebook is fitted on at most
``--codebook-pages`` (2,000) fit pages (a seed-42 random subset when there
are more), while the PCA-whitening and the exemplar-SVM negatives use every
fit page. ``--max-fit-pages`` can cap the latter for very large fit sets
(a deviation from the evaluation code, recorded in the state's _fit.json).
"""

from __future__ import annotations

import random
from pathlib import Path

import torch

from ..encoder import fit_codebook
from ..model import StudentModel, resolve_device
from ..pages import display_names, find_images, page_digest
from ..postprocess import pca_fit
from ..report import write_failed, write_json
from ..runtime import Runtime
from ..settings import CodebookSettings, EncoderSettings
from ..state import FitState

PCA_DIM = 384


def run(args) -> int:
    settings = EncoderSettings(ink_threshold=float(args.ink_threshold), overlap=float(args.overlap))
    cb = CodebookSettings(sample_images=int(args.codebook_pages))
    pages = find_images(args.fit_dir)
    if not pages:
        raise SystemExit(f"[ERROR] no images under {args.fit_dir}")
    print(f"[fit] {len(pages)} pages under {args.fit_dir}", flush=True)
    selected = list(pages)
    if args.max_fit_pages and len(selected) > int(args.max_fit_pages):
        random.Random(cb.seed).shuffle(selected)
        selected = sorted(selected[: int(args.max_fit_pages)])
        print(
            f"[fit] PCA / exemplar-SVM negatives from a random subset of "
            f"{len(selected)} pages (seed {cb.seed}; --max-fit-pages)",
            flush=True,
        )
    state_path = Path(args.state)
    state_path.parent.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    model = StudentModel.load(args.model, device, dinov3_repo=args.dinov3_repo)

    print(
        "[fit] 1/3 codebook (k-means on foreground patch tokens of "
        f"{min(len(pages), cb.sample_images or len(pages))} pages)",
        flush=True,
    )
    codebook, cb_info = fit_codebook(
        model, pages, settings, cb, batch_size=args.batch_size, threads=args.threads, progress=not args.quiet
    )
    print(f"[fit] codebook from {cb_info['tokens']} tokens of {cb_info['pages']} pages", flush=True)

    state = FitState(
        settings=settings,
        codebook=codebook,
        fit_descriptors=torch.zeros(0, codebook.numel()),
        fit_names=[],
        fit_keys=[],
        model_fingerprint=model.fingerprint,
        fit_dir=str(Path(args.fit_dir).resolve()),
        codebook_settings=cb.__dict__.copy(),
    )
    cache_dir = None if args.no_cache else (args.cache_dir or str(state_path.resolve().parent / "cache"))
    rt = Runtime(
        model, state, cache_dir=cache_dir, batch_size=args.batch_size, threads=args.threads, progress=not args.quiet
    )

    print(f"[fit] 2/3 page descriptors of {len(selected)} fit pages", flush=True)
    d = rt.describe(selected, desc="fit pages")
    state.fit_descriptors = d.E
    state.fit_names = display_names(d.paths, args.fit_dir)
    state.fit_keys = [page_digest(p) for p in d.paths]

    n = int(d.E.shape[0])
    if n >= 2:
        print(f"[fit] 3/3 PCA-whitening ({min(PCA_DIM, n - 1)} dimensions from {n} pages)", flush=True)
        state.pca = pca_fit(d.E, PCA_DIM, device=device)
    if n <= 2 * PCA_DIM:
        print(
            f"[WARN] {n} fit pages: the PCA-whitening (used only by lines --pca "
            f"state) is degenerate below {2 * PCA_DIM} pages and is clamped there.",
            flush=True,
        )
    state.save(state_path)
    write_json(
        state_path.with_name(state_path.stem + "_fit.json"),
        {
            "state": str(state_path.resolve()),
            "fit_dir": state.fit_dir,
            "pages_found": len(pages),
            "pages_used": n,
            "max_fit_pages": int(args.max_fit_pages or 0),
            "codebook": cb_info,
            "settings": settings.to_dict(),
            "model": model.checkpoint,
            "model_sha256": model.file_sha256,
            "model_weights": model.fingerprint,
            "descriptor_space": state.fingerprint,
        },
    )
    write_failed(state_path.with_name(state_path.stem + "_fit_failed.csv"), d.failed)
    print(f"[fit] saved {state_path} ({n} fit pages)", flush=True)
    return 0
