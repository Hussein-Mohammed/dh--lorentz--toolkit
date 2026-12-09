"""Shared runtime of all tasks: model + fit state + descriptor cache +
post-processing.

Embedding is the expensive step (a full-resolution page has thousands of
windows), so every page descriptor is cached on disk, keyed by the
descriptor space (model, settings, codebook) and the page file (path, size,
modification time). Re-running any task, or another task on the same pages,
then skips the embedding.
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

from .encoder import PageEncoder, _progress
from .model import StudentModel, resolve_device
from .pages import PagePrefetcher
from .postprocess import esvm, pca_apply, pca_fit, query_expansion
from .settings import MIN_FIT_PAGES_FOR_PCA, PIPELINES, Pipeline
from .state import FitState, fit_page_mask


class DescriptorCache:
    """One ``.npz`` per page under ``<root>/<descriptor fingerprint>/``."""

    def __init__(self, root: str | None, fingerprint: str):
        self.dir = Path(root) / fingerprint[:16] if root else None
        self.write_ok = True
        if self.dir is not None:
            self.dir.mkdir(parents=True, exist_ok=True)
            meta = self.dir / "descriptor_space.txt"
            if not meta.exists():
                meta.write_text(fingerprint + "\n", encoding="utf-8")

    def _file(self, path: Path) -> Path | None:
        if self.dir is None:
            return None
        st = os.stat(path)
        key = f"{Path(path).resolve()}|{st.st_size}|{st.st_mtime_ns}"
        return self.dir / (hashlib.sha1(key.encode("utf-8")).hexdigest()[:24] + ".npz")

    def get(self, path: Path) -> tuple[np.ndarray, dict] | None:
        f = self._file(path)
        if f is None or not f.exists():
            return None
        try:
            with np.load(f, allow_pickle=False) as z:
                return z["vec"].astype(np.float32), json.loads(str(z["info"]))
        except Exception:
            return None

    def put(self, path: Path, vec: np.ndarray, info: dict) -> None:
        """Best effort: after a failed write, no more writes in this run (reads
        continue)."""
        if self.dir is None or not self.write_ok:
            return
        tmp = None
        try:
            f = self._file(path)
            tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npz")
            np.savez(tmp, vec=vec.astype(np.float32), info=np.array(json.dumps(info)))
            os.replace(tmp, f)
        except OSError as exc:
            print(
                f"[WARN] descriptor cache write failed ({exc}); continuing without "
                "the cache (free disk space or use --no-cache)",
                flush=True,
            )
            if tmp is not None:
                with contextlib.suppress(OSError):
                    tmp.unlink()
            self.write_ok = False


@dataclass
class Described:
    """Descriptors of a page list; pages that could not be read are dropped."""

    paths: list[Path]  # pages with a descriptor, in input order
    E: torch.Tensor  # [N, K * D] raw VLAD descriptors
    infos: list[dict]
    failed: list[tuple[Path, str]]
    kept_index: list[int]  # position of each kept page in the input list


class Runtime:
    def __init__(
        self,
        model: StudentModel,
        state: FitState,
        *,
        cache_dir: str | None,
        batch_size: int = 256,
        threads: int = 2,
        progress: bool = True,
        esvm_jobs: int = 0,
    ):
        state.check_model(model.fingerprint, model.file_sha256)
        self.model = model
        self.state = state
        self.device = model.device
        self.batch_size = int(batch_size)
        self.threads = int(threads)
        self.progress = progress
        self.esvm_jobs = int(esvm_jobs)
        self.encoder = PageEncoder(model, state.codebook, state.settings, batch_size=self.batch_size)
        self.cache = DescriptorCache(cache_dir, state.fingerprint)
        self._pca_cache = {}
        self.fit_overlap = 0  # analysed pages that are fit-set pages
        self.effective_pca_dim = None

    # ---------------- construction ----------------

    @classmethod
    def from_args(cls, args, *, need_state: bool = True) -> Runtime:
        device = resolve_device(args.device)
        if device.type == "cuda":
            torch.backends.cudnn.benchmark = True
        model = StudentModel.load(args.model, device, dinov3_repo=args.dinov3_repo)
        state = FitState.load(args.state)
        print("[state] " + state.summary(), flush=True)
        cache_dir = None if args.no_cache else (args.cache_dir or str(Path(args.state).resolve().parent / "cache"))
        return cls(
            model,
            state,
            cache_dir=cache_dir,
            batch_size=args.batch_size,
            threads=args.threads,
            progress=not args.quiet,
            esvm_jobs=getattr(args, "esvm_jobs", 0),
        )

    # ---------------- descriptors ----------------

    def describe(self, paths: Sequence[Path], desc: str = "embedding") -> Described:
        paths = [Path(p) for p in paths]
        vecs: list[np.ndarray | None] = [None] * len(paths)
        infos: list[dict | None] = [None] * len(paths)
        todo = []
        for i, p in enumerate(paths):
            hit = self.cache.get(p)
            if hit is not None:
                vecs[i], infos[i] = hit
            else:
                todo.append(i)
        failed: list[tuple[Path, str]] = []
        if todo:
            if len(todo) < len(paths):
                print(f"[cache] {len(paths) - len(todo)} of {len(paths)} pages cached; embedding the rest", flush=True)
            pf = PagePrefetcher([paths[i] for i in todo], self.state.settings.tile_size, threads=self.threads)
            for j, p, img, err in _progress(pf, len(todo), desc, self.progress):
                i = todo[j]
                if err is not None:
                    failed.append((p, str(err)))
                    print(f"[skip] {p}: {err}", flush=True)
                    continue
                vec, info = self.encoder.encode_image(img)
                if info.get("fallback"):
                    print(
                        f"[WARN] {p.name}: no patch passed the foreground gate "
                        "(blank page?); descriptor from the window CLS vectors",
                        flush=True,
                    )
                vecs[i], infos[i] = vec, info
                self.cache.put(p, vec, info)
        keep = [i for i, v in enumerate(vecs) if v is not None]
        if not keep:
            raise SystemExit(f"[ERROR] none of the {len(paths)} pages could be read (see the [skip] lines)")
        E = torch.from_numpy(np.stack([vecs[i] for i in keep], 0))
        return Described([paths[i] for i in keep], E, [infos[i] for i in keep], failed, keep)

    # ---------------- post-processing ----------------

    def check_fit_overlap(self, pipeline: Pipeline, paths: Sequence[Path], allow: bool = False) -> int:
        """Count the analysed pages that are fit-set pages (same content).

        Exemplar-SVM negatives must not include the analysed writers, so the
        full configuration stops on any overlap; for the base configuration
        the count decides whether the PCA is in-sample (see transform).
        """
        n = sum(fit_page_mask(self.state, paths))
        self.fit_overlap = max(self.fit_overlap, n)
        if n:
            print(f"[data] {n} of the {len(paths)} pages are fit-set pages", flush=True)
        if n and pipeline.esvm:
            msg = (
                f"{n} of the {len(paths)} analysed pages are fit-set pages. The "
                "full configuration uses the fit-set pages as exemplar-SVM "
                "negatives, so these pages (and their writers) would be "
                "trained against themselves. Use a writer-disjoint fit state, "
                "or --pipeline base/plain"
            )
            if not allow:
                raise SystemExit("[ERROR] " + msg + " (or --allow-fit-overlap).")
            print("[WARN] " + msg, flush=True)
        return n

    def pca_stats(self, dim: int) -> dict:
        if self.state.slim:
            raise SystemExit(
                f"[ERROR] {self.state.path} holds the codebook only (no PCA "
                "data); use --pca none, or a state built by 'fit'"
            )
        st = self.state
        if st.pca is not None and int(st.pca["components"].shape[1]) == min(
            int(dim), int(st.fit_descriptors.shape[0]) - 1, int(st.fit_descriptors.shape[1])
        ):
            return st.pca
        if dim not in self._pca_cache:
            self._pca_cache[dim] = pca_fit(st.fit_descriptors, dim, device=self.device)
        return self._pca_cache[dim]

    def transform(self, E: torch.Tensor, pipeline: Pipeline) -> torch.Tensor:
        """Per-page part of the pipeline (PCA-whitening or exemplar-SVM)."""
        n_fit = int(self.state.fit_descriptors.shape[0])
        if pipeline.pca_dim > 0:
            dim = int(pipeline.pca_dim)
            if self.fit_overlap and n_fit < 2 * dim:
                # In-sample whitening of N pages to ~N dimensions maps them onto a
                # regular simplex (all cosines -1/(N-1)): rankings become ties.
                dim = max(1, n_fit // 2)
                print(
                    f"[WARN] the PCA is fitted on {n_fit} pages that are also analysed; "
                    f"whitening them to {pipeline.pca_dim} dimensions is degenerate "
                    f"below {2 * pipeline.pca_dim} pages, so it is clamped to {dim}. "
                    "This deviates from the base configuration; --pipeline plain "
                    "avoids the PCA.",
                    flush=True,
                )
            elif n_fit < MIN_FIT_PAGES_FOR_PCA:
                print(
                    f"[WARN] the fit state has {n_fit} pages; a {dim}-dimensional PCA "
                    f"needs more than {dim} (it is clamped to {n_fit - 1}). Consider "
                    "--pipeline plain.",
                    flush=True,
                )
            stats = self.pca_stats(dim)
            self.effective_pca_dim = int(stats["components"].shape[1])
            E = pca_apply(E, stats, device=self.device)
        if pipeline.esvm:
            neg = self.state.fit_descriptors
            if pipeline.pca_dim > 0:
                neg = pca_apply(neg, self.pca_stats(self.effective_pca_dim), device=self.device)
            E = esvm(E, neg, C=pipeline.esvm_C, n_jobs=self.esvm_jobs, progress=self.progress)
        return E

    def expand(self, E: torch.Tensor, pipeline: Pipeline, qe_k: int | None = None) -> torch.Tensor:
        """Collection part of the pipeline (query expansion), L2-normalised."""
        k = pipeline.qe_k if qe_k is None else int(qe_k)
        return query_expansion(E, k, pipeline.qe_alpha, device=self.device)


def get_pipeline(name: str, qe_k: int | None = None, esvm_C: float | None = None) -> Pipeline:
    if name not in PIPELINES:
        raise SystemExit(f"[ERROR] unknown pipeline {name!r}; choose from {', '.join(PIPELINES)}")
    p = PIPELINES[name]
    if qe_k is not None or esvm_C is not None:
        from dataclasses import replace

        p = replace(p, qe_k=p.qe_k if qe_k is None else int(qe_k), esvm_C=p.esvm_C if esvm_C is None else float(esvm_C))
    return p
