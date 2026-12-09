"""Descriptor post-processing: PCA-whitening, exemplar-SVM re-encoding,
k-reciprocal nearest-neighbour query expansion, cosine similarity.

PCA-whitening and exemplar-SVM act on each page independently (their
statistics come from the fit set only); query expansion acts on a whole
collection at once, so a page's expanded descriptor depends on the other
pages it is processed with.
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F


def _on_device(fn, device: torch.device, what: str):
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            return fn(device)
        except Exception as exc:  # e.g. out of memory: retry on the CPU
            print(f"[WARN] {what} on {device} failed ({exc!r}); retrying on the CPU.", flush=True)
            torch.cuda.empty_cache()
    return fn(torch.device("cpu"))


def pca_fit(E_fit: torch.Tensor, n_components: int, *, device: torch.device, niter: int = 6, eps: float = 1e-8) -> dict:
    """PCA-whitening statistics of ``E_fit`` (randomised SVD, fixed seed).

    ``n_components`` is clamped to ``min(n_components, N_fit - 1, D)``.
    """
    N, D = int(E_fit.shape[0]), int(E_fit.shape[1])
    k = max(1, min(int(n_components), max(N - 1, 1), D))

    def run(dev):
        torch.manual_seed(0)
        Eg = E_fit.to(device=dev, dtype=torch.float32)
        mean = Eg.mean(dim=0, keepdim=True)
        Eg = Eg - mean
        q = min(k + 16, N, D)
        _, S, V = torch.pca_lowrank(Eg, q=q, center=False, niter=niter)
        V, S = V[:, :k], S[:k]
        std = (S / (float(max(N - 1, 1)) ** 0.5)).clamp_min(eps)
        return {"mean": mean.cpu(), "components": V.cpu().contiguous(), "std": std.cpu(), "n_fit": N}

    return _on_device(run, device, "PCA fit")


def pca_apply(E: torch.Tensor, stats: dict, *, device: torch.device) -> torch.Tensor:
    def run(dev):
        Eg = E.to(device=dev, dtype=torch.float32)
        out = (Eg - stats["mean"].to(dev)) @ stats["components"].to(dev)
        out = out / stats["std"].to(dev).unsqueeze(0)
        return out.cpu().contiguous()

    return _on_device(run, device, "PCA apply")


def available_ram() -> int | None:
    """Available physical memory in bytes, or None when unknown."""
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    try:
        if os.name == "nt":
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = _MS()
            ms.dwLength = ctypes.sizeof(_MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            return int(ms.ullAvailPhys)
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except Exception:
        return None


def esvm_jobs(n_jobs: int, n_rows: int, dim: int) -> int:
    """Parallel exemplar-SVM fits: ``n_jobs`` > 0 as given; otherwise as many
    as half the available memory allows (one fit holds about 28 bytes per
    training-matrix element: the stacked copy, scikit-learn's float64 copy
    and liblinear's sparse copy), at most one per core."""
    if n_jobs and n_jobs > 0:
        return int(n_jobs)
    per_fit = max(1, n_rows * dim * 28)
    cores = os.cpu_count() or 1
    ram = available_ram()
    if ram is None:
        return max(1, min(cores, 4))
    return max(1, min(cores, int(0.5 * ram // per_fit)))


def esvm(
    E: torch.Tensor,
    negatives: torch.Tensor,
    *,
    C: float = 1.0,
    max_iter: int = 2000,
    n_jobs: int = 0,
    progress: bool = True,
) -> torch.Tensor:
    """Exemplar-SVM re-encoding: per page, a linear SVM with the page as the
    only positive against all ``negatives`` (class-balanced); the page is
    replaced by the L2-normalised weight vector. ``n_jobs`` <= 0 chooses the
    number of parallel fits from the available memory."""
    from sklearn.svm import LinearSVC

    X = E.detach().cpu().float().numpy()
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    X_neg = negatives.detach().cpu().float().numpy()
    X_neg = X_neg / (np.linalg.norm(X_neg, axis=1, keepdims=True) + 1e-12)
    if X_neg.shape[1] != X.shape[1]:
        raise ValueError(f"exemplar-SVM: negatives have {X_neg.shape[1]} dimensions, descriptors {X.shape[1]}")
    N = X.shape[0]
    if N == 0:
        return torch.from_numpy(X)
    y = np.zeros(X_neg.shape[0] + 1, dtype=np.int8)
    y[0] = 1

    def fit(i: int) -> np.ndarray:
        clf = LinearSVC(C=C, class_weight="balanced", max_iter=max_iter, random_state=0)
        clf.fit(np.vstack([X[i][None, :], X_neg]), y)
        w = clf.coef_.ravel().astype(np.float32)
        nrm = float(np.linalg.norm(w))
        return (w / nrm) if nrm > 0 else X[i]

    jobs = esvm_jobs(n_jobs, X_neg.shape[0] + 1, X.shape[1])
    if progress:
        print(
            f"[exemplar-SVM] {N} pages against {X_neg.shape[0]} negatives, {jobs} parallel fit(s) (--esvm-jobs)",
            flush=True,
        )
    rows = None
    if jobs > 1 and N > 1:
        try:
            from joblib import Parallel, delayed
        except ImportError:
            Parallel = None
        if Parallel is not None:
            try:
                rows = Parallel(n_jobs=jobs, prefer="threads", verbose=5 if progress else 0)(
                    delayed(fit)(i) for i in range(N)
                )
            except MemoryError:
                raise SystemExit(
                    f"[ERROR] exemplar-SVM ran out of memory with {jobs} "
                    "parallel fits; lower --esvm-jobs (each fit needs about "
                    f"{(X_neg.shape[0] + 1) * X.shape[1] * 28 / 2**30:.1f} GB)"
                ) from None
    if rows is None:
        it = range(N)
        if progress:
            try:
                from tqdm import tqdm

                it = tqdm(it, total=N, desc="exemplar-SVM", dynamic_ncols=True)
            except Exception:
                pass
        rows = [fit(i) for i in it]
    return torch.from_numpy(np.stack(rows, 0).astype(np.float32))


def query_expansion(
    E: torch.Tensor, k: int, alpha: float = 1.0, *, device: torch.device, iters: int = 1, reciprocal: bool = True
) -> torch.Tensor:
    """k-reciprocal nearest-neighbour query expansion.

    Each descriptor is replaced by the L2-normalised sum of itself and
    ``alpha`` times its mutual k nearest neighbours (j counts for i only if
    i is also among the k nearest neighbours of j).
    """
    if k <= 0 or E.shape[0] < 2:
        return F.normalize(E.float(), dim=1)

    def run(dev):
        X = F.normalize(E.to(device=dev, dtype=torch.float32), dim=1)
        N = X.shape[0]
        kk = max(1, min(int(k), N - 1))
        rows = torch.arange(N, device=dev).unsqueeze(1)
        for _ in range(max(1, int(iters))):
            sim = X @ X.t()
            sim.fill_diagonal_(-1e9)
            knn = sim.topk(kk, dim=1).indices
            member = torch.zeros(N, N, dtype=torch.bool, device=dev)
            member[rows.expand_as(knn), knn] = True
            adj = (member & member.t()) if reciprocal else member
            X = F.normalize(X + float(alpha) * (adj.float() @ X), dim=1)
        return X.cpu().contiguous()

    return _on_device(run, device, "query expansion")


def cosine_matrix(A: torch.Tensor, B: torch.Tensor | None = None, *, device: torch.device) -> torch.Tensor:
    """Cosine similarities ``[len(A), len(B)]`` (``B = A`` when omitted)."""

    def run(dev):
        a = F.normalize(A.to(device=dev, dtype=torch.float32), dim=1)
        b = a if B is None else F.normalize(B.to(device=dev, dtype=torch.float32), dim=1)
        return (a @ b.t()).cpu()

    return _on_device(run, device, "cosine similarity")
