"""Fit state: codebook, fit-page descriptors, PCA, settings and model fingerprint."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .settings import EncoderSettings

STATE_FORMAT = 3


@dataclass
class FitState:
    settings: EncoderSettings
    codebook: torch.Tensor  # [K, D]
    fit_descriptors: torch.Tensor  # [N_fit, K * D]
    fit_names: list[str]  # relative paths of the fit pages
    fit_keys: list[str]  # content key (pages.page_digest) per fit page
    model_fingerprint: str
    pca: dict | None = None  # mean, components, std, n_fit
    fit_dir: str = ""
    codebook_settings: dict = field(default_factory=dict)
    path: str = ""

    @staticmethod
    def descriptor_fingerprint(settings: EncoderSettings, codebook: torch.Tensor, model_fingerprint: str) -> str:
        """Identifies the descriptor space (model + settings + codebook)."""
        h = hashlib.sha256()
        h.update(model_fingerprint.encode())
        h.update(json.dumps(settings.to_dict(), sort_keys=True).encode())
        h.update(codebook.detach().cpu().contiguous().to(torch.float32).numpy().tobytes())
        return h.hexdigest()

    @property
    def fingerprint(self) -> str:
        return self.descriptor_fingerprint(self.settings, self.codebook, self.model_fingerprint)

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        blob = {
            "format": STATE_FORMAT,
            "settings": self.settings.to_dict(),
            "codebook_settings": dict(self.codebook_settings),
            "codebook": self.codebook.contiguous(),
            "fit_descriptors": self.fit_descriptors.contiguous(),
            "fit_names": list(self.fit_names),
            "fit_keys": list(self.fit_keys),
            "model_fingerprint": self.model_fingerprint,
            "fit_dir": self.fit_dir,
            "pca": self.pca,
        }
        tmp = path.with_name(path.name + ".tmp")
        torch.save(blob, tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path) -> FitState:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"fit state not found: {path} (build one with: python -m hsi fit ...)")
        blob = torch.load(path, map_location="cpu", weights_only=True)
        if blob.get("format") != STATE_FORMAT:
            raise SystemExit(
                f"[ERROR] {path} was built by another version of this package "
                f"(format {blob.get('format')!r}, expected {STATE_FORMAT}); "
                f"rebuild it with: python -m hsi fit --fit-dir <fit pages> "
                f"--state {path}"
            )
        return cls(
            settings=EncoderSettings.from_dict(blob["settings"]),
            codebook=blob["codebook"],
            fit_descriptors=blob["fit_descriptors"],
            fit_names=list(blob["fit_names"]),
            fit_keys=[str(k) for k in blob["fit_keys"]],
            model_fingerprint=str(blob["model_fingerprint"]),
            pca=blob.get("pca"),
            fit_dir=str(blob.get("fit_dir", "")),
            codebook_settings=dict(blob.get("codebook_settings") or {}),
            path=str(path.resolve()),
        )

    @property
    def slim(self) -> bool:
        """True for a codebook-only state (``slim-state``)."""
        return int(self.fit_descriptors.shape[0]) == 0 and self.pca is None

    def check_model(self, *fingerprints: str) -> None:
        """Stop unless the state was built with the model of one of
        ``fingerprints`` (its weights fingerprint or its file SHA-256)."""
        if self.model_fingerprint not in fingerprints:
            raise SystemExit(
                f"[ERROR] the fit state {self.path} was built with a different model "
                "checkpoint; descriptors of different models are not comparable. "
                "Download student.pth again (README.md) or rebuild the state with: "
                "python -m hsi fit ..."
            )

    def summary(self) -> str:
        s = self.settings
        if self.slim:
            return (
                f"fit state (codebook only) from {self.fit_dir or '?'}; codebook "
                f"{tuple(self.codebook.shape)}; foreground gate {s.ink_threshold:g}; "
                f"window overlap {s.overlap:g}"
            )
        n = int(self.fit_descriptors.shape[0])
        pca = f"PCA {self.pca['components'].shape[1]} dims" if self.pca else "no PCA"
        s = self.settings
        return (
            f"fit state: {n} fit pages from {self.fit_dir or '?'}; "
            f"codebook {tuple(self.codebook.shape)}; {pca}; foreground gate "
            f"{s.ink_threshold:g}; window overlap {s.overlap:g}"
        )


def fit_page_mask(state: FitState, paths) -> list[bool]:
    """Which of ``paths`` are fit-set pages (same content key)."""
    import os

    from .pages import page_digest

    fit = set(state.fit_keys)
    sizes = {k.split(":", 1)[0] for k in fit}
    out = []
    for p in paths:
        if str(os.path.getsize(p)) not in sizes:  # cheap pre-filter
            out.append(False)
        else:
            out.append(page_digest(p) in fit)
    return out
