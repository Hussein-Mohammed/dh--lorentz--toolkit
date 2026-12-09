"""Pipeline settings.

The defaults are the evaluation configuration of the student model:
224-pixel windows on a 56-pixel grid (overlap 0.75) at native
resolution with every full window kept, a Sauvola foreground gate
(window 51, k 0.2, per-patch ink fraction >= 0.04), VLAD with 100 centres
on the W-projected patch tokens, and either PCA-whitening to 384 dimensions
(base configuration) or exemplar-SVM re-encoding (full configuration),
followed by k-reciprocal nearest-neighbour query expansion (k 2).

``EncoderSettings`` holds everything that changes a page descriptor; it is
stored in the fit state, so descriptors are only ever compared when they
were produced under identical settings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

# ImageNet statistics, the input normalisation of the student.
INPUT_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
INPUT_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class EncoderSettings:
    """Settings that determine a page descriptor (stored in the fit state)."""

    tile_size: int = 224
    patch_size: int = 16
    overlap: float = 0.75  # evaluation windows: stride 56
    ink_window: int = 51  # Sauvola window of the foreground gate
    ink_k: float = 0.2  # Sauvola k
    ink_threshold: float = 0.04  # minimum ink fraction of a kept patch
    vlad_clusters: int = 100
    power_gamma: float = 0.5  # signed power normalisation of VLAD
    input_mean: tuple[float, float, float] = INPUT_MEAN
    input_std: tuple[float, float, float] = INPUT_STD

    def to_dict(self) -> dict:
        d = asdict(self)
        d["input_mean"] = list(self.input_mean)
        d["input_std"] = list(self.input_std)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> EncoderSettings:
        d = dict(d)
        d["input_mean"] = tuple(d["input_mean"])
        d["input_std"] = tuple(d["input_std"])
        return cls(**d)


@dataclass(frozen=True)
class CodebookSettings:
    """Settings of the unsupervised codebook fit (k-means on patch tokens)."""

    overlap: float = 0.0  # non-overlapping windows for the fit
    sample_images: int = 2000  # at most this many fit pages
    max_per_image: int = 256  # tokens sampled per page
    max_tokens: int = 500_000  # reservoir size
    seed: int = 42


@dataclass(frozen=True)
class Pipeline:
    """Post-processing applied to the page descriptors before ranking."""

    name: str
    pca_dim: int = 0  # PCA-whitening dimension (0 = off)
    esvm: bool = False  # exemplar-SVM re-encoding
    esvm_C: float = 1.0
    qe_k: int = 2  # k-reciprocal query expansion (0 = off)
    qe_alpha: float = 1.0
    description: str = field(default="", compare=False)


PIPELINES: dict[str, Pipeline] = {
    "base": Pipeline(
        "base",
        pca_dim=384,
        esvm=False,
        qe_k=2,
        description="VLAD, PCA-whitening (384) fitted on the fit set, "
        "query expansion, cosine ranking (base configuration)",
    ),
    "full": Pipeline(
        "full",
        pca_dim=0,
        esvm=True,
        qe_k=2,
        description="VLAD, exemplar-SVM against the fit-set pages as "
        "negatives, query expansion, cosine ranking (full "
        "configuration); the fit set must not contain the "
        "writers being analysed",
    ),
    "plain": Pipeline(
        "plain",
        pca_dim=0,
        esvm=False,
        qe_k=2,
        description="VLAD and query expansion only, no PCA or "
        "exemplar-SVM (for fit sets too small for a "
        "384-dimensional PCA)",
    ),
}

# A PCA to d dimensions needs more than d fit pages.
MIN_FIT_PAGES_FOR_PCA = 385
