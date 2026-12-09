"""Encoder settings, stored in the fit state.

224-pixel windows on a 56-pixel grid (overlap 0.75) at native resolution,
a Sauvola foreground gate (window 51, k 0.2, per-patch ink fraction
>= 0.04) and VLAD with 100 centres on the W-projected patch tokens.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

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
