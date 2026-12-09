"""``slim-state``: copy a fit state with the codebook and settings only."""

from __future__ import annotations

from pathlib import Path, PureWindowsPath

import torch

from ..model import checkpoint_fingerprints
from ..state import FitState


def run(args) -> int:
    st = FitState.load(args.state)
    weights, file_sha = checkpoint_fingerprints(args.model)
    if st.model_fingerprint not in (weights, file_sha):
        raise SystemExit(
            f"[ERROR] {args.state} was not built with {args.model}; pass --model <the checkpoint it was built with>"
        )
    out = Path(args.out)
    if out.exists() and out.resolve() == Path(args.state).resolve():
        raise SystemExit("[ERROR] --out must differ from --state")
    slim = FitState(
        settings=st.settings,
        codebook=st.codebook.clone(),
        fit_descriptors=torch.zeros(0, int(st.fit_descriptors.shape[1]), dtype=st.fit_descriptors.dtype),
        fit_names=[],
        fit_keys=[],
        model_fingerprint=weights,
        pca=None,
        fit_dir=PureWindowsPath(st.fit_dir).name if st.fit_dir else "",  # folder name only, no local path
        codebook_settings=dict(st.codebook_settings),
    )
    slim.save(out)
    print(f"[slim-state] {out}: {out.stat().st_size / 1024:.0f} KB; " + slim.summary())
    return 0
