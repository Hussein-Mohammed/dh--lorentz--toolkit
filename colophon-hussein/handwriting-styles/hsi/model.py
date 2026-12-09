"""The final student: DINOv3 ViT-B/16 with the readout map W.

The student checkpoint (``student.pth`` of the released weights) holds the backbone state under
``backbone`` and the affine map W (768 -> 384) under ``distill_proj``.
Every patch token is projected by W and L2-normalised before aggregation
(the readout used at evaluation).

The backbone architecture is built from the DINOv3 source code (see
README.md); no DINOv3 weights are needed, the student checkpoint
provides all of them.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DINOV3_ENTRY = "dinov3_vitb16"
DINOV3_COMMIT = "346f38fee679c56a6888f91c51670fae61d364e0"


def resolve_device(requested: str = "auto") -> torch.device:
    """``auto`` = the first CUDA device when available, else the CPU."""
    req = str(requested or "auto").lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        print(
            f"[WARN] no CUDA GPU visible (PyTorch {torch.__version__}, CUDA build "
            f"{torch.version.cuda}); running on the CPU, which is much slower. "
            "Install a CUDA build of PyTorch to use the GPU.",
            flush=True,
        )
        return torch.device("cpu")
    if req.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA requested but not available; running on the CPU.", flush=True)
        return torch.device("cpu")
    dev = torch.device(req)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    return dev


def patch_ink_fraction(
    images: torch.Tensor, grid_h: int, grid_w: int, mean, std, *, window: int = 51, k: float = 0.2, morph_open: int = 0
) -> torch.Tensor:
    """Per-patch ink fraction of a NORMALISED tile batch (the foreground gate).

    De-normalise, average the three channels to grey (0-255), threshold with
    Sauvola (local mean and deviation over a replicate-padded window), count
    the ink (dark) pixels of each patch. Returns ``[B, grid_h * grid_w]`` in
    [0, 1], row-major over the patch grid.
    """
    B, C, H, W = images.shape
    device = images.device
    m = torch.as_tensor(mean, device=device, dtype=torch.float32).view(1, -1, 1, 1)
    s = torch.as_tensor(std, device=device, dtype=torch.float32).view(1, -1, 1, 1)
    raw = images.to(torch.float32) * s + m
    gray = (raw.mean(dim=1, keepdim=True).clamp(0.0, 1.0)) * 255.0

    win = int(window) | 1
    pad = win // 2
    gpad = F.pad(gray, (pad, pad, pad, pad), mode="replicate")
    mean_loc = F.avg_pool2d(gpad, win, stride=1)
    sq = F.avg_pool2d(gpad * gpad, win, stride=1)
    std_loc = (sq - mean_loc * mean_loc).clamp_min(0.0).sqrt()
    thr = mean_loc * (1.0 + float(k) * (std_loc / 128.0 - 1.0))
    ink = (gray < thr).to(torch.float32)

    mk = int(morph_open or 0)
    if mk > 1:
        p = mk // 2
        eroded = -F.max_pool2d(F.pad(-ink, (p, p, p, p), value=0.0), mk, stride=1)
        ink = F.max_pool2d(F.pad(eroded, (p, p, p, p), value=0.0), mk, stride=1)

    ph, pw = max(1, H // int(grid_h)), max(1, W // int(grid_w))
    frac = F.avg_pool2d(ink, (ph, pw), stride=(ph, pw))
    return frac[:, 0, : int(grid_h), : int(grid_w)].reshape(B, int(grid_h) * int(grid_w))


def file_sha256(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def weights_fingerprint(ck: dict) -> str:
    """SHA-256 of the backbone and W tensors (ignores other checkpoint entries)."""
    h = hashlib.sha256()
    for part in ("backbone", "distill_proj"):
        for k in sorted(ck[part]):
            v = ck[part][k]
            h.update(f"{part}/{k}/{v.dtype}/{tuple(v.shape)}".encode())
            h.update(v.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    return "w:" + h.hexdigest()


def checkpoint_fingerprints(checkpoint) -> tuple[str, str]:
    """``(weights fingerprint, file SHA-256)`` of a student checkpoint."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or "backbone" not in ck or "distill_proj" not in ck:
        raise SystemExit(f"[ERROR] {checkpoint}: not a student checkpoint (no 'backbone' and 'distill_proj' entries)")
    return weights_fingerprint(ck), file_sha256(checkpoint)


PACKAGE_DIR = Path(__file__).resolve().parents[1]


def dinov3_candidates(repo_dir: str | None = None):
    """Folders searched for the DINOv3 code, in order: ``repo_dir``,
    ``$DINOV3_REPO_DIR``, ``third_party/dinov3`` of this folder, and the
    torch hub cache (``<torch hub dir>/facebookresearch_dinov3_main``)."""
    out = []
    for c in (
        repo_dir,
        os.environ.get("DINOV3_REPO_DIR"),
        PACKAGE_DIR / "third_party" / "dinov3",
        os.path.join(torch.hub.get_dir(), "facebookresearch_dinov3_main"),
    ):
        if c and str(c) not in out:
            out.append(str(c))
    return out


def import_dinov3_backbones(repo_dir: str | None = None):
    """Import ``dinov3.hub.backbones`` from a local copy of the DINOv3 code
    (searched in the folders of :func:`dinov3_candidates`)."""
    candidates = dinov3_candidates(repo_dir)
    for c in candidates:
        if os.path.isdir(os.path.join(c, "dinov3")):
            if c not in sys.path:
                sys.path.insert(0, c)
            return importlib.import_module("dinov3.hub.backbones")
    raise SystemExit(
        "[ERROR] DINOv3 source code not found (looked in: " + ", ".join(candidates) + "). Clone it once:\n"
        "  git clone https://github.com/facebookresearch/dinov3 <dir>\n"
        f"  git -C <dir> checkout {DINOV3_COMMIT}\n"
        "with <dir> one of the folders above (searched automatically), or pass "
        "--dinov3-repo <dir>. python check_setup.py --fetch-dinov3 clones it into "
        "third_party/dinov3 of this folder."
    )


class StudentModel:
    """Tile batch -> W-projected, L2-normalised patch tokens + ink fractions.

    ``net`` is any module whose ``forward_features(x, masks=None)`` returns
    the DINOv3 dict (``x_norm_clstoken``, ``x_norm_patchtokens``); ``proj``
    is the readout map W.
    """

    def __init__(
        self,
        net: nn.Module,
        proj: nn.Module,
        device: torch.device,
        *,
        amp: bool | None = None,
        fingerprint: str = "",
        checkpoint: str = "",
        file_sha256: str = "",
    ):
        self.net = net.to(device).eval()
        self.proj = proj.to(device).eval()
        for p in list(self.net.parameters()) + list(self.proj.parameters()):
            p.requires_grad_(False)
        self.device = device
        self.amp = (device.type == "cuda") if amp is None else bool(amp)
        self.fingerprint = fingerprint  # of the weights (weights_fingerprint)
        self.file_sha256 = file_sha256 or fingerprint
        self.checkpoint = checkpoint
        self.out_dim = int(self.proj.weight.shape[0])

    @classmethod
    def load(
        cls, checkpoint: str, device: torch.device, *, dinov3_repo: str | None = None, amp: bool | None = None
    ) -> StudentModel:
        ckpt_path = Path(checkpoint)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"model checkpoint not found: {checkpoint}")
        try:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise SystemExit(
                f"[ERROR] could not read {checkpoint} as a weights-only checkpoint "
                f"({exc!r}); expected the released student checkpoint"
            ) from exc
        if not isinstance(ck, dict) or "backbone" not in ck:
            raise SystemExit(f"[ERROR] {checkpoint}: no 'backbone' entry; expected the released student checkpoint")
        pw = ck.get("distill_proj")
        if not isinstance(pw, dict) or "weight" not in pw:
            raise SystemExit(
                f"[ERROR] {checkpoint}: no readout map W ('distill_proj'); only the "
                "distilled student checkpoints carry it"
            )

        backbones = import_dinov3_backbones(dinov3_repo)
        entry = getattr(backbones, DINOV3_ENTRY)
        net = entry(pretrained=False)
        sd = {(k[len("backbone.") :] if k.startswith("backbone.") else k): v for k, v in ck["backbone"].items()}
        res = net.load_state_dict(sd, strict=False)
        missing = list(getattr(res, "missing_keys", []))
        unexpected = list(getattr(res, "unexpected_keys", []))
        if missing or unexpected:
            raise SystemExit(
                f"[ERROR] {checkpoint} does not match the DINOv3 {DINOV3_ENTRY} "
                f"architecture: {len(missing)} missing, {len(unexpected)} "
                f"unexpected tensors (e.g. missing {missing[:3]}, unexpected "
                f"{unexpected[:3]}). Check the DINOv3 clone is at commit "
                f"{DINOV3_COMMIT}."
            )

        w = pw["weight"]
        proj = nn.Linear(int(w.shape[1]), int(w.shape[0]), bias="bias" in pw)
        proj.load_state_dict(pw)
        print(
            f"[model] {ckpt_path.name}: DINOv3 {DINOV3_ENTRY}, "
            f"{len(sd)} backbone tensors, readout W {w.shape[1]} -> "
            f"{w.shape[0]}; device {device}",
            flush=True,
        )
        return cls(
            net,
            proj,
            device,
            amp=amp,
            fingerprint=weights_fingerprint(ck),
            checkpoint=str(ckpt_path.resolve()),
            file_sha256=file_sha256(ckpt_path),
        )

    @torch.no_grad()
    def encode(
        self, tiles: torch.Tensor, *, mean, std, ink_window: int, ink_k: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode normalised tiles ``[B, 3, T, T]`` (already on the device).

        Returns ``tokens [B, P, D]`` and ``cls [B, D]`` (W-projected,
        L2-normalised, float32) and ``ink [B, P]`` (float32).
        """
        ctx = torch.amp.autocast(self.device.type) if self.amp else contextlib.nullcontext()
        with ctx:
            feats = self.net.forward_features(tiles, masks=None)
            cls_tok = feats["x_norm_clstoken"]
            patches = feats["x_norm_patchtokens"]
            grid = int(round(patches.shape[1] ** 0.5))
            ink = patch_ink_fraction(tiles, grid, grid, mean, std, window=ink_window, k=ink_k, morph_open=0)
            head = getattr(self.net, "head", None)
            if head is not None:
                cls_tok = head(cls_tok)
            tokens = F.normalize(self.proj(patches.float()), dim=-1)
            cls_vec = F.normalize(self.proj(cls_tok.float()), dim=1)
        return tokens.float(), cls_vec.float(), ink.float()
