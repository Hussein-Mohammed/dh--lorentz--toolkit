#!/usr/bin/env python
"""Check the setup: packages, GPU, DINOv3 code, model and fit state.

    python check_setup.py [--fetch-dinov3] [--tests] [--model ...] [--state ...]

--fetch-dinov3 clones the DINOv3 code into third_party/dinov3. Exit code 1
when something required is missing.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
MISSING, WARNINGS = [], []


def line(status: str, what: str, detail: str = "") -> None:
    print(f"  [{status:<4}] {what}" + (f": {detail}" if detail else ""), flush=True)


def ok(what, detail=""):
    line("OK", what, detail)


def warn(what, detail="", todo=None):
    line("WARN", what, detail)
    if todo:
        WARNINGS.append(todo)


def miss(what, detail="", todo=None):
    line("MISS", what, detail)
    MISSING.append(todo or what)


def section(title: str) -> None:
    print(f"\n== {title}", flush=True)


def version_tuple(v: str):
    return tuple(int(x) for x in re.findall(r"\d+", str(v))[:3])


def pick(cli_value, name, default=None):
    if cli_value:
        return cli_value, "option"
    if os.environ.get(name):
        return os.environ[name], "environment"
    return default, "default"


# --------------------------------------------------------------------------


def check_python():
    section("1. Python and packages")
    v = sys.version_info
    detail = f"{sys.version.split()[0]} at {sys.executable}"
    env = os.environ.get("CONDA_DEFAULT_ENV")
    if env:
        detail += f" (conda environment '{env}')"
    if v < (3, 10):
        miss("Python", detail + " - needs 3.10 or later")
    else:
        ok("Python", detail)

    required = [  # import name, pip name, minimum version, purpose
        ("torch", "torch", "2.1", "the model"),
        ("numpy", "numpy", "1.23", "arrays"),
        ("cv2", "opencv-python", "4.7", "reading images"),
        ("sklearn", "scikit-learn", "1.3", "k-means (fit), robust line fit"),
        ("scipy", "scipy", "1.9", "hierarchical clustering"),
        ("tqdm", "tqdm", "4.0", "progress bars"),
    ]
    optional = [
        ("matplotlib", "matplotlib", "3.6", "scatter.png of the lines run"),
        ("pytest", "pytest", "7.0", "the unit tests"),
        ("PIL", "pillow", "9.0", "one unit test"),
    ]
    for mod, pip, vmin, why in required + optional:
        is_req = (mod, pip, vmin, why) in required
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "?")
            if ver != "?" and version_tuple(ver) < version_tuple(vmin):
                (miss if is_req else warn)(pip, f"{ver} is older than {vmin} ({why})", f"pip install --upgrade {pip}")
            else:
                ok(pip, ver)
        except Exception as exc:  # ImportError or a broken install
            if is_req:
                miss(
                    pip,
                    f"not importable ({exc.__class__.__name__}: {exc}); needed for {why}",
                    f"pip install {pip}"
                    if pip != "torch"
                    else "install PyTorch with CUDA: https://pytorch.org/get-started/locally/",
                )
            else:
                warn(pip, f"not installed (optional: {why})")


def check_gpu(device_req: str):
    section("2. PyTorch, CUDA and the GPU")
    try:
        import torch
    except Exception:
        miss("PyTorch", "not importable (see section 1)")
        return None
    ok("PyTorch build", f"{torch.__version__}, CUDA build {torch.version.cuda or 'none (CPU only)'}")
    if not torch.cuda.is_available():
        if torch.version.cuda is None:
            warn(
                "CUDA",
                "this PyTorch is a CPU-only build; everything runs on the CPU (slow)",
                "for a GPU: install a CUDA build of PyTorch (https://pytorch.org/get-started/locally/)",
            )
        else:
            warn(
                "CUDA",
                "CUDA build, but no GPU is visible (driver? CUDA_VISIBLE_DEVICES?); everything runs on the CPU (slow)",
                "check the NVIDIA driver (nvidia-smi) and CUDA_VISIBLE_DEVICES",
            )
        return torch.device("cpu")
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        ok(f"GPU cuda:{i}", f"{p.name}, {p.total_memory / 2**30:.1f} GB, compute capability {p.major}.{p.minor}")
    req = (device_req or "auto").lower()
    dev = torch.device("cuda" if req == "auto" else req)
    try:
        t0 = time.time()
        x = torch.randn(2048, 2048, device=dev)
        with torch.amp.autocast("cuda"):
            y = (x @ x).float().sum().item()
        torch.cuda.synchronize()
        ok(
            f"GPU computation on {dev}",
            f"fp16 matrix product in {time.time() - t0:.2f} s" + ("" if y == y else " (NaN!)"),
        )
    except Exception as exc:
        miss(f"GPU computation on {dev}", f"{exc.__class__.__name__}: {exc}")
    return dev


def git_commit(folder: Path):
    git = shutil.which("git")
    if git:
        try:
            r = subprocess.run(
                [git, "-C", str(folder), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20
            )
            if r.returncode == 0:
                return r.stdout.strip()
        except Exception:
            pass
    head = folder / ".git" / "HEAD"
    if head.is_file():
        s = head.read_text().strip()
        if s.startswith("ref:"):
            ref = folder / ".git" / s.split(None, 1)[1]
            if ref.is_file():
                return ref.read_text().strip()
        else:
            return s
    return None


def check_dinov3(repo_opt, fetch: bool):
    section("3. DINOv3 source code (architecture only)")
    sys.path.insert(0, str(PKG))
    try:
        from hsi.model import DINOV3_COMMIT, dinov3_candidates
    except Exception as exc:
        miss("DINOv3 check", f"cannot run without PyTorch ({exc})")
        return None
    found = None
    for c in dinov3_candidates(repo_opt):
        has = (Path(c) / "dinov3").is_dir()
        print(f"         {'found ' if has else 'absent'}  {c}")
        if has and found is None:
            found = Path(c)
    if found is None and fetch:
        target = PKG / "third_party" / "dinov3"
        git = shutil.which("git")
        if not git:
            miss("DINOv3 code", "not found, and git is not on PATH for --fetch-dinov3")
            return None
        print(f"         cloning https://github.com/facebookresearch/dinov3 into {target} ...")
        target.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([git, "clone", "https://github.com/facebookresearch/dinov3", str(target)])
        if r.returncode == 0:
            subprocess.run([git, "-C", str(target), "checkout", DINOV3_COMMIT])
            found = target
    if found is None:
        hub = PKG / "third_party" / "dinov3"
        miss(
            "DINOv3 code",
            "not found in any folder above",
            f"run: python {Path(__file__).name} --fetch-dinov3   (or: git clone "
            f'https://github.com/facebookresearch/dinov3 "{hub}" and '
            f'git -C "{hub}" checkout {DINOV3_COMMIT})',
        )
        return None
    commit = git_commit(found)
    if commit is None:
        warn(
            "DINOv3 commit",
            f"unknown (no git metadata in {found}); the model check below shows whether the architecture matches",
        )
    elif commit != DINOV3_COMMIT:
        warn(
            "DINOv3 commit",
            f"{commit[:12]} (tested: {DINOV3_COMMIT[:12]}); the "
            "model check below shows whether the architecture matches",
            f'optional: git -C "{found}" checkout {DINOV3_COMMIT}',
        )
    else:
        ok("DINOv3 commit", commit[:12])
    try:
        from hsi.model import import_dinov3_backbones

        mod = import_dinov3_backbones(str(found))
        ok("DINOv3 import", mod.__file__)
    except BaseException as exc:
        miss(
            "DINOv3 import",
            f"{exc.__class__.__name__}: {exc}",
            "a module the DINOv3 code imports is missing: pip install it",
        )
        return None
    return str(found)


def check_model(model_path, how, repo, device):
    section("4. Student checkpoint")
    if not model_path:
        models = PKG / "models"
        pths = sorted(models.glob("*.pth")) if models.is_dir() else []
        miss(
            "model",
            f"no student checkpoint (looked for {models / 'student.pth'})"
            + (f"; .pth files there: {[p.name for p in pths]}" if pths else ""),
            f"download student.pth (README.md) into {models}",
        )
        return None
    p = Path(model_path)
    if not p.is_file():
        miss("model", f"{p} does not exist (from {how})", f"download student.pth (README.md) to {p}, or fix HSI_MODEL")
        return None
    ok("model file", f"{p} ({p.stat().st_size / 2**20:.0f} MB, from {how})")
    if repo is None:
        miss(
            "model load",
            "skipped: needs the DINOv3 code (section 3)",
            "model load: skipped until the DINOv3 code is in place; run this check again",
        )
        return None
    try:
        import torch
        from hsi.model import StudentModel
        from hsi.settings import EncoderSettings

        m = StudentModel.load(str(p), device, dinov3_repo=repo)
        ok("model load", f"backbone and readout W ({m.out_dim} dims); file sha256 {m.file_sha256[:16]}...")
    except BaseException as exc:
        miss("model load", f"{exc}")
        return None
    try:
        s = EncoderSettings()
        tiles = torch.ones(2, 3, 224, 224)
        tiles[1, :, 100:112, 20:200] = 0.0  # a dark stroke
        mean = torch.tensor(s.input_mean).view(1, 3, 1, 1)
        std = torch.tensor(s.input_std).view(1, 3, 1, 1)
        tiles = ((tiles - mean) / std).to(device)
        t0 = time.time()
        tok, cls, ink = m.encode(tiles, mean=s.input_mean, std=s.input_std, ink_window=s.ink_window, ink_k=s.ink_k)
        dt = time.time() - t0
        good = (
            tuple(tok.shape) == (2, 196, m.out_dim)
            and bool(torch.isfinite(tok).all())
            and float(ink[1].max()) > 0
            and float(ink[0].max()) == 0
        )
        (ok if good else miss)(
            "forward pass",
            f"tokens {tuple(tok.shape)}, ink gate {'responds' if good else 'WRONG'}, {dt:.2f} s on {device}",
        )
    except BaseException as exc:
        miss("forward pass", f"{exc.__class__.__name__}: {exc}")
    return m


def check_states(state_path, how, model):
    section("5. Fit states")
    try:
        from hsi.state import FitState
    except Exception as exc:
        warn("fit states", f"cannot check ({exc})")
        return
    states = sorted((PKG / "states").glob("*.pt")) if (PKG / "states").is_dir() else []
    configured = Path(state_path) if state_path else None
    if configured is not None and configured.resolve() not in [s.resolve() for s in states]:
        states.insert(0, configured)
    if not states:
        miss(
            "fit state",
            f"none in {PKG / 'states'}",
            "states/colophons_train.pt comes with this folder: update your clone (git pull)",
        )
        return
    for s in states:
        tag = " (--state)" if configured is not None and s.resolve() == configured.resolve() else ""
        if not s.is_file():
            miss(f"{s.name}{tag}", f"does not exist (from {how})")
            continue
        try:
            st = FitState.load(s)
        except BaseException as exc:
            miss(f"{s.name}{tag}", str(exc))
            continue
        same = model is not None and st.model_fingerprint in (model.fingerprint, model.file_sha256)
        detail = st.summary() + ("" if model is None else f"; built with this model: {'yes' if same else 'NO'}")
        if model is not None and not same:
            miss(f"{s.name}{tag}", detail, "download student.pth again from the link in README.md")
        else:
            ok(f"{s.name}{tag}", detail)


def run_tests():
    section("6. Unit tests (CPU, stand-in network)")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(PKG / "tests")], cwd=str(PKG))
    (ok if r.returncode == 0 else miss)("unit tests", "passed" if r.returncode == 0 else "FAILED")


def main() -> int:
    ap = argparse.ArgumentParser(description="Check the setup of the line-grouping tool.")
    ap.add_argument("--model")
    ap.add_argument("--state")
    ap.add_argument("--dinov3-repo")
    ap.add_argument("--device", default=None)
    ap.add_argument("--fetch-dinov3", action="store_true")
    ap.add_argument("--tests", action="store_true")
    a = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            s.reconfigure(errors="backslashreplace")

    default_model = PKG / "models" / "student.pth"
    default_state = PKG / "states" / "colophons_train.pt"
    model_path, model_how = pick(a.model, "HSI_MODEL", str(default_model) if default_model.is_file() else None)
    state_path, state_how = pick(a.state, "HSI_STATE", str(default_state) if default_state.is_file() else None)
    repo_opt, _ = pick(a.dinov3_repo, "DINOV3_REPO_DIR")
    device_req, _ = pick(a.device, "HSI_DEVICE", "auto")
    print(f"Folder: {PKG}")

    check_python()
    device = check_gpu(device_req)
    repo = check_dinov3(repo_opt, a.fetch_dinov3)
    model = check_model(model_path, model_how, repo, device) if device is not None else None
    check_states(state_path, state_how, model)
    if a.tests:
        run_tests()

    print("\n== Summary")
    if MISSING:
        print(f"  {len(MISSING)} problem(s) to fix:")
        for t in dict.fromkeys(MISSING):
            print(f"    - {t}")
    for t in dict.fromkeys(WARNINGS):
        print(f"    note: {t}")
    if not MISSING:
        print("  Everything required is in place.")
    return 1 if MISSING else 0


if __name__ == "__main__":
    sys.exit(main())
