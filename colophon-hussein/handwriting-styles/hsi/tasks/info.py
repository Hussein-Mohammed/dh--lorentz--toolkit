"""``info``: check the installation, the model and the fit state."""

from __future__ import annotations

import platform

import torch

from ..model import StudentModel, import_dinov3_backbones, resolve_device
from ..state import FitState


def run(args) -> int:
    print(f"python {platform.python_version()}, torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"  cuda:{i} {p.name}, {p.total_memory / 2**30:.1f} GB")
    ok = True
    try:
        mod = import_dinov3_backbones(args.dinov3_repo)
        print(f"DINOv3 code: {mod.__file__}")
    except (Exception, SystemExit) as exc:
        print(f"DINOv3 code: NOT FOUND\n{exc}")
        ok = False
    model = None
    if args.model and ok:
        try:
            model = StudentModel.load(args.model, resolve_device(args.device), dinov3_repo=args.dinov3_repo)
            print(f"model: weights {model.fingerprint}, file sha256 {model.file_sha256}")
        except (Exception, SystemExit) as exc:
            print(f"model: FAILED ({exc})")
            ok = False
    elif not args.model:
        print("model: not given (--model or HSI_MODEL)")
    if args.state:
        try:
            st = FitState.load(args.state)
            print(st.summary())
            print(f"  encoder settings: {st.settings.to_dict()}")
            if model is not None:
                same = st.model_fingerprint in (model.fingerprint, model.file_sha256)
                print(f"  built with this model: {'yes' if same else 'NO'}")
                ok = ok and same
        except (Exception, SystemExit) as exc:
            print(f"fit state: FAILED ({exc})")
            ok = False
    return 0 if ok else 1
