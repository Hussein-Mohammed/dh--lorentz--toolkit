"""Model and fit state of a run."""

from __future__ import annotations

import torch

from .model import StudentModel, resolve_device
from .state import FitState


class Runtime:
    def __init__(self, model: StudentModel, state: FitState):
        state.check_model(model.fingerprint, model.file_sha256)
        self.model = model
        self.state = state
        self.device = model.device

    @classmethod
    def from_args(cls, args) -> Runtime:
        device = resolve_device(args.device)
        if device.type == "cuda":
            torch.backends.cudnn.benchmark = True
        model = StudentModel.load(args.model, device, dinov3_repo=args.dinov3_repo)
        state = FitState.load(args.state)
        print("[state] " + state.summary(), flush=True)
        return cls(model, state)
