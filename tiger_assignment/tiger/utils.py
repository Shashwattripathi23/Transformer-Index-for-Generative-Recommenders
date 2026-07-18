"""Generic helpers: seeding, checkpointing, LR schedule."""
import math
import os
import random

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(
    path,
    model,
    optimizer=None,
    scheduler=None,
    epoch=0,
    step=0,
    val_metric=float("-inf"),
    extras=None,
):
    state = {
        "epoch": epoch,
        "step": step,
        "val_metric": val_metric,
        "model_state_dict": model.state_dict(),
    }
    if optimizer is not None:
        state["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler_state_dict"] = scheduler.state_dict()
    if extras:
        state["extras"] = extras
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(state, path)


def load_checkpoint(
    path,
    model,
    optimizer=None,
    scheduler=None,
    map_location="cpu",
):
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    return ckpt


def warmup_inverse_sqrt(optimizer, warmup_steps):
    """Linear warmup over `warmup_steps`, then lr ∝ 1/sqrt(step / warmup_steps)."""
    warmup_steps = max(1, warmup_steps)

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return (current_step + 1) / warmup_steps
        return math.sqrt(warmup_steps / (current_step + 1))

    return LambdaLR(optimizer, lr_lambda)


def count_parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
