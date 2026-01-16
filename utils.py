import json
import os
import random
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


def count_params(model: nn.Module, trainable_only: bool = True) -> int:
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def format_num(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n/1_000_000_000:.3f}B"
    if n >= 1_000_000:
        return f"{n/1_000_000:.3f}M"
    if n >= 1_000:
        return f"{n/1_000:.3f}K"
    return str(n)


def save_json(path: str, obj: Any):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if is_dataclass(obj):
        obj = asdict(obj)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def get_lr(optimizer: torch.optim.Optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


def set_lr(optimizer: torch.optim.Optimizer, lr: float):
    for pg in optimizer.param_groups:
        pg["lr"] = lr


@torch.no_grad()
def accuracy_top1(logits: torch.Tensor, targets: torch.Tensor) -> float:
    pred = logits.argmax(dim=1)
    return float((pred == targets).float().mean().item())


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: str) -> Dict[str, float]:
    model.eval()
    ce = nn.CrossEntropyLoss(reduction="sum")
    total = 0
    correct = 0
    loss_sum = 0.0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss_sum += float(ce(logits, y).item())
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += int(y.numel())
    return {
        "loss": loss_sum / max(1, total),
        "acc": correct / max(1, total),
        "n": float(total),
    }


def cosine_lr_epoch(base_lr: float, epoch: int, total_epochs: int, warmup_epochs: int = 0) -> float:
    """
    Epoch-based cosine schedule with optional warmup.
    """
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return base_lr * float(epoch + 1) / float(warmup_epochs)
    # cosine from [warmup_epochs, total_epochs)
    t = (epoch - warmup_epochs) / max(1, (total_epochs - warmup_epochs))
    # cos(pi * t) in [1..-1]
    return base_lr * 0.5 * (1.0 + float(np.cos(np.pi * t)))


def stable_target_controller(
    acc: float,
    target_acc: float,
    streak: int,
    first_hit_epoch: Optional[int],
    epoch: int,
    optimizer: torch.optim.Optimizer,
    lr_decay: float,
) -> Tuple[int, Optional[int], bool]:
    """
    Implements your rule:
      - Record first epoch reaching target (first_hit_epoch)
      - After first hit: if an epoch fails target, decay LR and reset streak.
      - If target met: increment streak.
      - Stop when streak reaches 5.

    Returns: (new_streak, first_hit_epoch, should_stop)
    """
    should_stop = False

    if first_hit_epoch is None and acc >= target_acc:
        first_hit_epoch = epoch
        streak = 1
        return streak, first_hit_epoch, False

    if first_hit_epoch is None:
        # not yet hit
        return 0, None, False

    # stabilization phase
    if acc >= target_acc:
        streak += 1
        if streak >= 5:
            should_stop = True
    else:
        # failed => lower lr, reset streak
        lr_now = get_lr(optimizer)
        new_lr = lr_now * lr_decay
        set_lr(optimizer, new_lr)
        streak = 0

    return streak, first_hit_epoch, should_stop


def model_arch_str(widths: List[int]) -> str:
    return f"SmallCNN(widths={widths})"


def print_model_brief(logger, model: nn.Module, widths: List[int]):
    p = count_params(model, trainable_only=True)
    logger.info(f"Model: {model_arch_str(widths)} | params={p} ({format_num(p)})")


def ensure_int_list(s: str) -> List[int]:
    """
    Parse "64,64,128" -> [64,64,128]
    """
    parts = [p.strip() for p in s.split(",") if p.strip()]
    return [int(p) for p in parts]


def round_to_multiple(x: int, m: int) -> int:
    return int((x + m - 1) // m) * m


def make_width_grid(
    min_w: int = 8,
    max_w: int = 256,
    base_step: int = 8,
    extra: Optional[List[int]] = None,
) -> List[int]:
    """
    Coarse grid: multiples of base_step, plus any extras.
    """
    xs = list(range(min_w, max_w + 1, base_step))
    if extra:
        xs.extend(extra)
    xs = sorted(set(xs))
    return xs
