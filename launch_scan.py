import argparse
import os
import time
from copy import deepcopy
from typing import List, Tuple

from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim

from cifar10_data import build_cifar10_loaders
from logger import get_logger, make_run_dir
from smallcnn import SmallCNN
from utils import (
    count_params,
    cosine_lr_epoch,
    evaluate,
    format_num,
    get_lr,
    make_width_grid,
    print_model_brief,
    save_json,
    seed_everything,
    set_lr,
    stable_target_controller,
    ensure_int_list,
    round_to_multiple,
)


def train_until_stable(
    widths: List[int],
    device: str,
    train_loader,
    test_loader,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    base_lr: float,
    momentum: float,
    wd: float,
    warmup: int,
    target_acc: float,
    lr_decay_on_miss: float,
    logger,
) -> Tuple[float, int, int, str]:
    """
    Train a fresh model from scratch with given widths.
    Returns: (best_acc, first_hit_epoch(1-based or -1), stable_hit_epoch(1-based or -1), ckpt_path)
    """
    seed_everything(seed)
    model = SmallCNN(widths=widths, num_classes=10).to(device)
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=momentum, weight_decay=wd, nesterov=True)
    criterion = nn.CrossEntropyLoss()

    best_acc = -1.0
    best_epoch = -1
    first_hit_epoch = None
    stable_streak = 0
    stable_hit_epoch = None

    for epoch in range(epochs):
        # cosine only before first hit
        if first_hit_epoch is None:
            lr_epoch = cosine_lr_epoch(base_lr, epoch, epochs, warmup_epochs=warmup)
            set_lr(optimizer, lr_epoch)

        model.train()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        stats = evaluate(model, test_loader, device=device)
        acc = float(stats["acc"])
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch

        if (epoch + 1) % 10 == 0:
            logger.info(f"[PROGRESS] widths={widths} epoch={epoch + 1}/{epochs} best_acc={best_acc:.4f}")

        stable_streak, first_hit_epoch, should_stop = stable_target_controller(
            acc=acc,
            target_acc=target_acc,
            streak=stable_streak,
            first_hit_epoch=first_hit_epoch,
            epoch=epoch,
            optimizer=optimizer,
            lr_decay=lr_decay_on_miss,
        )
        if should_stop:
            stable_hit_epoch = epoch
            break

    # Save a minimal checkpoint for traceability
    ckpt_path = os.path.join(logger.run_dir if hasattr(logger, "run_dir") else ".", "tmp.pt")
    torch.save({"state_dict": model.state_dict(), "widths": widths}, ckpt_path)

    return (
        float(best_acc),
        -1 if first_hit_epoch is None else int(first_hit_epoch + 1),
        -1 if stable_hit_epoch is None else int(stable_hit_epoch + 1),
        ckpt_path,
    )


def meets_target(stable_hit_epoch: int) -> bool:
    return stable_hit_epoch != -1


def search_min_width_for_layer(
    base_widths: List[int],
    layer_idx: int,
    grid: List[int],
    device: str,
    train_loader,
    test_loader,
    *,
    seed: int,
    epochs: int,
    base_lr: float,
    momentum: float,
    wd: float,
    warmup: int,
    target_acc: float,
    lr_decay_on_miss: float,
    logger,
) -> Tuple[int, dict]:
    """
    Coarse scan ascending on grid; once first success is found, refine by discrete "binary" search
    between previous fail and success (multiples of step).
    """
    assert 0 <= layer_idx < 3

    step = grid[1] - grid[0] if len(grid) >= 2 else 8

    trials = []
    prev_fail = None
    first_succ = None

    for w in grid:
        widths = base_widths[:]
        widths[layer_idx] = w

        logger.info(f"[SCAN] layer={layer_idx} try widths={widths}")
        best_acc, first_hit, stable_hit, _ = train_until_stable(
            widths=widths,
            device=device,
            train_loader=train_loader,
            test_loader=test_loader,
            seed=seed,
            epochs=epochs,
            batch_size=0,
            base_lr=base_lr,
            momentum=momentum,
            wd=wd,
            warmup=warmup,
            target_acc=target_acc,
            lr_decay_on_miss=lr_decay_on_miss,
            logger=logger,
        )
        ok = meets_target(stable_hit)
        trials.append(
            {
                "widths": widths,
                "ok": bool(ok),
                "best_acc": float(best_acc),
                "first_hit_epoch": int(first_hit),
                "stable_hit_epoch": int(stable_hit),
            }
        )

        if ok:
            first_succ = w
            break
        prev_fail = w

    if first_succ is None:
        return base_widths[layer_idx], {"trials": trials, "result": "no_success"}

    # refine only if we have a fail below succ
    if prev_fail is None:
        return first_succ, {"trials": trials, "result": "success_at_min_grid"}

    lo = prev_fail
    hi = first_succ
    # discrete bisection on multiples of step
    while hi - lo > step:
        mid = round_to_multiple((lo + hi) // 2, step)
        mid = max(lo + step, min(hi - step, mid))

        widths = base_widths[:]
        widths[layer_idx] = mid

        logger.info(f"[REFINE] layer={layer_idx} mid={mid} widths={widths}")
        best_acc, first_hit, stable_hit, _ = train_until_stable(
            widths=widths,
            device=device,
            train_loader=train_loader,
            test_loader=test_loader,
            seed=seed,
            epochs=epochs,
            batch_size=0,
            base_lr=base_lr,
            momentum=momentum,
            wd=wd,
            warmup=warmup,
            target_acc=target_acc,
            lr_decay_on_miss=lr_decay_on_miss,
            logger=logger,
        )
        ok = meets_target(stable_hit)
        trials.append(
            {
                "widths": widths,
                "ok": bool(ok),
                "best_acc": float(best_acc),
                "first_hit_epoch": int(first_hit),
                "stable_hit_epoch": int(stable_hit),
            }
        )

        if ok:
            hi = mid
        else:
            lo = mid

    return hi, {"trials": trials, "result": "refined_success"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_root", type=str, default="runs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--data_root", type=str, default="./data_root")
    parser.add_argument("--num_workers", type=int, default=4)

    parser.add_argument("--baseline_widths", type=str, default="64,64,128")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch_size", type=int, default=128)

    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--warmup", type=int, default=5)

    parser.add_argument("--target_acc", type=float, default=0.85)
    parser.add_argument("--lr_decay_on_miss", type=float, default=0.5)

    parser.add_argument("--min_w", type=int, default=8)
    parser.add_argument("--max_w", type=int, default=256)
    parser.add_argument("--step", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=1, help="coordinate descent rounds")

    args = parser.parse_args()

    seed_everything(args.seed)

    run_dir = make_run_dir(args.run_root, "scan")
    logger = get_logger(run_dir)
    # small trick: attach run_dir for helper
    logger.run_dir = run_dir

    logger.info(f"Run dir: {run_dir}")
    logger.info(f"Args: {vars(args)}")

    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    logger.info(f"Device: {device}")

    train_loader, test_loader = build_cifar10_loaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.startswith("cuda"),
        data_root=args.data_root,
    )

    base_widths = ensure_int_list(args.baseline_widths)
    logger.info(f"Baseline widths: {base_widths}")

    grid = make_width_grid(min_w=args.min_w, max_w=args.max_w, base_step=args.step)

    t0 = time.time()
    history = []
    widths = base_widths[:]

    for r in range(args.rounds):
        logger.info(f"==== SCAN ROUND {r+1}/{args.rounds} ====")
        for layer_idx in range(3):
            best_w, meta = search_min_width_for_layer(
                base_widths=widths,
                layer_idx=layer_idx,
                grid=grid,
                device=device,
                train_loader=train_loader,
                test_loader=test_loader,
                seed=args.seed,
                epochs=args.epochs,
                base_lr=args.lr,
                momentum=args.momentum,
                wd=args.wd,
                warmup=args.warmup,
                target_acc=args.target_acc,
                lr_decay_on_miss=args.lr_decay_on_miss,
                logger=logger,
            )
            old = widths[layer_idx]
            widths[layer_idx] = best_w
            logger.info(f"[ROUND {r+1}] layer {layer_idx} : {old} -> {best_w}")
            history.append({"round": r + 1, "layer_idx": layer_idx, "old": old, "new": best_w, **meta})

    # final verification run on the found widths
    logger.info("==== FINAL VERIFY (train from scratch) ====")
    best_acc, first_hit, stable_hit, _ = train_until_stable(
        widths=widths,
        device=device,
        train_loader=train_loader,
        test_loader=test_loader,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        base_lr=args.lr,
        momentum=args.momentum,
        wd=args.wd,
        warmup=args.warmup,
        target_acc=args.target_acc,
        lr_decay_on_miss=args.lr_decay_on_miss,
        logger=logger,
    )

    # compute params
    model = SmallCNN(widths=widths, num_classes=10)
    params = count_params(model, trainable_only=True)

    elapsed = time.time() - t0
    summary = {
        "task": "cifar10",
        "method": "scan",
        "target_acc": args.target_acc,
        "seed": args.seed,
        "baseline_widths": base_widths,
        "widths_found": widths,
        "params_found": params,
        "params_found_str": format_num(params),
        "verify_best_acc": float(best_acc),
        "verify_first_hit_epoch": int(first_hit),
        "verify_stable_hit_epoch": int(stable_hit),
        "elapsed_sec": float(elapsed),
        "run_dir": run_dir,
    }

    logger.info(f"FOUND | widths={widths} | params={params} ({format_num(params)})")
    logger.info(f"VERIFY | best_acc={best_acc:.4f} | first_hit={first_hit} | stable_hit={stable_hit}")
    save_json(os.path.join(run_dir, "summary.json"), summary)
    save_json(os.path.join(run_dir, "scan_history.json"), history)


if __name__ == "__main__":
    main()
