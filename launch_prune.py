import argparse
import os
import time
from copy import deepcopy
from typing import List, Tuple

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
    print_model_brief,
    save_json,
    seed_everything,
    set_lr,
    stable_target_controller,
    ensure_int_list,
    round_to_multiple,
)


def train_to_stable(
    model: nn.Module,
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
) -> Tuple[float, float, int, int]:
    """
    Train model (in-place) until stable target or max epochs.
    Returns: (final_acc, best_acc, first_hit_epoch(1-based or -1), stable_hit_epoch(1-based or -1))
    """
    seed_everything(seed)
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=momentum, weight_decay=wd, nesterov=True)
    criterion = nn.CrossEntropyLoss()

    best_acc = -1.0
    first_hit_epoch = None
    stable_streak = 0
    stable_hit_epoch = None

    for epoch in range(epochs):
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
        best_acc = max(best_acc, acc)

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

    final_acc = float(evaluate(model, test_loader, device=device)["acc"])
    return (
        final_acc,
        float(best_acc),
        -1 if first_hit_epoch is None else int(first_hit_epoch + 1),
        -1 if stable_hit_epoch is None else int(stable_hit_epoch + 1),
    )


def _select_topk_by_gamma(bn: nn.BatchNorm2d, k: int) -> torch.Tensor:
    """
    Returns indices of top-k channels by |gamma| (bn.weight).
    """
    g = bn.weight.detach().abs().float().cpu()
    k = max(1, min(int(k), int(g.numel())))
    _, idx = torch.topk(g, k=k, largest=True, sorted=True)
    return idx


@torch.no_grad()
def prune_model_by_widths(
    model: SmallCNN,
    new_widths: List[int],
) -> SmallCNN:
    """
    Create a new SmallCNN(new_widths), copy weights by selecting channels using BN gamma importance.

    Layer mapping:
      layer1: ConvBNReLU(3 -> c1)
      layer2[0]: ConvBNReLU(c1 -> c2)
      layer3[0]: ConvBNReLU(c2 -> c3)
      head Linear(c3 -> 10)
    """
    old = model
    old_w = old.widths
    assert len(old_w) == 3
    assert len(new_widths) == 3
    c1n, c2n, c3n = [int(x) for x in new_widths]

    new = SmallCNN(widths=[c1n, c2n, c3n], num_classes=10)

    # grab ConvBNReLU modules
    old_l1 = old.layer1
    old_l2 = old.layer2[0]
    old_l3 = old.layer3[0]

    new_l1 = new.layer1
    new_l2 = new.layer2[0]
    new_l3 = new.layer3[0]

    # select channels by gamma for each layer output
    idx1 = _select_topk_by_gamma(old_l1.bn, c1n)
    idx2 = _select_topk_by_gamma(old_l2.bn, c2n)
    idx3 = _select_topk_by_gamma(old_l3.bn, c3n)

    # layer1 conv: [c1, 3, k, k] -> select out idx1
    new_l1.conv.weight.copy_(old_l1.conv.weight[idx1, :, :, :])
    new_l1.bn.weight.copy_(old_l1.bn.weight[idx1])
    new_l1.bn.bias.copy_(old_l1.bn.bias[idx1])
    new_l1.bn.running_mean.copy_(old_l1.bn.running_mean[idx1])
    new_l1.bn.running_var.copy_(old_l1.bn.running_var[idx1])

    # layer2 conv: [c2, c1, k, k] -> select out idx2, in idx1
    new_l2.conv.weight.copy_(old_l2.conv.weight[idx2][:, idx1, :, :])
    new_l2.bn.weight.copy_(old_l2.bn.weight[idx2])
    new_l2.bn.bias.copy_(old_l2.bn.bias[idx2])
    new_l2.bn.running_mean.copy_(old_l2.bn.running_mean[idx2])
    new_l2.bn.running_var.copy_(old_l2.bn.running_var[idx2])

    # layer3 conv: [c3, c2, k, k] -> select out idx3, in idx2
    new_l3.conv.weight.copy_(old_l3.conv.weight[idx3][:, idx2, :, :])
    new_l3.bn.weight.copy_(old_l3.bn.weight[idx3])
    new_l3.bn.bias.copy_(old_l3.bn.bias[idx3])
    new_l3.bn.running_mean.copy_(old_l3.bn.running_mean[idx3])
    new_l3.bn.running_var.copy_(old_l3.bn.running_var[idx3])

    # head linear: [10, c3] -> select in idx3
    old_fc = old.head[2]
    new_fc = new.head[2]
    new_fc.weight.copy_(old_fc.weight[:, idx3])
    new_fc.bias.copy_(old_fc.bias)

    return new


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_root", type=str, default="runs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--data_root", type=str, default="./data_root")
    parser.add_argument("--num_workers", type=int, default=4)

    parser.add_argument("--baseline_widths", type=str, default="64,64,128")
    parser.add_argument("--wide_mult", type=float, default=2.0, help="initial wide model = baseline * wide_mult (rounded)")
    parser.add_argument("--min_w", type=int, default=8)
    parser.add_argument("--step", type=int, default=8)

    parser.add_argument("--train_epochs_wide", type=int, default=120)
    parser.add_argument("--finetune_epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=128)

    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--warmup", type=int, default=5)

    parser.add_argument("--target_acc", type=float, default=0.85)
    parser.add_argument("--lr_decay_on_miss", type=float, default=0.5)

    parser.add_argument("--shrink_ratio", type=float, default=0.85, help="each prune step multiplies widths by this ratio")
    parser.add_argument("--max_prune_steps", type=int, default=20)

    args = parser.parse_args()

    seed_everything(args.seed)

    run_dir = make_run_dir(args.run_root, "prune")
    logger = get_logger(run_dir)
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

    base = ensure_int_list(args.baseline_widths)
    wide = [max(args.min_w, round_to_multiple(int(w * args.wide_mult), args.step)) for w in base]

    logger.info("==== TRAIN WIDE MODEL ====")
    wide_model = SmallCNN(widths=wide, num_classes=10).to(device)
    print_model_brief(logger, wide_model, wide)

    t0 = time.time()
    wide_final_acc, wide_best_acc, wide_first_hit, wide_stable_hit = train_to_stable(
        model=wide_model,
        device=device,
        train_loader=train_loader,
        test_loader=test_loader,
        seed=args.seed,
        epochs=args.train_epochs_wide,
        base_lr=args.lr,
        momentum=args.momentum,
        wd=args.wd,
        warmup=args.warmup,
        target_acc=args.target_acc,
        lr_decay_on_miss=args.lr_decay_on_miss,
        logger=logger,
    )
    logger.info(
        f"WIDE DONE | final_acc={wide_final_acc:.4f} best_acc={wide_best_acc:.4f} "
        f"first_hit={wide_first_hit} stable_hit={wide_stable_hit}"
    )

    if wide_stable_hit == -1:
        logger.info("Wide model did not reach stable target. Stop.")
        summary = {
            "task": "cifar10",
            "method": "prune",
            "status": "wide_failed",
            "baseline_widths": base,
            "wide_widths": wide,
            "wide_final_acc": wide_final_acc,
            "wide_best_acc": wide_best_acc,
            "run_dir": run_dir,
        }
        save_json(os.path.join(run_dir, "summary.json"), summary)
        return

    logger.info("==== PRUNE LOOP ====")
    best_ok_widths = wide[:]
    best_ok_params = count_params(SmallCNN(widths=best_ok_widths, num_classes=10), trainable_only=True)
    best_ok_acc = wide_final_acc

    prune_history = []
    current_model = wide_model.cpu()  # pruning/copy on CPU then move to device
    current_widths = wide[:]

    for step_i in range(args.max_prune_steps):
        proposal = [max(args.min_w, round_to_multiple(int(w * args.shrink_ratio), args.step)) for w in current_widths]
        # avoid no-op
        if proposal == current_widths:
            break

        logger.info(f"[PRUNE] step={step_i+1} propose widths {current_widths} -> {proposal}")

        # prune + copy
        pruned = prune_model_by_widths(current_model, proposal)
        pruned = pruned.to(device)

        # finetune to stable
        fin_final_acc, fin_best_acc, fin_first_hit, fin_stable_hit = train_to_stable(
            model=pruned,
            device=device,
            train_loader=train_loader,
            test_loader=test_loader,
            seed=args.seed,
            epochs=args.finetune_epochs,
            base_lr=max(args.lr * 0.2, 0.001),  # finetune smaller lr by default
            momentum=args.momentum,
            wd=args.wd,
            warmup=0,
            target_acc=args.target_acc,
            lr_decay_on_miss=args.lr_decay_on_miss,
            logger=logger,
        )

        params_prop = count_params(SmallCNN(widths=proposal, num_classes=10), trainable_only=True)
        ok = (fin_stable_hit != -1)

        prune_history.append(
            {
                "step": step_i + 1,
                "from_widths": current_widths,
                "to_widths": proposal,
                "params": params_prop,
                "params_str": format_num(params_prop),
                "final_acc": fin_final_acc,
                "best_acc": fin_best_acc,
                "first_hit_epoch": fin_first_hit,
                "stable_hit_epoch": fin_stable_hit,
                "ok": bool(ok),
            }
        )

        logger.info(
            f"[PRUNE] widths={proposal} params={params_prop}({format_num(params_prop)}) "
            f"final_acc={fin_final_acc:.4f} stable_hit={fin_stable_hit} ok={ok}"
        )

        if ok:
            # accept and continue pruning
            best_ok_widths = proposal[:]
            best_ok_params = params_prop
            best_ok_acc = fin_final_acc
            current_widths = proposal[:]
            current_model = pruned.detach().cpu()
        else:
            # stop at first failure (greedy)
            logger.info("[PRUNE] Stop: proposal failed to reach stable target.")
            break

    elapsed = time.time() - t0
    summary = {
        "task": "cifar10",
        "method": "prune",
        "target_acc": args.target_acc,
        "seed": args.seed,
        "baseline_widths": base,
        "wide_widths": wide,
        "wide_final_acc": float(wide_final_acc),
        "wide_best_acc": float(wide_best_acc),
        "wide_first_hit_epoch": int(wide_first_hit),
        "wide_stable_hit_epoch": int(wide_stable_hit),
        "best_ok_widths": best_ok_widths,
        "best_ok_params": best_ok_params,
        "best_ok_params_str": format_num(best_ok_params),
        "best_ok_acc": float(best_ok_acc),
        "elapsed_sec": float(elapsed),
        "run_dir": run_dir,
    }

    logger.info(f"BEST_OK | widths={best_ok_widths} | params={best_ok_params} ({format_num(best_ok_params)}) | acc={best_ok_acc:.4f}")
    save_json(os.path.join(run_dir, "summary.json"), summary)
    save_json(os.path.join(run_dir, "prune_history.json"), prune_history)


if __name__ == "__main__":
    main()
