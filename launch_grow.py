import argparse
import os
import time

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
    model_arch_str,
    print_model_brief,
    save_json,
    seed_everything,
    set_lr,
    stable_target_controller,
    ensure_int_list,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_root", type=str, default="runs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--data_root", type=str, default="./data_root")
    parser.add_argument("--num_workers", type=int, default=4)

    parser.add_argument("--widths", type=str, default="64,64,128")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=128)

    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--warmup", type=int, default=5)

    parser.add_argument("--target_acc", type=float, default=0.85)
    parser.add_argument("--lr_decay_on_miss", type=float, default=0.5)

    args = parser.parse_args()

    seed_everything(args.seed)

    run_dir = make_run_dir(args.run_root, "grow_baseline")
    logger = get_logger(run_dir)
    logger.info(f"Run dir: {run_dir}")
    logger.info(f"Args: {vars(args)}")

    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    logger.info(f"Device: {device}")

    widths = ensure_int_list(args.widths)
    model = SmallCNN(widths=widths, num_classes=10).to(device)
    print_model_brief(logger, model, widths)

    train_loader, test_loader = build_cifar10_loaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.startswith("cuda"),
        data_root=args.data_root,
    )

    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.wd,
        nesterov=True,
    )
    criterion = nn.CrossEntropyLoss()

    best_acc = -1.0
    best_epoch = -1

    first_hit_epoch = None
    stable_streak = 0

    t_start = time.time()

    # ---- NOTE: future growth/monitor should be inserted here ----
    # e.g., before each epoch or after each eval:
    #   - inspect utilization stats
    #   - decide expansion
    #   - update model/optimizer accordingly

    for epoch in range(args.epochs):
        # cosine LR during "pre-hit" phase; after first-hit we do not override LR automatically
        if first_hit_epoch is None:
            lr_epoch = cosine_lr_epoch(args.lr, epoch, args.epochs, warmup_epochs=args.warmup)
            set_lr(optimizer, lr_epoch)

        model.train()
        total = 0
        correct = 0
        loss_sum = 0.0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            loss_sum += float(loss.item()) * y.size(0)
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += int(y.numel())

        train_loss = loss_sum / max(1, total)
        train_acc = correct / max(1, total)

        test_stats = evaluate(model, test_loader, device=device)

        lr_now = get_lr(optimizer)
        logger.info(
            f"Epoch {epoch+1:03d}/{args.epochs} | lr={lr_now:.5f} | "
            f"train loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"test loss={test_stats['loss']:.4f} acc={test_stats['acc']:.4f}"
        )

        # track best
        if test_stats["acc"] > best_acc:
            best_acc = float(test_stats["acc"])
            best_epoch = epoch
            torch.save({"epoch": epoch, "state_dict": model.state_dict(), "widths": widths}, os.path.join(run_dir, "best.pt"))

        # stable target logic
        stable_streak, first_hit_epoch, should_stop = stable_target_controller(
            acc=float(test_stats["acc"]),
            target_acc=args.target_acc,
            streak=stable_streak,
            first_hit_epoch=first_hit_epoch,
            epoch=epoch,
            optimizer=optimizer,
            lr_decay=args.lr_decay_on_miss,
        )

        if first_hit_epoch is not None:
            logger.info(f"Target phase: first_hit_epoch={first_hit_epoch+1} | streak={stable_streak}/5")

        if should_stop:
            logger.info("Early exit: target achieved stably for 5 consecutive epochs.")
            break

        # checkpoint every epoch
        torch.save({"epoch": epoch, "state_dict": model.state_dict(), "widths": widths}, os.path.join(run_dir, "last.pt"))

    # final eval
    final_stats = evaluate(model, test_loader, device=device)
    params = count_params(model, trainable_only=True)
    elapsed = time.time() - t_start

    summary = {
        "task": "cifar10",
        "method": "grow_baseline_placeholder",
        "target_acc": args.target_acc,
        "seed": args.seed,
        "widths_final": widths,
        "params_final": params,
        "params_final_str": format_num(params),
        "first_hit_epoch": None if first_hit_epoch is None else int(first_hit_epoch + 1),
        "best_epoch": int(best_epoch + 1),
        "best_acc": float(best_acc),
        "final_acc": float(final_stats["acc"]),
        "elapsed_sec": float(elapsed),
        "run_dir": run_dir,
    }

    logger.info(f"FINAL | acc={summary['final_acc']:.4f} | best={summary['best_acc']:.4f} @epoch {summary['best_epoch']}")
    logger.info(f"FINAL | widths={widths} | params={params} ({format_num(params)})")
    save_json(os.path.join(run_dir, "summary.json"), summary)


if __name__ == "__main__":
    main()
