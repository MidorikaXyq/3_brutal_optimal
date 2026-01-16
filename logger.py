import logging
import os
import sys
from datetime import datetime


def make_run_dir(root: str, name: str) -> str:
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(root, f"{name}_{ts}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def get_logger(run_dir: str, filename: str = "run.log") -> logging.Logger:
    os.makedirs(run_dir, exist_ok=True)
    logger = logging.getLogger(run_dir)  # unique per run
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(os.path.join(run_dir, filename), mode="w", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger
