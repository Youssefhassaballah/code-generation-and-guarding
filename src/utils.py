"""Small reusable helpers."""
import gc
import json
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch


def get_logger(name: str = "sft") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def check_gpu(require: bool = True) -> bool:
    if not torch.cuda.is_available():
        if require:
            raise RuntimeError("No GPU found. In Colab: Runtime > Change runtime type > T4 GPU.")
        return False
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} | {props.total_memory / 1024**3:.1f} GB | "
          f"torch {torch.__version__} | CUDA {torch.version.cuda}")
    return True


def print_gpu_memory(tag: str = "") -> None:
    if not torch.cuda.is_available():
        print("GPU memory: no GPU available")
        return
    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f"GPU memory {tag}: allocated {allocated:.2f} GB | reserved {reserved:.2f} GB | peak {peak:.2f} GB")


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def create_output_dirs(config) -> None:
    for path in (config.checkpoint_dir, config.final_model_dir, config.evaluation_dir):
        Path(path).mkdir(parents=True, exist_ok=True)


def save_json(data, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


def save_config(config, filename: str = "run_config.json") -> None:
    save_json(config.to_dict(), Path(config.output_dir) / filename)
