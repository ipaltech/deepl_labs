"""Збереження артефактів, походження результатів і спільний inference."""

import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def provenance(device: torch.device) -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=Path(__file__).parent,
                              capture_output=True, text=True, check=False)
    try:
        commit = git("rev-parse", "HEAD")
        status = git("status", "--porcelain")
        git_info = {"commit": commit.stdout.strip() if commit.returncode == 0 else None,
                    "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
                    "available": status.returncode == 0}
    except FileNotFoundError:
        git_info = {"commit": None, "dirty": None, "available": False}
    return {"git": git_info, "versions": {"python": platform.python_version(),
             **{name: version(name) for name in ("torch", "torchvision", "numpy", "scikit-learn", "matplotlib", "pillow")}},
            "device": {"type": device.type, "name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)},
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "platform": platform.platform(), "threads": torch.get_num_threads(),
            "source_sha256": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}}


def synchronize(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def predict(model, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, labels = [], []
    with torch.no_grad():
        for images, target in loader:
            logits.append(model(images.to(device)).cpu().numpy())
            labels.append(target.numpy())
    result, truth = np.concatenate(logits), np.concatenate(labels)
    if result.shape != (len(loader.dataset), 6) or result.dtype != np.float32 or not np.isfinite(result).all():
        raise ValueError("Неправильна форма/точність або NaN/Inf у логітах")
    if not np.array_equal(truth, loader.dataset.labels):
        raise ValueError("Порядок прогнозів не відповідає split.csv")
    return result, truth
