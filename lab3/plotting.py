"""Рисунки зі збережених результатів і реальних зображень."""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".cache" / "matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from data import CLASSES, MEAN, STD


def save_figure(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def train_batch(images, labels, path: Path):
    pixels = (images[:16].cpu() * torch.tensor(STD)[None, :, None, None]
              + torch.tensor(MEAN)[None, :, None, None]).clamp(0, 1)
    fig, axes = plt.subplots(4, 4, figsize=(9, 9), layout="constrained")
    for index, axis in enumerate(axes.flat):
        axis.imshow(pixels[index].permute(1, 2, 0).numpy())
        axis.set_title(CLASSES[int(labels[index])], fontsize=10)
        axis.axis("off")
    save_figure(fig, path)


def training_curves(runs: list[dict], path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    colors = {"scratch": "#333333", "frozen": "#1779b5", "unfreeze": "#bb4c20"}
    styles = {1: "-", 2: "--", 3: ":"}
    for run in runs:
        label = f"{run['regime']}, seed={run['seed']}"
        for axis, key in zip(axes, ("train_loss", "validation_macro_f1")):
            axis.plot(range(1, 9), run["history"][key], label=label,
                      color=colors[run["regime"]], linestyle=styles[run["seed"]], marker=".")
    for axis, ylabel in zip(axes, ("Train loss", "Validation macro-F1")):
        axis.set(xlabel="Епоха", ylabel=ylabel, xticks=range(1, 9))
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    save_figure(fig, path)


def confusion_figure(matrix, path: Path):
    matrix = np.asarray(matrix)
    fig, axis = plt.subplots(figsize=(7, 6), layout="constrained")
    plot = axis.imshow(matrix, cmap="Blues", vmin=0)
    axis.set(xticks=range(6), yticks=range(6), xticklabels=CLASSES, yticklabels=CLASSES,
             xlabel="Передбачений клас", ylabel="Справжній клас")
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right")
    for i in range(6):
        for j in range(6):
            axis.text(j, i, str(matrix[i, j]), ha="center", va="center",
                      color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    fig.colorbar(plot, ax=axis, label="Кількість зображень")
    save_figure(fig, path)


def error_figure(errors, dataset, path: Path):
    if not errors:
        raise ValueError("Немає помилок для рисунка")
    fig, axes = plt.subplots(1, len(errors), figsize=(3.4 * len(errors), 4), squeeze=False,
                             layout="constrained")
    for axis, error in zip(axes.flat, errors):
        with Image.open(dataset.paths[error["index"]]) as image:
            axis.imshow(image.convert("RGB"))
        axis.set_title(f"{error['file']}\n{CLASSES[error['true']]} → {CLASSES[error['predicted']]}\n"
                       f"p = {error['probability']:.3f}; n = {error['pair_count']}", fontsize=10)
        axis.axis("off")
    save_figure(fig, path)
