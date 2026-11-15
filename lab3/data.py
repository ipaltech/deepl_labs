"""Фіксований поділ Intel Image Classification та завантаження за CSV."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CLASSES = ("buildings", "forest", "glacier", "mountain", "sea", "street")
PARTS = ("train", "validation", "test")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMG_SIZE = 160
CONTROL = (
    ((200, 1996761), (218, 4837323), (219, 4837559)),
    ((200, 2032625), (237, 5276962), (237, 5291326)),
    ((200, 2183923), (276, 6135652), (277, 6157250)),
    ((200, 1950345), (262, 5789535), (263, 5849765)),
    ((200, 1987613), (255, 5655068), (255, 5668011)),
    ((200, 1841817), (250, 5541845), (251, 5547533)),
)


def source_dir(root: Path, source: str) -> Path:
    candidates = [root / source / source, root / source]
    found = [p for p in candidates if all((p / c).is_dir() for c in CLASSES)]
    if len(found) != 1:
        raise ValueError(f"Неоднозначна або відсутня тека {source} у {root}")
    return found[0]


def inventory(root: Path) -> dict:
    result = {}
    all_names = []
    for source, expected in (("seg_train", 14034), ("seg_test", 3000)):
        directory = source_dir(root, source)
        actual_classes = sorted(p.name for p in directory.iterdir() if p.is_dir())
        if actual_classes != list(CLASSES):
            raise ValueError(f"Некоректні класи у {directory}: {actual_classes}")
        result[source] = {}
        for label in CLASSES:
            names = sorted(p.name for p in (directory / label).glob("*.jpg"))
            if any(not Path(n).stem.isdecimal() for n in names):
                raise ValueError(f"Нечислові назви зображень у {source}/{label}")
            result[source][label] = names
            all_names.extend(names)
        total = sum(map(len, result[source].values()))
        if total != expected:
            raise ValueError(f"{source}: {total} файлів замість {expected}")
    if len(set(all_names)) != len(all_names):
        raise ValueError("Імена файлів датасету не унікальні")
    return result


def create_split(root: Path, path: Path) -> None:
    """Створює CSV лише за відсутності; наявний файл ніколи не переписує."""
    if path.exists():
        return
    files = inventory(root)
    rows = []
    rng = np.random.default_rng(0)
    for label in CLASSES:
        names = files["seg_train"][label]
        idx = np.arange(len(names))
        rng.shuffle(idx)
        rows.extend((names[i], label, "train") for i in idx[:200])
    rng = np.random.default_rng(0)
    for label in CLASSES:
        names = files["seg_test"][label]
        idx = np.arange(len(names))
        rng.shuffle(idx)
        cut = len(names) // 2
        rows.extend((names[i], label, "validation") for i in idx[:cut])
        rows.extend((names[i], label, "test") for i in idx[cut:])
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("file", "label", "part"))
        writer.writerows(rows)


def read_split(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["file", "label", "part"]:
            raise ValueError(f"{path}: стовпці CSV; очікуване: ['file', 'label', 'part']; "
                             f"фактичне: {reader.fieldnames}")
        rows = list(reader)
    for row in rows:
        if (set(row) != {"file", "label", "part"}
                or row["label"] not in CLASSES or row["part"] not in PARTS
                or not row["file"] or Path(row["file"]).name != row["file"]
                or "/" in row["file"] or "\\" in row["file"]
                or Path(row["file"]).suffix != ".jpg"
                or not Path(row["file"]).stem.isdecimal()):
            raise ValueError(f"{path}: рядок CSV; очікуване: числове ім'я .jpg без шляху, "
                             f"label із {CLASSES}, part із {PARTS}; фактичне: {row}")
    return rows


def image_path(root: Path, row: dict) -> Path:
    source = "seg_train" if row["part"] == "train" else "seg_test"
    return source_dir(root, source) / row["label"] / row["file"]


def validate_split(root: Path, rows: list[dict]) -> dict:
    inventory(root)
    counts = Counter(row["file"] for row in rows)
    if any(n != 1 for n in counts.values()):
        raise ValueError("split.csv: повтори або перетини частин; очікуване: кожне ім'я один раз; "
                         f"фактичне: {[(name, n) for name, n in counts.items() if n != 1]}")
    result = {"cells": {}, "totals": {}, "disjoint": True, "all_files_exist": True}
    for k, label in enumerate(CLASSES):
        result["cells"][label] = {}
        for p, part in enumerate(PARTS):
            subset = [r for r in rows if r["label"] == label and r["part"] == part]
            actual = (len(subset), sum(int(Path(r["file"]).stem) for r in subset))
            if actual != CONTROL[k][p]:
                raise ValueError(f"Поділ {label}/{part}, кількість і сума; "
                                 f"очікуване: {CONTROL[k][p]}; фактичне: {actual}")
            result["cells"][label][part] = {"count": actual[0], "sum": actual[1], "passed": True}
    for part, expected in zip(PARTS, (1200, 1498, 1502)):
        subset = [r for r in rows if r["part"] == part]
        if len(subset) != expected:
            raise ValueError(f"Розмір {part}; очікуване: {expected}; фактичне: {len(subset)}")
        result["totals"][part] = {"count": len(subset), "sum": sum(int(Path(r["file"]).stem) for r in subset)}
    for row in rows:
        path = image_path(root, row)
        if not path.is_file():
            raise FileNotFoundError(f"Не знайдено зображення: {path}")
    return result


def make_transform(training: bool):
    ops = ([transforms.RandomResizedCrop(160, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip()] if training else [transforms.Resize((160, 160))])
    return transforms.Compose(ops + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def transform_metadata() -> dict:
    result = {}
    for name, training in (("train", True), ("validation_test", False)):
        result[name] = []
        for op in make_transform(training).transforms:
            params = {}
            for key in ("size", "scale", "ratio", "interpolation", "antialias", "p", "max_size", "mean", "std", "inplace"):
                if hasattr(op, key):
                    value = getattr(op, key)
                    params[key] = value.value if hasattr(value, "value") else value
            result[name].append({"name": type(op).__name__, "parameters": params})
    return result


class IntelDataset(Dataset):
    def __init__(self, root: Path, rows: list[dict], part: str):
        if part not in PARTS:
            raise ValueError(f"Невідома частина: {part}")
        self.rows = [r for r in rows if r["part"] == part]
        self.paths = [image_path(root, r) for r in self.rows]
        self.labels = np.array([CLASSES.index(r["label"]) for r in self.rows], dtype=np.int64)
        self.transform = make_transform(part == "train")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, int(self.labels[index])


def make_loader(dataset: IntelDataset, training: bool) -> DataLoader:
    return DataLoader(dataset, batch_size=32 if training else 64,
                      shuffle=training, drop_last=False, num_workers=0)
