"""Контроль поділу ЛР3 та спільна підготовка зображень."""

import csv
import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image
from torchvision import transforms

CLASSES = ("buildings", "forest", "glacier", "mountain", "sea", "street")
IMG_SIZE = 160
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
BATCH_SIZE = 64
SPLIT_CONTROL = {"train": (1200, 11993084), "test": (1502, 33351444)}
CALIBRATION_COUNTS = dict(zip(CLASSES, (40, 35, 36, 33, 29, 27)))


class ImageRow(NamedTuple):
    path: Path
    label: str


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image_totals(rows):
    return len(rows), sum(int(row.path.stem) for row in rows)


def validate_split(split_path, data_root):
    data_root = data_root.resolve(strict=True)
    parts = {"train": [], "test": []}
    seen_names = set()
    with split_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["file", "label", "part"]:
            raise ValueError("Очікувані стовпці split.csv — file, label, part.")
        for row in reader:
            filename, label, part = (row[key] for key in reader.fieldnames)
            if (None in row or not filename or not re.fullmatch(r"[0-9]+\.jpg", filename)
                    or label not in CLASSES or part not in ("train", "validation", "test")):
                raise ValueError(f"Некоректний рядок {reader.line_num} у split.csv — {row}")
            if part == "validation":
                continue
            if filename in seen_names:
                raise ValueError(f"Повтор імені в train/test — {filename}")
            seen_names.add(filename)
            source = f"seg_{part}"
            parts[part].append(ImageRow(data_root / source / source / label / filename, label))

    totals = {}
    for part, rows in parts.items():
        count, name_sum = image_totals(rows)
        if (count, name_sum) != SPLIT_CONTROL[part]:
            raise ValueError(f"Контроль {part} — отримано {(count, name_sum)}, "
                             f"очікується {SPLIT_CONTROL[part]}.")
        totals[part] = {"count": count, "filename_sum": name_sum}

    # Перевірка вмісту виявляє перетин навіть для перейменованих зображень.
    train_hashes = {}
    for part, rows in parts.items():
        for row in rows:
            if not row.path.is_file() or not row.path.resolve().is_relative_to(data_root):
                raise ValueError(f"Файл відсутній або лежить поза датасетом — {row.path}")
            digest = sha256(row.path)
            if part == "train":
                train_hashes[digest] = row.path
            elif digest in train_hashes:
                raise ValueError(f"Однаковий вміст у train і test — {train_hashes[digest]}, {row.path}")

    return parts, {
        **totals,
        "all_files_exist": True,
        "unique_filenames": True,
        "disjoint_by_sha256": True,
        "test_order": "split.csv",
    }


def calibration_subset(train_rows):
    sorted_rows = sorted(train_rows, key=lambda row: row.path.name)
    indices = np.random.default_rng(0).permutation(1200)[:200]
    rows = [sorted_rows[index] for index in indices]
    count, name_sum = image_totals(rows)
    class_counts = dict(Counter(row.label for row in rows))
    if (count, name_sum) != (200, 1921470) or class_counts != CALIBRATION_COUNTS:
        raise ValueError(f"Контроль калібрування — отримано {count}, {name_sum}, {class_counts}. "
                         f"Очікується 200, 1921470, {CALIBRATION_COUNTS}.")
    return rows, {
        "part": "train",
        "seed": 0,
        "count": count,
        "filename_sum": name_sum,
        "by_class": {label: class_counts[label] for label in CLASSES},
        "filenames": [row.path.name for row in rows],
    }


def make_transform(img_size):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def image_array(path, transform):
    with Image.open(path) as image:
        return transform(image.convert("RGB")).numpy()


def test_batches(rows, transform):
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start:start + BATCH_SIZE]
        images = np.stack([image_array(row.path, transform) for row in batch])
        labels = np.array([CLASSES.index(row.label) for row in batch], dtype=np.int64)
        yield images, labels
