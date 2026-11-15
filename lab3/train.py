"""Поділ, діагностика, сім запусків та вибір моделі лише за validation."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from checks import run_checks
from data import CLASSES, IntelDataset, create_split, make_loader, read_split, transform_metadata, validate_split
from metrics import select_run
from model import EPOCHS, RUNS, STEPS_PER_EPOCH, choose_device, configure_runtime, load_checkpoint, make_experiment, set_train_mode, validate_model
from utils import predict, provenance, sha256, synchronize, write_json
from metrics import macro_f1


def train_one(regime, seed, device, training, validation, output: Path, split_hash: str) -> dict:
    model, optimizer = make_experiment(regime, seed, device)
    parameters = validate_model(model, optimizer, regime)
    train_loader = make_loader(training, True)
    val_loader = make_loader(validation, False)
    if len(train_loader) != STEPS_PER_EPOCH:
        raise ValueError("На епоху має бути 38 навчальних пакетів")
    criterion = torch.nn.CrossEntropyLoss()
    run = {"schema_version": 1, "regime": regime, "seed": seed, "split_sha256": split_hash,
           "transforms": transform_metadata(),
           "model": {"architecture": "resnet18", "weights": None if regime == "scratch" else "IMAGENET1K_V1",
                     "classes": list(CLASSES), "img_size": 160, **parameters},
           "optimizer": {"name": "AdamW", "defaults": optimizer.defaults},
           "bn": {name: {"momentum": m.momentum, "eps": m.eps, "affine": m.affine,
                          "track_running_stats": m.track_running_stats}
                  for name, m in model.named_modules() if isinstance(m, torch.nn.BatchNorm2d)},
           "loaders": {"train": {"batch_size": 32, "shuffle": True, "drop_last": False, "num_workers": 0,
                                  "generator": None, "sampler": "RandomSampler (default)"},
                       "validation": {"batch_size": 64, "shuffle": False, "drop_last": False, "num_workers": 0,
                                       "generator": None, "sampler": "SequentialSampler (default)"}},
           "training": {"epochs": EPOCHS, "steps_per_epoch": STEPS_PER_EPOCH, "optimizer_steps": 0,
                        "loss": {"name": "CrossEntropyLoss", "reduction": criterion.reduction,
                                 "ignore_index": criterion.ignore_index, "label_smoothing": criterion.label_smoothing,
                                 "weight": None}, "dtype": "float32", "amp": False,
                        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
                        "scheduler": None, "gradient_clipping": None, "early_stopping": False,
                        "selection_epoch": 8},
           "provenance": provenance(device), "history": {"train_loss": [], "validation_macro_f1": [],
                                                           "steps": [], "last_batch_size": []},
           "timing_scope": "8 epochs: training + validation; excludes setup, diagnostics and saving"}
    synchronize(device)
    start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        set_train_mode(model, regime)
        weighted_loss, seen, steps = 0.0, 0, 0
        for images, labels in train_loader:
            optimizer.zero_grad()
            logits = model(images.to(device))
            loss = criterion(logits, labels.to(device))
            if not torch.isfinite(loss):
                raise ValueError(f"{regime}/{seed}: NaN/Inf train loss")
            loss.backward()
            optimizer.step()
            batch_size = len(labels)
            weighted_loss += float(loss.item()) * batch_size
            seen += batch_size
            steps += 1
        if seen != 1200 or steps != 38 or batch_size != 16:
            raise ValueError("Порушено бюджет навчальної епохи")
        val_logits, val_labels = predict(model, val_loader, device)
        score = macro_f1(val_labels, val_logits)
        run["history"]["train_loss"].append(weighted_loss / seen)
        run["history"]["validation_macro_f1"].append(score)
        run["history"]["steps"].append(steps)
        run["history"]["last_batch_size"].append(batch_size)
        run["training"]["optimizer_steps"] += steps
        print(f"{regime} seed={seed} epoch={epoch}/8 loss={weighted_loss / seen:.6f} val_F1={score:.6f}", flush=True)
    synchronize(device)
    run["training_seconds"] = time.perf_counter() - start
    if run["training"]["optimizer_steps"] != 304:
        raise ValueError("Запуск повинен містити рівно 304 кроки")
    directory = output / "runs" / f"{regime}_seed{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "val_logits.npy", val_logits, allow_pickle=False)
    run["validation"] = {"shape": list(val_logits.shape), "dtype": str(val_logits.dtype),
                         "files": [r["file"] for r in validation.rows],
                         "labels": val_labels.tolist(), "logits_sha256": sha256(directory / "val_logits.npy")}
    checkpoint = {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                  "regime": regime, "seed": seed, "classes": list(CLASSES), "img_size": 160}
    torch.save(checkpoint, directory / "checkpoint.pt")
    run["checkpoint_sha256"] = sha256(directory / "checkpoint.pt")
    write_json(directory / "run.json", run)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--checks-only", action="store_true", help="Лише попередні перевірки")
    parser.add_argument("--overwrite", action="store_true", help="Повторити сім запусків із заміною їхніх артефактів")
    args = parser.parse_args()
    configure_runtime()
    device = choose_device(args.device)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    existing = [output / "runs" / f"{r}_seed{s}" / "run.json" for r, s in RUNS]
    if any(p.exists() for p in existing) and not args.overwrite:
        raise ValueError("Результати вже існують. Для нового експерименту вкажіть --output-dir або --overwrite.")
    split_path = output / "split.csv"
    create_split(args.data_root, split_path)
    rows = read_split(split_path)
    split_report = validate_split(args.data_root, rows)
    split_hash = sha256(split_path)
    print(f"Поділ: 18/18 перевірок; SHA-256={split_hash}; device={device}", flush=True)
    training = IntelDataset(args.data_root, rows, "train")
    checks = run_checks(training, device, output, split_hash, split_report)
    if not checks["passed"]:
        raise ValueError("Попередні перевірки не пройдено")
    print("Параметри, L0, режими й дослід із BN перевірено.", flush=True)
    if args.checks_only:
        return
    validation = IntelDataset(args.data_root, rows, "validation")
    runs = [train_one(r, s, device, training, validation, output, split_hash) for r, s in RUNS]
    scores = {(r["regime"], r["seed"]): r["history"]["validation_macro_f1"][-1] for r in runs}
    selected = select_run(scores)
    source = output / "runs" / f"{selected[0]}_seed{selected[1]}" / "checkpoint.pt"
    destination = output / "lab3_model.pt"
    # Копія байтів прив'язує фінальні ваги до SHA-256 журналу вибраного запуску.
    destination.write_bytes(source.read_bytes())
    load_checkpoint(destination, selected)
    print(f"Вибрано {selected[0]}, seed={selected[1]}, validation macro-F1={scores[selected]:.9f}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        print(f"Помилка: {error}", file=sys.stderr)
        sys.exit(1)
