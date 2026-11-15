"""Діагностика до семи основних запусків, без validation і test."""

import copy
import math
from itertools import islice
from pathlib import Path

import torch

from data import make_loader, transform_metadata
from model import MODULES, REGIMES, make_experiment, set_train_mode, validate_model
from plotting import train_batch
from utils import write_json


def state_changes(model, before: dict) -> dict:
    after = model.state_dict()
    parameter_names = set(dict(model.named_parameters()))
    result = {}
    for module in MODULES:
        names = [n for n in after if n.startswith(module + ".")]
        parameters = [n for n in names if n in parameter_names]
        statistics = [n for n in names if n.endswith(("running_mean", "running_var"))]
        counters = [n for n in names if n.endswith("num_batches_tracked")]
        changed = lambda keys: any(not torch.equal(before[n], after[n]) for n in keys)
        result[module] = {"parameters_changed": changed(parameters),
                          "bn_statistics_changed": changed(statistics) if statistics else None,
                          "bn_counters_changed": changed(counters) if counters else None}
    return result


def five_steps(dataset, regime: str, device, wrong_bn: bool = False) -> dict:
    model, optimizer = make_experiment(regime, 1, device)
    before = copy.deepcopy(model.state_dict())
    if wrong_bn:
        model.train()
    else:
        set_train_mode(model, regime)
    losses = []
    for images, labels in islice(make_loader(dataset, True), 5):
        optimizer.zero_grad()
        loss = torch.nn.CrossEntropyLoss()(model(images.to(device)), labels.to(device))
        if not torch.isfinite(loss):
            raise ValueError("Нескінченна діагностична втрата")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    if len(losses) != 5:
        raise ValueError("Діагностична перевірка потребує п'ять пакетів")
    changes = state_changes(model, before)
    for module, change in changes.items():
        expected_parameter = module == "fc" or (regime == "unfreeze" and module == "layer4")
        expected_bn = wrong_bn or (regime == "unfreeze" and module == "layer4")
        passed = (change["parameters_changed"] == expected_parameter
                  and (change["bn_statistics_changed"] is None or change["bn_statistics_changed"] == expected_bn)
                  and (change["bn_counters_changed"] is None or change["bn_counters_changed"] == expected_bn))
        change["passed"] = passed
        if not passed:
            raise ValueError(f"Порушення режиму {regime}, wrong_bn={wrong_bn}, {module}: {change}")
    result = {"seed": 1, "steps": 5, "changes": changes, "losses": losses}
    if wrong_bn:
        after = model.state_dict()
        result["max_abs_changes"] = {key: float((after[key] - before[key]).abs().max().item())
                                     for key in ("layer1.0.bn1.running_mean", "layer1.0.bn1.running_var")}
    return result


def run_checks(dataset, device, output: Path, split_hash: str, split_report: dict) -> dict:
    result = {"split_sha256": split_hash, "split": split_report, "L0": {},
              "parameters": {}, "diagnostics": {}, "transforms": transform_metadata()}
    for regime in REGIMES:
        model, optimizer = make_experiment(regime, 1, device)
        result["parameters"][regime] = validate_model(model, optimizer, regime)
        if regime in ("scratch", "frozen"):
            set_train_mode(model, regime)
            images, labels = next(iter(make_loader(dataset, True)))
            if images.shape != (32, 3, 160, 160) or images.dtype != torch.float32:
                raise ValueError("Неправильна форма/точність навчального пакета")
            with torch.no_grad():
                loss = torch.nn.CrossEntropyLoss()(model(images.to(device)), labels.to(device))
            value = float(loss.item())
            if not math.isfinite(value):
                raise ValueError(f"Нескінченна L0 для {regime}")
            result["L0"][regime] = {"value": value, "ln6": math.log(6), "difference": value - math.log(6)}
            if regime == "scratch":
                train_batch(images, labels, output / "figures" / "train_batch.png")
        del model, optimizer
    for regime in ("frozen", "unfreeze"):
        result["diagnostics"][regime] = five_steps(dataset, regime, device)
    # Прогноз записано на диск до запуску навмисно неправильного режиму.
    result["bn_error_prediction"] = {
        "backbone_parameters_change": False, "bn_buffers_may_change": True,
        "train_loss_is_sufficient_check": False,
        "text": "Параметри кістяка незмінні; BN-буфери можуть змінитися; train loss не виявляє надійно цю помилку.",
    }
    path = output / "checks.json"
    write_json(path, result)
    result["diagnostics"]["frozen_wrong_bn"] = five_steps(dataset, "frozen", device, wrong_bn=True)
    result["passed"] = True
    write_json(path, result)
    return result
