"""Аудит семи запусків, перевірка вибору, один прохід test на CPU та звіт."""

import argparse
import math
import pickle
import reprlib
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix
from torchvision.models import resnet18

from data import CLASSES, IntelDataset, make_loader, read_split, transform_metadata, validate_split
from metrics import effects, macro_f1, select_run, typical_errors
from model import RUNS, TRAINABLE, configure_runtime, load_checkpoint
from plotting import confusion_figure, error_figure, training_curves
from utils import predict, read_json, sha256, write_json


_UNAVAILABLE = object()
_VALUE_REPR = reprlib.Repr()
_VALUE_REPR.maxstring = 120
_VALUE_REPR.maxlist = 8


def comparison_details(expected, actual, field=""):
    """Знаходить першу розбіжність для повідомлення, не визначає результат перевірки."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in expected:
            name = f"{field}.{key}" if field else str(key)
            if key not in actual:
                return f"поле: {name}; очікуване: {expected[key]!r}; фактичне: відсутнє"
            if expected[key] != actual[key]:
                return comparison_details(expected[key], actual[key], name)
        extra = actual.keys() - expected.keys()
        if extra:
            return f"поле: {field}; очікувані ключі: {list(expected)!r}; фактичні: {list(actual)!r}"
    if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        if len(expected) != len(actual):
            return f"поле: {field}; очікувана довжина: {len(expected)}; фактична: {len(actual)}"
        for i, (left, right) in enumerate(zip(expected, actual)):
            if left != right:
                return comparison_details(left, right, f"{field}[{i}]")
    prefix = f"поле: {field}; " if field else ""
    return f"{prefix}очікуване: {_VALUE_REPR.repr(expected)}; фактичне: {_VALUE_REPR.repr(actual)}"


class AuditError(ValueError):
    """Помилка аудиту з контекстом артефакту та перевірки."""


class AuditReport:
    def __init__(self, verbose=False):
        self.verbose = verbose
        self.path = None
        self.results = {}

    @contextmanager
    def artifact(self, path, check):
        previous = self.path
        self.path = path
        try:
            yield
        except AuditError:
            raise
        except (ValueError, OSError, RuntimeError, KeyError, TypeError, IndexError,
                EOFError, pickle.UnpicklingError) as error:
            detail = (f"очікуване: поле {error.args[0]!r}; фактичне: відсутнє"
                      if isinstance(error, KeyError) else str(error))
            raise AuditError(f"{path}: перевірка «{check}»; {detail}") from error
        finally:
            self.path = previous

    def detail(self, message):
        if self.verbose:
            print(f"  {self.path}: {message}", flush=True)

    def check(self, condition, name, *, expected=_UNAVAILABLE, actual=_UNAVAILABLE, detail=""):
        if condition and not self.verbose:
            return
        values = ""
        if expected is not _UNAVAILABLE and actual is not _UNAVAILABLE:
            values = (f"значення: {_VALUE_REPR.repr(actual)}" if condition
                      else comparison_details(expected, actual))
        suffix = "; ".join(part for part in (values, detail) if part)
        if not condition:
            raise AuditError(f"{self.path}: перевірка «{name}» не пройдена"
                             + (f"; {suffix}" if suffix else ""))
        self.detail(f"пройдено: {name}" + (f"; {suffix}" if suffix else ""))

    def print_summary(self, runs, scores, selected, checkpoint):
        print("Аудит пройдено.")
        print("Перевірки:")
        for name in ("split.csv", "SHA-256", "Журнали", "Епохи", "Validation-логіти",
                     "Перерахунок macro-F1", "Вибір моделі", "Checkpoint"):
            print(f"  {name}: пройдено; {self.results[name]}")
        epochs = sorted({run["training"]["selection_epoch"] for run in runs})
        print(f"\nЗапуски: validation macro-F1 після епохи {', '.join(map(str, epochs))}")
        print(f"{'Режим':<10} {'Seed':>4} {'Macro-F1':>12}")
        for run in runs:
            key = (run["regime"], run["seed"])
            print(f"{key[0]:<10} {key[1]:>4} {scores[key]:>12.9f}")
        summary = effects(scores)
        print("\nСередній validation macro-F1:")
        for regime, value in (("scratch", summary["F_scratch_1"]),
                              ("frozen", summary["mean_frozen"]),
                              ("unfreeze", summary["mean_unfreeze"])):
            print(f"  {regime:<10} {value:.9f}")
        print(f"Обрано: {selected[0]}, seed={selected[1]}, validation macro-F1={scores[selected]:.9f}")
        print(f"Checkpoint: {checkpoint}", flush=True)


def require(condition, message: str):
    if not condition:
        raise ValueError(message)


def canonical(value):
    import json
    return json.loads(json.dumps(value))


def validate_run_config(run: dict, regime: str, seed: int, audit=None):
    audit = audit or AuditReport()
    require = audit.check
    require(run["schema_version"] == 1 and (run["regime"], run["seed"]) == (regime, seed),
            "Версія та ідентифікація журналу", expected=(1, regime, seed),
            actual=(run["schema_version"], run["regime"], run["seed"]))
    transforms = canonical(transform_metadata())
    require(run["transforms"] == transforms, "Трансформації", expected=transforms, actual=run["transforms"])
    config = run["model"]
    require(config["architecture"] == "resnet18" and config["classes"] == list(CLASSES)
            and config["img_size"] == 160 and config["total_parameters"] == 11179590
            and config["trainable_parameters"] == TRAINABLE[regime]
            and config["weights"] == (None if regime == "scratch" else "IMAGENET1K_V1")
            and config["module_modes_passed"] is True, "Конфігурація моделі",
            expected={"architecture": "resnet18", "classes": list(CLASSES), "img_size": 160,
                      "total_parameters": 11179590, "trainable_parameters": TRAINABLE[regime],
                      "weights": None if regime == "scratch" else "IMAGENET1K_V1", "module_modes_passed": True},
            actual={k: config[k] for k in ("architecture", "classes", "img_size", "total_parameters",
                                         "trainable_parameters", "weights", "module_modes_passed")})
    reference = resnet18(weights=None)
    reference.fc = torch.nn.Linear(512, 6)
    names = dict(reference.named_parameters())
    expected_groups = [list(names)] if regime == "scratch" else [[n for n in names if n.startswith("fc.")]]
    if regime == "unfreeze":
        expected_groups.append([n for n in names if n.startswith("layer4.")])
    default_optimizer = torch.optim.AdamW(reference.parameters(), weight_decay=1e-4)
    optimizer = canonical({"name": "AdamW", "defaults": default_optimizer.defaults})
    require(run["optimizer"] == optimizer, "Параметри AdamW", expected=optimizer, actual=run["optimizer"])
    groups = config["optimizer_groups"]
    require(len(groups) == len(expected_groups), "Кількість груп AdamW",
            expected=len(expected_groups), actual=len(groups))
    for i, (group, expected_names) in enumerate(zip(groups, expected_groups)):
        options = dict(default_optimizer.param_groups[0])
        options.pop("params")
        options["lr"] = 3e-3 if i == 0 else 3e-4
        require(group["parameters"] == expected_names
                and group["numel"] == sum(names[n].numel() for n in expected_names)
                and group["options"] == canonical(options), f"Склад і параметри групи AdamW {i}",
                expected={"parameters": expected_names, "numel": sum(names[n].numel() for n in expected_names),
                          "options": canonical(options)},
                actual={k: group[k] for k in ("parameters", "numel", "options")})
    expected_bn = {name: {"momentum": m.momentum, "eps": m.eps, "affine": m.affine,
                          "track_running_stats": m.track_running_stats}
                   for name, m in reference.named_modules() if isinstance(m, torch.nn.BatchNorm2d)}
    require(run["bn"] == expected_bn, "Конфігурація BN", expected=expected_bn, actual=run["bn"])
    for part, batch_size, shuffle, sampler in (("train", 32, True, "RandomSampler (default)"),
                                               ("validation", 64, False, "SequentialSampler (default)")):
        loader = {"batch_size": batch_size, "shuffle": shuffle, "drop_last": False,
                  "num_workers": 0, "generator": None, "sampler": sampler}
        require(run["loaders"][part] == loader, f"Параметри DataLoader {part}",
                expected=loader, actual=run["loaders"][part])
    training = {
        "epochs": 8, "steps_per_epoch": 38, "optimizer_steps": 304,
        "loss": {"name": "CrossEntropyLoss", "reduction": "mean", "ignore_index": -100,
                 "label_smoothing": 0.0, "weight": None}, "dtype": "float32", "amp": False,
        "tf32_matmul": False, "tf32_cudnn": False, "scheduler": None, "gradient_clipping": None,
        "early_stopping": False, "selection_epoch": 8}
    require(run["training"] == training, "Протокол навчання", expected=training, actual=run["training"])
    history = run["history"]
    require(history["steps"] == [38] * 8 and history["last_batch_size"] == [16] * 8, "Бюджет навчання",
            expected={"steps": [38] * 8, "last_batch_size": [16] * 8},
            actual={k: history[k] for k in ("steps", "last_batch_size")})
    for key in ("train_loss", "validation_macro_f1"):
        values = history[key]
        require(len(values) == 8 and all(isinstance(x, (float, int)) and math.isfinite(x) and x >= 0 for x in values),
                f"Історія {key}", expected="8 скінченних невід'ємних чисел", actual=values)
    require(all(x <= 1 for x in history["validation_macro_f1"]), "Діапазон F1",
            expected="значення у [0,1]", actual=history["validation_macro_f1"])
    require(math.isfinite(run["training_seconds"]) and run["training_seconds"] > 0 and bool(run["timing_scope"]),
            "Час навчання", expected="скінченний час > 0 і непорожній timing_scope",
            actual={k: run[k] for k in ("training_seconds", "timing_scope")})
    provenance = run["provenance"]
    require(all(name in provenance["versions"] for name in ("python", "torch", "torchvision", "numpy", "scikit-learn", "matplotlib", "pillow")),
            "Версії бібліотек", expected="python, torch, torchvision, numpy, scikit-learn, matplotlib, pillow",
            actual=provenance["versions"])
    require(provenance["device"]["type"] in ("cpu", "cuda", "mps") and bool(provenance["device"]["name"])
            and set(provenance["git"]) == {"commit", "dirty", "available"}
            and bool(provenance["source_sha256"]), "Метадані походження",
            expected="пристрій cpu/cuda/mps з назвою, ключі Git commit/dirty/available, непорожні source_sha256",
            actual={k: provenance[k] for k in ("device", "git", "source_sha256")})
    git = provenance["git"]
    require((git["available"] and isinstance(git["dirty"], bool))
            or (not git["available"] and git["dirty"] is None and git["commit"] is None), "Узгодженість Git-метаданих",
            expected="available і булевий dirty, або недоступний Git з dirty=commit=None", actual=git)
    require(isinstance(run["checkpoint_sha256"], str) and len(run["checkpoint_sha256"]) == 64,
            "Формат хешу ваг запуску", expected="рядок довжини 64", actual=run["checkpoint_sha256"])
    audit.detail(f"параметри експерименту: {regime}, seed={seed}; модель={config['architecture']}; "
                 f"img_size={config['img_size']}; параметрів={config['total_parameters']}; "
                 f"навчуваних={config['trainable_parameters']}; ваги={config['weights']}")
    audit.detail(f"протокол навчання: {run['training']}")
    for i, group in enumerate(groups):
        audit.detail(f"AdamW, група {i}: параметрів={group['numel']}; {group['options']}")


def audit_runs(output: Path, rows: list[dict], audit=None) -> tuple[list[dict], dict, tuple[str, int]]:
    audit = audit or AuditReport()
    require = audit.check
    with audit.artifact(output / "runs", "Перелік запусків"):
        directories = {p.name for p in (output / "runs").iterdir() if p.is_dir()}
        expected = {f"{r}_seed{s}" for r, s in RUNS}
        require(directories == expected, "Перелік тек запусків", expected=sorted(expected), actual=sorted(directories))
    runs = []
    for regime, seed in RUNS:
        with audit.artifact(output / "runs" / f"{regime}_seed{seed}" / "run.json", "Читання JSON журналу"):
            runs.append(read_json(audit.path))
    with audit.artifact(output / "split.csv", "Обчислення SHA-256"):
        current_hash = sha256(audit.path)
        audit.detail(f"SHA-256: {current_hash}")
    for (regime, seed), run in zip(RUNS, runs):
        with audit.artifact(output / "runs" / f"{regime}_seed{seed}" / "run.json", "SHA-256 split.csv"):
            require(run["split_sha256"] == current_hash, "SHA-256 split.csv",
                    expected=run["split_sha256"], actual=current_hash)
    with audit.artifact(output / "checks.json", "Збережені перевірки поділу та діагностика"):
        checks = read_json(audit.path)
        require(checks["split_sha256"] == current_hash and checks["passed"] is True,
                "SHA-256 split.csv та успішність збережених перевірок",
                expected={"split_sha256": current_hash, "passed": True},
                actual={k: checks[k] for k in ("split_sha256", "passed")})
        for name in ("frozen", "unfreeze", "frozen_wrong_bn"):
            diagnostic = checks["diagnostics"][name]
            require(diagnostic["steps"] == 5 and all(c["passed"] for c in diagnostic["changes"].values()),
                    f"Збережена діагностика {name}",
                    expected={"steps": 5, "changes": {k: True for k in diagnostic["changes"]}},
                    actual={"steps": diagnostic["steps"],
                            "changes": {k: c["passed"] for k, c in diagnostic["changes"].items()}})
            for module, change in diagnostic["changes"].items():
                audit.detail(f"збережена діагностика {name}/{module}: {change}")
            if "max_abs_changes" in diagnostic:
                audit.detail(f"збережені максимальні відхилення {name}: {diagnostic['max_abs_changes']}")
    validation = [r for r in rows if r["part"] == "validation"]
    labels = np.array([CLASSES.index(r["label"]) for r in validation])
    scores = {}
    shapes, deviations = [], []
    for (regime, seed), run in zip(RUNS, runs):
        directory = output / "runs" / f"{regime}_seed{seed}"
        with audit.artifact(directory / "run.json", "Конфігурація журналу"):
            validate_run_config(run, regime, seed, audit)
        with audit.artifact(directory / "run.json", "порядок validation"):
            require(run["validation"]["files"] == [r["file"] for r in validation]
                    and run["validation"]["labels"] == labels.tolist(), "порядок validation",
                    expected={"files": [r["file"] for r in validation], "labels": labels.tolist()},
                    actual={k: run["validation"][k] for k in ("files", "labels")})
        with audit.artifact(directory / "val_logits.npy", "SHA-256 validation-логітів"):
            logits_hash = sha256(audit.path)
            require(logits_hash == run["validation"]["logits_sha256"], "SHA-256 validation-логітів",
                    expected=run["validation"]["logits_sha256"], actual=logits_hash)
        with audit.artifact(directory / "val_logits.npy", "Форма та точність validation-логітів"):
            logits = np.load(audit.path, allow_pickle=False)
            require(logits.shape == (1498, 6) and logits.dtype == np.float32
                    and run["validation"]["shape"] == [1498, 6] and run["validation"]["dtype"] == "float32",
                    "Форма та точність validation-логітів",
                    expected={"shape": [1498, 6], "dtype": "float32", "run.json": {"shape": [1498, 6], "dtype": "float32"}},
                    actual={"shape": list(logits.shape), "dtype": str(logits.dtype),
                            "run.json": {k: run["validation"][k] for k in ("shape", "dtype")}})
            shapes.append((logits.shape, str(logits.dtype)))
            audit.detail(f"розміри масивів: логіти={logits.shape}, мітки={labels.shape}")
        with audit.artifact(directory / "val_logits.npy", "Перерахунок Macro-F1"):
            try:
                score = macro_f1(labels, logits)
            except ValueError as error:
                raise AuditError(f"{audit.path}: перевірка «Перерахунок Macro-F1»; "
                                 f"очікуване: форма {(len(labels), 6)}, скінченні логіти; "
                                 f"фактичне: форма {logits.shape}, скінченність={bool(np.isfinite(logits).all())}; "
                                 f"{error}") from error
            recorded = run["history"]["validation_macro_f1"][-1]
            deviation = abs(score - recorded)
            require(math.isclose(score, recorded, rel_tol=0, abs_tol=1e-12),
                    "Macro-F1 логітів і журналу run.json", expected=recorded, actual=score,
                    detail=f"журнал={recorded:.17g}; абсолютне відхилення={deviation:.3g}; rel_tol=0; abs_tol=1e-12")
            deviations.append(deviation)
        scores[(regime, seed)] = score
    audit.results["Журнали"] = f"{len(runs)}; конфігурації та збережена діагностика узгоджені"
    audit.results["Епохи"] = f"{sum(len(run['history']['train_loss']) for run in runs)}; історії та бюджет узгоджені"
    audit.results["Validation-логіти"] = f"{len(shapes)} масивів; " + ", ".join(
        f"{shape}, {dtype}" for shape, dtype in sorted(set(shapes)))
    audit.results["Перерахунок macro-F1"] = f"{len(scores)} значень; максимальне відхилення={max(deviations):.3g}"
    with audit.artifact(output / "runs", "Вибір за validation macro-F1"):
        selected = select_run(scores)
        audit.detail(f"вибір за середнім режиму, потім за F1 запуску: {selected}; "
                     "за рівності: scratch, frozen, unfreeze; потім менший seed")
    audit.results["Вибір моделі"] = f"{selected[0]}, seed={selected[1]}; за validation macro-F1"
    selected_run = next(r for r in runs if (r["regime"], r["seed"]) == selected)
    with audit.artifact(output / "lab3_model.pt", "SHA-256 checkpoint"):
        checkpoint_hash = sha256(audit.path)
        require(checkpoint_hash == selected_run["checkpoint_sha256"], "lab3_model.pt є вагами вибраного запуску",
                expected=selected_run["checkpoint_sha256"], actual=checkpoint_hash)
    audit.results["SHA-256"] = (f"split.csv узгоджений із checks.json і {len(runs)} журналами; "
                                f"{len(shapes)} файлів логітів та обраний checkpoint узгоджені з журналами")
    return runs, scores, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--audit-only", action="store_true", help="Перевірити артефакти без test")
    parser.add_argument("--verbose", action="store_true", help="Докладні результати перевірок аудиту")
    parser.add_argument("--write-report", action="store_true", help="Явно перегенерувати README.md")
    args = parser.parse_args()
    configure_runtime()
    output = args.output_dir.resolve()
    audit = AuditReport(args.verbose)
    with audit.artifact(output / "split.csv", "Читання CSV та коректність рядків"):
        rows = read_split(audit.path)
        audit.detail(f"пройдено: структура CSV; рядків={len(rows)}")
    runs, scores, selected = audit_runs(output, rows, audit)
    with audit.artifact(output / "split.csv", "Контроль поділу"):
        split_report = validate_split(args.data_root, rows)
        for label, parts in split_report["cells"].items():
            for part, cell in parts.items():
                audit.detail(f"пройдено: контроль поділу {label}/{part}; "
                             f"кількість={cell['count']}; сума={cell['sum']}")
        audit.detail(f"пройдено: контроль поділу; підсумки={split_report['totals']}; "
                     f"без перетинів={split_report['disjoint']}; наявність файлів={split_report['all_files_exist']}")
    with audit.artifact(output / "checks.json", "Контроль поділу split.csv"):
        saved_split = read_json(audit.path)["split"]
        audit.check(split_report == saved_split, "Контроль поділу split.csv",
                    expected=saved_split, actual=split_report)
    audit.results["split.csv"] = (f"{len(rows)} рядків; контрольні кількості й суми, "
                                  "відсутність перетинів та наявність файлів")
    with audit.artifact(output / "lab3_model.pt", "Завантаження та цілісність checkpoint"):
        model, checkpoint = load_checkpoint(audit.path, selected)
        audit.detail(f"пройдено: метадані вибору ({checkpoint['regime']}, {checkpoint['seed']}), "
                     f"classes={checkpoint['classes']}, img_size={checkpoint['img_size']}; "
                     f"state_dict: {len(checkpoint['state_dict'])} тензорів; "
                     "строге завантаження та скінченні логіти на нульовому вході")
    audit.results["Checkpoint"] = "SHA-256, метадані вибору, state_dict та пробний прохід узгоджені"
    audit.print_summary(runs, scores, selected, output / "lab3_model.pt")
    if args.audit_only:
        return
    # Test створюється лише тут, після всіх перевірок вибору й артефактів.
    test = IntelDataset(args.data_root, rows, "test")
    logits, labels = predict(model, make_loader(test, False), torch.device("cpu"))
    predictions = logits.argmax(axis=1)
    matrix = confusion_matrix(labels, predictions, labels=list(range(6)))
    require(matrix.shape == (6, 6) and int(matrix.sum()) == 1502, "Некоректна confusion matrix")
    test_f1 = macro_f1(labels, logits)
    accuracy = float(accuracy_score(labels, predictions))
    errors = typical_errors(test.rows, labels, logits, matrix)
    result = {"split_sha256": sha256(output / "split.csv"), "model_sha256": sha256(output / "lab3_model.pt"),
              "effects": effects(scores), "selected": {"regime": selected[0], "seed": selected[1],
                                                       "validation_macro_f1": scores[selected]},
              "test": {"device": "cpu", "n": 1502, "macro_f1": test_f1, "accuracy": accuracy,
                       "accuracy_se": math.sqrt(accuracy * (1 - accuracy) / 1502),
                       "test_minus_validation": test_f1 - scores[selected], "confusion_matrix": matrix.tolist()},
              "errors": errors, "audit": {"passed": True, "runs": 7, "epochs": 56, "optimizer_steps": 2128}}
    write_json(output / "analysis.json", result)
    figures = output / "figures"
    training_curves(runs, figures / "training_curves.png")
    confusion_figure(matrix, figures / "confusion_matrix.png")
    error_figure(errors, test, figures / "typical_errors.png")
    if args.write_report:
        from report import write_report
        write_report(output, runs, read_json(output / "checks.json"), result)
    print(f"Вибір: {selected}; validation={scores[selected]:.9f}; test F1={test_f1:.9f}; "
          f"accuracy={accuracy:.9f}; SE={result['test']['accuracy_se']:.9f}", flush=True)
    print("Збережено analysis.json, рисунки та README.md.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as error:
        print(f"Помилка: {error}", file=sys.stderr)
        sys.exit(1)
