"""Повний експеримент ЛР4 з checkpoint і поділом даних ЛР3."""

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import onnxruntime as ort
import torch

from benchmark import CPU_PROVIDER, hardware_info, make_session, run_benchmark
from data import BATCH_SIZE, calibration_subset, image_array, make_transform, sha256, validate_split
from evaluation import compare_export, predict, quality_metrics
from quantization import (
    analyze_weights, checked_model, export_fp32, inspect_export, inspect_quantization,
    load_checkpoint, prepare_graph, quantize,
)

ROOT = Path(__file__).resolve().parent
FORECAST_START = "<!-- forecast:start -->"
FORECAST_END = "<!-- forecast:end -->"


def save_results(path, results):
    payload = json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(payload)
    temporary.replace(path)


def record_forecast(inputs, weights, channel_quality, split_path):
    path = ROOT / "per_tensor_forecast.json"
    readme = ROOT / "README.md"
    readme_text = readme.read_text(encoding="utf-8")
    before, _, forecast_section = readme_text.partition(FORECAST_START)
    current_text, _, after = forecast_section.partition(FORECAST_END)
    expected_hashes = {key: inputs[key]["sha256"] for key in ("model", "split")}
    if not path.exists():
        if FORECAST_START not in readme_text or FORECAST_END not in forecast_section:
            raise ValueError("У README потрібен розділ для первинного прогнозу.")
        median = weights["median_r"]
        loss = weights["median_bit_loss"]
        if median is None:
            channel_ranges = "Медіанне відношення діапазонів вироджене, що вказує на нульові ваги каналів."
        else:
            channel_ranges = (f"Медіана $r$ за згортками становить {median:.3f}, що відповідає "
                              f"втраті близько {loss:.3f} біта для типового медіанного каналу.")
        paired = channel_quality["paired_accuracy"]
        text = (
            "Очікую, що згода з FP32 і Macro-F1 знизяться порівняно з per-channel. "
            f"{channel_ranges} Спільний крок грубіше округлюватиме ваги каналів із малими діапазонами. "
            f"Поканальна модель має згоду {channel_quality['prediction_agreement']:.4f} "
            f"і Macro-F1 {channel_quality['macro_f1']:.6f} (b={paired['b']}, c={paired['c']}). "
            "Очікую, що зміна accuracy потензорної моделі відносно FP32 залишиться в межах шуму. "
            "Грубіше округлення може змінити класи в обох напрямах, а виправлені й додані помилки "
            "віднімаються одна від одної у різниці accuracy."
        )
        forecast = {
            "recorded_at_utc": datetime.now(UTC).isoformat(),
            "sha256": expected_hashes,
            "evidence": {"median_r": median, "median_bit_loss": loss, "per_channel": channel_quality},
            "expected": {"lower_agreement": True, "lower_macro_f1": True, "accuracy_beyond_noise": False},
            "text": text,
        }
        with path.open("x", encoding="utf-8") as stream:
            json.dump(forecast, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    else:
        forecast = json.loads(path.read_text(encoding="utf-8"))
        if forecast["sha256"]["model"] != expected_hashes["model"]:
            raise ValueError("Первинний прогноз зафіксовано для іншого checkpoint.")
        if forecast["sha256"]["split"] != expected_hashes["split"]:
            # Git може змінити закінчення рядків CSV під час checkout на Windows.
            lf = split_path.read_bytes().replace(b"\r\n", b"\n")
            equivalent_hashes = {hashlib.sha256(data).hexdigest()
                                 for data in (lf, lf.replace(b"\n", b"\r\n"))}
            if forecast["sha256"]["split"] not in equivalent_hashes:
                raise ValueError("Первинний прогноз зафіксовано для іншого split.csv.")

    if FORECAST_END in forecast_section and not current_text.strip():
        readme.write_text(f"{before}{FORECAST_START}\n{forecast['text']}\n{FORECAST_END}{after}", encoding="utf-8")
    return forecast


def experiment(args):
    if sys.version_info[:2] != (3, 12) or CPU_PROVIDER not in ort.get_available_providers():
        raise ValueError("Потрібні Python 3.12 та ONNX Runtime з CPUExecutionProvider.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    inputs = {name: {"filename": path.name, "sha256": sha256(path)}
              for name, path in (("model", args.model), ("split", args.split))}
    inputs["dataset"] = "Intel Image Classification"

    print("Перевірка поділу й завантаження checkpoint ЛР3.", flush=True)
    parts, split_validation = validate_split(args.split, args.data_root)
    model, metadata = load_checkpoint(args.model)
    transform = make_transform(metadata["img_size"])
    artifacts = args.output_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    fp32_path = artifacts / "lab4_fp32.onnx"
    prep_path = artifacts / "lab4_fp32_prepared.onnx"
    channel_path = artifacts / "lab4_int8.onnx"
    tensor_path = artifacts / "lab4_int8_per_tensor.onnx"

    print("Експорт FP32 і перевірка всіх тестових логітів.", flush=True)
    timings = {"export_seconds": export_fp32(model, fp32_path, metadata["img_size"])}
    fp32_graph = checked_model(fp32_path)
    export_validation = inspect_export(fp32_graph, metadata["img_size"])
    fp32 = make_session(fp32_path)
    labels, fp32_predictions, scores = compare_export(model, fp32, parts["test"], transform)
    del model
    export_validation.update(scores)
    quality = {"fp32": quality_metrics(labels, fp32_predictions, fp32_predictions)}

    print("Перевірка калібрувальної вибірки й квантизація per-channel.", flush=True)
    calibration_rows, calibration = calibration_subset(parts["train"])
    timings["graph_preparation_seconds"] = prepare_graph(fp32_path, prep_path)
    timings["quantization_per_channel_seconds"] = quantize(
        prep_path, channel_path, calibration_rows, transform, per_channel=True,
    )
    channel_graph = inspect_quantization(channel_path, per_channel=True)
    channel = make_session(channel_path)
    channel_predictions = predict(channel, parts["test"], transform, labels)
    quality["int8_per_channel"] = quality_metrics(labels, channel_predictions, fp32_predictions)

    weights = analyze_weights(fp32_graph)
    forecast = record_forecast(inputs, weights, quality["int8_per_channel"], args.split)
    print("Первинний прогноз збережено. Починається квантизація per-tensor.", flush=True)
    tensor_started = datetime.now(UTC).isoformat()
    timings["quantization_per_tensor_seconds"] = quantize(
        prep_path, tensor_path, calibration_rows, transform, per_channel=False,
    )
    tensor_graph = inspect_quantization(tensor_path, per_channel=False)
    tensor = make_session(tensor_path)
    tensor_predictions = predict(tensor, parts["test"], transform, labels)
    tensor_quality = quality_metrics(labels, tensor_predictions, fp32_predictions)
    quality["int8_per_tensor"] = tensor_quality
    per_tensor_outcomes = {
        "lower_agreement": tensor_quality["prediction_agreement"] < quality["int8_per_channel"]["prediction_agreement"],
        "lower_macro_f1": tensor_quality["macro_f1"] < quality["int8_per_channel"]["macro_f1"],
        "accuracy_beyond_noise": tensor_quality["paired_accuracy"]["verdict"] != "within_noise",
    }

    print("Benchmark на CPU. Три раунди, у кожному спочатку FP32, потім INT8.", flush=True)
    first_test = parts["test"][0].path
    benchmark_input = image_array(first_test, transform)[None, ...]
    latency = run_benchmark(fp32, channel, benchmark_input, first_test.relative_to(args.data_root.resolve()).as_posix())
    sizes = {}
    for variant, path in (("fp32", fp32_path), ("int8_per_channel", channel_path), ("int8_per_tensor", tensor_path)):
        size = path.stat().st_size
        sizes[variant] = {"filename": path.name, "bytes": size, "mb": size / 1_000_000}
    options = fp32.get_session_options()
    return {
        "status": "complete",
        "environment": {
            **hardware_info(),
            "python": sys.version.split()[0],
            "versions": {package: version(package) for package in (
                "torch", "torchvision", "onnx", "onnxruntime", "numpy", "scikit-learn", "pillow",
            )},
            "providers": fp32.get_providers(),
            "intra_op_num_threads": options.intra_op_num_threads,
            "inter_op_num_threads": options.inter_op_num_threads,
            "graph_optimization_level": options.graph_optimization_level.name,
            "quality_batch_size": BATCH_SIZE,
            "benchmark_batch_size": 1,
        },
        "model_metadata": metadata,
        "input_artifacts": inputs,
        "split_validation": split_validation,
        "calibration": calibration,
        "export_validation": export_validation,
        "timings": timings,
        "quantization": {"int8_per_channel": channel_graph, "int8_per_tensor": tensor_graph},
        "quality": quality,
        "test_predictions": {
            "filenames": [row.path.name for row in parts["test"]],
            "labels": labels.tolist(), "fp32": fp32_predictions.tolist(),
            "int8_per_channel": channel_predictions.tolist(), "int8_per_tensor": tensor_predictions.tolist(),
        },
        "weight_analysis": weights,
        "per_tensor_experiment": {
            "forecast": forecast,
            "quantization_started_at_utc": tensor_started,
            "outcome": per_tensor_outcomes,
            "forecast_matches": {key: value == forecast["expected"][key]
                                 for key, value in per_tensor_outcomes.items()},
        },
        "latency": latency,
        "model_sizes": sizes,
        "summary": {
            "compression_ratio": sizes["fp32"]["bytes"] / sizes["int8_per_channel"]["bytes"],
            "speedup_p50": latency["speedup_p50"], "speedup_p95": latency["speedup_p95"],
            "latency_change_measured": latency["latency_change_measured"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Шлях до lab3_model.pt")
    parser.add_argument("--split", type=Path, required=True, help="Шлях до split.csv з ЛР3")
    parser.add_argument("--data-root", type=Path, required=True, help="Каталог із seg_train та seg_test")
    parser.add_argument("--output-dir", type=Path, default=ROOT, help="Каталог для JSON та моделей")
    args = parser.parse_args()
    results = experiment(args)
    output = args.output_dir / "lab4_results.json"
    save_results(output, results)
    print(f"Результати записано до {output}.")


if __name__ == "__main__":
    main()
