"""Експорт, статична квантизація QDQ й аналіз згорток ONNX."""

import math
import time
from collections import Counter

import numpy as np
import onnx
import torch
from onnx import TensorProto, numpy_helper
from onnxruntime.quantization import (
    CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from torchvision.models import resnet18

from data import CLASSES, IMG_SIZE, image_array

OPSET = 17


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    keys = {"state_dict", "regime", "seed", "classes", "img_size"}
    if not isinstance(checkpoint, dict) or not keys.issubset(checkpoint):
        raise ValueError(f"Потрібен checkpoint ЛР3 із ключами {sorted(keys)}.")
    metadata = {key: checkpoint[key] for key in ("regime", "seed", "classes", "img_size")}
    if tuple(metadata["classes"]) != CLASSES or metadata["img_size"] != IMG_SIZE:
        raise ValueError(f"Маркування класів або розмір входу відрізняються від ЛР3 — {metadata}")
    if (metadata["regime"], metadata["seed"]) != ("frozen", 3):
        raise ValueError("За результатами ЛР3 потрібен checkpoint frozen, seed 3.")
    model = resnet18(weights=None)
    model.fc = torch.nn.Linear(512, 6)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), metadata


def export_fp32(model, path, img_size):
    sample = torch.zeros((1, 3, img_size, img_size), dtype=torch.float32)
    start = time.perf_counter()
    torch.onnx.export(
        model, sample, str(path), dynamo=False, opset_version=OPSET,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    return time.perf_counter() - start


def checked_model(path):
    model = onnx.load(path, load_external_data=False)
    if any(weight.data_location == TensorProto.EXTERNAL for weight in model.graph.initializer):
        raise ValueError(f"Модель {path.name} містить зовнішні ваги.")
    onnx.checker.check_model(model)
    return model


def tensor_shape(value):
    return [dim.dim_param or dim.dim_value for dim in value.type.tensor_type.shape.dim]


def inspect_export(model, img_size):
    graph = model.graph
    opset = [op.version for op in model.opset_import if op.domain in ("", "ai.onnx")]
    counts = Counter(node.op_type for node in graph.node)
    inputs = [value.name for value in graph.input]
    outputs = [value.name for value in graph.output]
    if opset != [OPSET] or inputs != ["input"] or outputs != ["logits"]:
        raise ValueError(f"Некоректний інтерфейс ONNX — opset {opset}, {inputs} → {outputs}.")
    input_shape, output_shape = tensor_shape(graph.input[0]), tensor_shape(graph.output[0])
    if (graph.input[0].type.tensor_type.elem_type != TensorProto.FLOAT
            or graph.output[0].type.tensor_type.elem_type != TensorProto.FLOAT
            or input_shape != ["batch_size", 3, img_size, img_size]
            or output_shape != ["batch_size", len(CLASSES)]
            or counts["Conv"] != 20 or counts["BatchNormalization"] != 0):
        raise ValueError(f"Контроль графа не пройдено — {input_shape}, {output_shape}, {counts}.")
    return {
        "opset": opset[0], "dynamo": False, "eval_mode": True,
        "input_name": inputs[0], "output_name": outputs[0], "input_dtype": "float32",
        "input_shape": input_shape, "output_shape": output_shape, "dynamic_batch": True,
        "conv_count": counts["Conv"], "batch_normalization_count": counts["BatchNormalization"],
        "onnx_checker_passed": True,
    }


def prepare_graph(fp32_path, prep_path):
    start = time.perf_counter()
    quant_pre_process(fp32_path, prep_path, skip_symbolic_shape=True)
    return time.perf_counter() - start


class ImageCalibrationReader(CalibrationDataReader):
    def __init__(self, rows, transform):
        self.rows = iter(rows)
        self.transform = transform

    def get_next(self):
        row = next(self.rows, None)
        if row is None:
            return None
        return {"input": image_array(row.path, self.transform)[None, ...]}


def quantize(prep_path, output_path, rows, transform, *, per_channel):
    reader = ImageCalibrationReader(rows, transform)
    start = time.perf_counter()
    quantize_static(
        prep_path, output_path, reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=CalibrationMethod.MinMax,
    )
    return time.perf_counter() - start


def inspect_quantization(path, *, per_channel):
    graph = checked_model(path).graph
    initializers = {weight.name: weight for weight in graph.initializer}
    producers = {output: node for node in graph.node for output in node.output}
    quantizers = [node for node in graph.node if node.op_type == "QuantizeLinear"]
    dequantizers = [node for node in graph.node if node.op_type == "DequantizeLinear"]
    convs = [node for node in graph.node if node.op_type == "Conv"]
    if not quantizers or not dequantizers or len(convs) != 20:
        raise ValueError(f"Неочікувана структура QDQ у {path.name}.")
    for node in quantizers:
        if initializers[node.input[2]].data_type != TensorProto.UINT8:
            raise ValueError(f"Активації мають бути QUInt8 — {node.name}.")
    for node in convs:
        dq = producers.get(node.input[1])
        if dq is None or dq.op_type != "DequantizeLinear":
            raise ValueError(f"Ваги згортки не проходять через DequantizeLinear — {node.name}.")
        weight, scale = (initializers[name] for name in dq.input[:2])
        expected_scales = weight.dims[0] if per_channel else 1
        if weight.data_type != TensorProto.INT8 or math.prod(scale.dims) != expected_scales:
            raise ValueError(f"Некоректна квантизація ваг згортки — {node.name}.")
        if per_channel and not any(attr.name == "axis" and attr.i == 0 for attr in dq.attribute):
            raise ValueError(f"Шкали мають відповідати вихідним каналам згортки — {node.name}.")
    return {
        "format": "QDQ", "activation_type": "QUInt8", "weight_type": "QInt8",
        "calibrate_method": "MinMax", "per_channel": per_channel,
        "quantize_linear_count": len(quantizers), "dequantize_linear_count": len(dequantizers),
        "quantized_conv_count": len(convs), "onnx_checker_passed": True,
    }


def analyze_weights(model):
    initializers = {weight.name: weight for weight in model.graph.initializer}
    layers = []
    ranked = []
    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        weights = numpy_helper.to_array(initializers[node.input[1]])
        if weights.ndim != 4 or not np.isfinite(weights).all():
            raise ValueError(f"Некоректна форма або значення ваг згортки — {node.name}.")
        # ONNX зберігає складені з BatchNormalization ваги у форматі OIHW.
        alpha = np.max(np.abs(weights), axis=(1, 2, 3))
        maximum, median = float(np.max(alpha)), float(np.median(alpha))
        entry = {"node": node.name, "weight_shape": list(weights.shape),
                 "max_alpha": maximum, "median_alpha": median, "r": None, "bit_loss": None}
        if maximum == 0:
            entry["ratio_status"] = "all_zero_undefined"
        elif median == 0:
            entry["ratio_status"] = "zero_median_unbounded"
            ranked.append((math.inf, entry))
        else:
            ratio = maximum / median
            entry.update(r=ratio, bit_loss=math.log2(ratio), ratio_status="finite")
            ranked.append((ratio, entry))
        layers.append(entry)
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    median_r = float(np.median([ratio for ratio, _ in ranked])) if ranked else math.inf
    finite_median = math.isfinite(median_r)
    return {
        "layers": layers,
        "top_three": [entry for _, entry in ranked[:3]],
        "median_r": median_r if finite_median else None,
        "median_bit_loss": math.log2(median_r) if finite_median else None,
        "median_status": ("finite" if finite_median else "unbounded" if ranked else "undefined"),
        "excluded_all_zero_layers": len(layers) - len(ranked),
    }
