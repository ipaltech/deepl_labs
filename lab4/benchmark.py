"""Одна конфігурація ONNX Runtime і вимірювання затримки."""

import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

CPU_PROVIDER = "CPUExecutionProvider"
THREADS = 1
ROUNDS = 3
WARMUP = 20
MEASUREMENTS = 100


def make_session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = THREADS
    session = ort.InferenceSession(path, sess_options=options, providers=[CPU_PROVIDER])
    if session.get_providers() != [CPU_PROVIDER]:
        raise ValueError(f"Очікується лише {CPU_PROVIDER}.")
    return session


def hardware_info():
    info = {
        "os": platform.platform(),
        "architecture": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "cpu": platform.processor() or platform.machine(),
    }
    if platform.system() == "Windows":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                           r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            info["cpu"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\BIOS") as key:
            info["computer_model"] = winreg.QueryValueEx(key, "SystemProductName")[0]
    elif platform.system() == "Linux" and Path("/proc/cpuinfo").is_file():
        cpu_data = Path("/proc/cpuinfo").read_text(encoding="utf-8").split("\n\n")[0]
        fields = dict(line.split(":", 1) for line in cpu_data.splitlines() if ":" in line)
        fields = {key.strip(): value.strip() for key, value in fields.items()}
        info["cpu"] = fields.get("model name", info["cpu"])
        info["cpu_flags"] = fields.get("flags", fields.get("Features", "")).split()
    elif platform.system() == "Darwin":
        result = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                capture_output=True, text=True, check=False)
        if result.returncode == 0:
            info["cpu"] = result.stdout.strip()
    return info


def ac_power():
    if platform.system() != "Windows":
        return None
    import ctypes
    from ctypes import wintypes

    class PowerStatus(ctypes.Structure):
        _fields_ = [("ACLineStatus", wintypes.BYTE), ("BatteryFlag", wintypes.BYTE),
                    ("BatteryLifePercent", wintypes.BYTE), ("SystemStatusFlag", wintypes.BYTE),
                    ("BatteryLifeTime", wintypes.DWORD), ("BatteryFullLifeTime", wintypes.DWORD)]

    status = PowerStatus()
    if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return {0: False, 1: True}.get(status.ACLineStatus)
    return None


def intervals_overlap(left, right):
    return max(left[0], right[0]) <= min(left[1], right[1])


def latency_statistics(rounds):
    samples = np.asarray(rounds, dtype=np.float64)
    p50, p95 = np.percentile(samples, [50, 95])
    round_p50, round_p95 = np.percentile(samples, [50, 95], axis=1)
    return {
        "sample_count": int(samples.size),
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "round_p50_ms": round_p50.tolist(),
        "round_p95_ms": round_p95.tolist(),
        "round_median_interval_ms": [float(np.min(round_p50)), float(np.max(round_p50))],
        "round_samples_ms": rounds,
    }


def run_benchmark(fp32, int8, image, relative_path):
    sessions = {"fp32": fp32, "int8_per_channel": int8}
    samples = {variant: [] for variant in sessions}
    inputs = {"input": image}
    outputs = ["logits"]
    power_before = ac_power()
    for _ in range(ROUNDS):
        for variant, session in sessions.items():
            for _ in range(WARMUP):
                session.run(outputs, inputs)
            values = []
            for _ in range(MEASUREMENTS):
                start = time.perf_counter()
                session.run(outputs, inputs)
                end = time.perf_counter()
                values.append((end - start) * 1000)
            samples[variant].append(values)
    power_after = ac_power()

    result = {variant: latency_statistics(rounds) for variant, rounds in samples.items()}
    fp32_stats, int8_stats = result["fp32"], result["int8_per_channel"]
    overlap = intervals_overlap(fp32_stats["round_median_interval_ms"],
                                int8_stats["round_median_interval_ms"])
    return {
        **result,
        "protocol": {
            "input_file": relative_path,
            "input_dtype": str(image.dtype),
            "input_shape": list(image.shape),
            "batch_size": image.shape[0],
            "rounds": ROUNDS,
            "order": list(sessions),
            "warmups_per_round_per_variant": WARMUP,
            "measurements_per_round_per_variant": MEASUREMENTS,
            "warmup_count_per_variant": ROUNDS * WARMUP,
            "clock": "time.perf_counter",
        },
        "ac_power_before": power_before,
        "ac_power_after": power_after,
        "round_median_intervals_overlap": overlap,
        "latency_change_measured": not overlap,
        "speedup_p50": fp32_stats["p50_ms"] / int8_stats["p50_ms"],
        "speedup_p95": fp32_stats["p95_ms"] / int8_stats["p95_ms"],
    }
