"""Зіставлення логітів, якість і парне порівняння accuracy."""

import math

import numpy as np
import torch
from sklearn.metrics import f1_score

from data import CLASSES, test_batches

LAB3_TEST_MACRO_F1 = 0.891912625  # ЛР3, README, таблиця фінальної моделі.
LOGIT_ATOL = 0.001


def macro_f1(labels, predictions):
    return float(f1_score(labels, predictions, labels=list(range(len(CLASSES))),
                          average="macro", zero_division=0))


def prediction_agreement(reference, candidate):
    if reference.ndim != 1 or reference.shape != candidate.shape or not reference.size:
        raise ValueError("Для згоди потрібні два однакові за довжиною вектори передбачень.")
    return float(np.mean(reference == candidate))


def run_logits(session, images):
    logits = session.run(["logits"], {"input": images})[0]
    if logits.shape != (len(images), len(CLASSES)) or not np.isfinite(logits).all():
        raise ValueError("ONNX повернула логіти неочікуваної форми або нескінченні значення.")
    return logits


@torch.no_grad()
def compare_export(model, session, rows, transform):
    pytorch_predictions, onnx_predictions, all_labels = [], [], []
    max_difference = 0.0
    for images, labels in test_batches(rows, transform):
        torch_logits = model(torch.from_numpy(images)).numpy()
        onnx_logits = run_logits(session, images)
        difference = float(np.max(np.abs(torch_logits - onnx_logits)))
        if not math.isfinite(difference):
            raise ValueError("Порівняння з PyTorch дало нескінченну різницю логітів.")
        max_difference = max(max_difference, difference)
        pytorch_predictions.append(torch_logits.argmax(axis=1))
        onnx_predictions.append(onnx_logits.argmax(axis=1))
        all_labels.append(labels)

    labels = np.concatenate(all_labels)
    pytorch = np.concatenate(pytorch_predictions)
    fp32 = np.concatenate(onnx_predictions)
    scores = {
        "n": int(labels.size),
        "max_absolute_logit_difference": max_difference,
        "logit_threshold": LOGIT_ATOL,
        "prediction_agreement": prediction_agreement(pytorch, fp32),
        "pytorch_macro_f1": macro_f1(labels, pytorch),
        "onnx_macro_f1": macro_f1(labels, fp32),
        "lab3_macro_f1": LAB3_TEST_MACRO_F1,
        "lab3_report_decimals": 9,
    }
    if (max_difference >= LOGIT_ATOL or scores["prediction_agreement"] != 1.0
            or scores["pytorch_macro_f1"] != scores["onnx_macro_f1"]
            or round(scores["onnx_macro_f1"], 9) != LAB3_TEST_MACRO_F1):
        raise ValueError(f"Перевірка експортованої моделі не пройдена — {scores}")
    return labels, fp32, scores


def predict(session, rows, transform, labels):
    predictions, evaluated_labels = [], []
    for images, batch_labels in test_batches(rows, transform):
        predictions.append(run_logits(session, images).argmax(axis=1))
        evaluated_labels.append(batch_labels)
    if not np.array_equal(np.concatenate(evaluated_labels), labels):
        raise ValueError("Порядок тестових міток змінився.")
    return np.concatenate(predictions)


def quality_metrics(labels, candidate, reference):
    agreement = prediction_agreement(reference, candidate)
    if labels.shape != reference.shape:
        raise ValueError("Кількість міток і передбачень має бути однакова.")
    n = int(labels.size)
    fp32_correct = reference == labels
    candidate_correct = candidate == labels
    both_correct = int(np.count_nonzero(fp32_correct & candidate_correct))
    both_wrong = int(np.count_nonzero(~fp32_correct & ~candidate_correct))
    b = int(np.count_nonzero(~fp32_correct & candidate_correct))
    c = int(np.count_nonzero(fp32_correct & ~candidate_correct))
    accuracy = (both_correct + b) / n
    fp32_accuracy = (both_correct + c) / n
    delta = (b - c) / n
    if both_correct + both_wrong + b + c != n or not math.isclose(
        delta, accuracy - fp32_accuracy, abs_tol=1e-12
    ):
        raise ValueError("Комірки парної таблиці не узгоджуються з accuracy.")

    # Лише пари з різною правильністю роблять внесок у різницю accuracy.
    root_discordance = math.sqrt(b + c)
    threshold = 2 * root_discordance
    se_delta = root_discordance / n
    se_single = math.sqrt(fp32_accuracy * (1 - fp32_accuracy) / n)
    verdict = "within_noise"
    if abs(b - c) > threshold:
        verdict = "improvement" if b > c else "degradation"
    return {
        "n": n,
        "macro_f1": macro_f1(labels, candidate),
        "accuracy": accuracy,
        "correct": both_correct + b,
        "prediction_agreement": agreement,
        "matching_predictions": int(np.count_nonzero(reference == candidate)),
        "different_predictions_both_wrong": int(np.count_nonzero(
            ~fp32_correct & ~candidate_correct & (reference != candidate)
        )),
        "paired_accuracy": {
            "both_correct": both_correct,
            "both_wrong": both_wrong,
            "b": b,
            "c": c,
            "delta_acc": delta,
            "se_delta_acc": se_delta,
            "abs_b_minus_c": abs(b - c),
            "threshold_counts": threshold,
            "verdict": verdict,
            "se_single_fp32": se_single,
            "se_single_over_paired": se_single / se_delta if se_delta else None,
            "se_ratio_status": "defined" if se_delta else "zero_paired_se",
        },
    }
