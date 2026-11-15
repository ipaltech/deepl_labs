"""Метрики, розклад ефектів та детерміновані правила вибору."""

import math

import numpy as np
from sklearn.metrics import f1_score

from model import REGIMES, RUNS


def macro_f1(labels, logits) -> float:
    logits = np.asarray(logits)
    if logits.shape != (len(labels), 6) or not np.isfinite(logits).all():
        raise ValueError(f"Некоректні логіти: {logits.shape}")
    return float(f1_score(labels, logits.argmax(axis=1), labels=list(range(6)),
                          average="macro", zero_division=0))


def effects(scores: dict[tuple[str, int], float]) -> dict:
    if set(scores) != set(RUNS) or not all(math.isfinite(x) and 0 <= x <= 1 for x in scores.values()):
        raise ValueError("Потрібні рівно сім скінченних validation macro-F1 у [0,1]")
    result = {"F_scratch_1": scores[("scratch", 1)]}
    for regime in ("frozen", "unfreeze"):
        values = [scores[(regime, seed)] for seed in (1, 2, 3)]
        result[f"mean_{regime}"] = float(np.mean(values))
        result[f"range_{regime}"] = max(values) - min(values)
    result["R"] = max(result["range_frozen"], result["range_unfreeze"])
    result["delta_pre"] = result["mean_frozen"] - result["F_scratch_1"]
    result["delta_unf"] = result["mean_unfreeze"] - result["mean_frozen"]
    result["delta_total"] = result["delta_pre"] + result["delta_unf"]
    if not math.isclose(result["delta_total"], result["mean_unfreeze"] - result["F_scratch_1"], abs_tol=1e-15):
        raise ValueError("Не виконується тотожність ефектів")
    return result


def select_run(scores: dict[tuple[str, int], float]) -> tuple[str, int]:
    """За рівності: scratch, frozen, unfreeze; потім менший seed."""
    summary = effects(scores)
    means = {"scratch": summary["F_scratch_1"], "frozen": summary["mean_frozen"],
             "unfreeze": summary["mean_unfreeze"]}
    regime = max(REGIMES, key=lambda r: means[r])
    candidates = [key for key in RUNS if key[0] == regime]
    return max(candidates, key=lambda key: scores[key])


def typical_errors(rows: list[dict], labels, logits, matrix, limit: int = 5) -> list[dict]:
    predicted = np.asarray(logits).argmax(axis=1)
    pairs = sorted(((i, j) for i in range(6) for j in range(6)
                    if i != j and matrix[i, j] > 0),
                   key=lambda pair: (-int(matrix[pair]), pair[0], pair[1]))
    candidates = {pair: sorted((n for n in range(len(rows))
                               if labels[n] == pair[0] and predicted[n] == pair[1]),
                              key=lambda n: rows[n]["file"]) for pair in pairs}
    chosen = []
    rank = 0
    while len(chosen) < limit:
        additions = [candidates[pair][rank] for pair in pairs if rank < len(candidates[pair])]
        if not additions:
            break
        chosen.extend(additions[:limit - len(chosen)])
        rank += 1
    result = []
    for n in chosen:
        values = np.asarray(logits[n], dtype=np.float64)
        probabilities = np.exp(values - values.max())
        probabilities /= probabilities.sum()
        true, pred = int(labels[n]), int(predicted[n])
        result.append({"file": rows[n]["file"], "true": true, "predicted": pred,
                       "probability": float(probabilities[pred]), "pair_count": int(matrix[true, pred]),
                       "index": n})
    return result
