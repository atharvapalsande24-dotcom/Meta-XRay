import math
from collections.abc import Iterable, Mapping


def _number(metrics: Mapping[str, object], *keys: str) -> float | None:
    for key in keys:
        value = metrics.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        number = float(value)
        if math.isfinite(number):
            return number
    return None


def validation_metrics(metrics: Mapping[str, object]) -> dict[str, float | None]:
    precision = _number(metrics, "metrics/precision(B)", "precision")
    recall = _number(metrics, "metrics/recall(B)", "recall")
    f1 = _number(metrics, "metrics/F1(B)", "f1")
    if f1 is None and precision is not None and recall is not None:
        total = precision + recall
        f1 = 2 * precision * recall / total if total else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "map50": _number(metrics, "metrics/mAP50(B)", "map50"),
        "map50_95": _number(metrics, "metrics/mAP50-95(B)", "map50_95"),
    }


def median_inference_ms(values: Iterable[object]) -> float | None:
    valid_values = sorted(
        number
        for value in values
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(number := float(value)) and number >= 0
    )
    if not valid_values:
        return None
    middle = len(valid_values) // 2
    if len(valid_values) % 2:
        return valid_values[middle]
    return (valid_values[middle - 1] + valid_values[middle]) / 2
