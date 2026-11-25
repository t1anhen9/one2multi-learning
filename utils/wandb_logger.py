"""Scalar W&B metrics shared by MLIC, OD, SS and IS."""
import math
import re
from numbers import Real


def _key(value):
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(value)).strip("_") or "unknown"


def log_wandb_metrics(run, split, metrics, class_names=None, *, summary=True):
    """Skip undefined metrics (NaN/Inf/-1); preserve local metric JSON unchanged."""
    if run is None:
        return
    values = {}
    prefix = _key(split)

    def add(path, value):
        if isinstance(value, dict):
            for name, child in value.items():
                add(f"{path}_{_key(name)}", child)
        elif isinstance(value, Real) and not isinstance(value, bool):
            number = float(value)
            if math.isfinite(number) and number >= 0:
                values[path] = number

    for name, value in metrics.items():
        if name == "classes":
            continue
        path = f"{prefix}_{_key(name)}"
        if name.startswith("per_class_") and isinstance(value, (list, tuple)):
            labels = metrics.get("classes")
            if labels is not None and len(labels) != len(value):
                raise ValueError("Class IDs and per-class metrics must have equal lengths.")
            if labels is None and class_names is not None and len(class_names) != len(value):
                raise ValueError("Class names and per-class metrics must have equal lengths.")
            for index, score in enumerate(value):
                class_id = int(labels[index]) if labels is not None else index
                name_index = class_id - 1 if labels is not None else index
                if class_names is not None:
                    if not 0 <= name_index < len(class_names):
                        raise ValueError(f"Invalid class ID: {class_id}")
                    class_name = class_names[name_index]
                else:
                    class_name = f"class_{class_id}"
                add(f"{path}_{class_id}_{_key(class_name)}", score)
        else:
            add(path, value)

    if values:
        run.log(values)
        if summary:
            run.summary.update(values)
