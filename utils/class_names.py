import json


def load_class_names(config):
    with open(config["dataset"]["train"]["class_to_idx"], encoding="utf-8") as handle:
        mapping = json.load(handle)
    count = config["dataset"]["num_labels"]
    if len(mapping) != count or set(mapping.values()) != set(range(count)):
        raise ValueError("Class mapping must have contiguous indices 0..num_labels-1.")
    return tuple(name for name, index in sorted(mapping.items(), key=lambda item: item[1]))
