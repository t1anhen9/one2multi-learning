import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from loguru import logger


TASK_NAMES = {
    "od": "od",
    "object_detection": "od",
    "ss": "ss",
    "semantic_segmentation": "ss",
    "is": "is",
    "instance_segmentation": "is",
    "mlic": "mlic",
    "multi_label_image_classification": "mlic",
}


def safe_name(value, max_length=40):
    """Convert model names and similar strings to safe filename components."""
    value = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value))
    value = value.strip("._-")
    return (value or "unknown")[:max_length]


def setup_logger(config, *, task, config_path=None):
    """
    Call once per run in each main process.

    Returns:
        logger: Configured Loguru logger
        run_info: Name, ID, and file paths for the current run
    """
    task = str(task).lower()
    if task not in TASK_NAMES:
        raise ValueError(f"Unknown task: {task}")

    task = TASK_NAMES[task]

    # Check that the configured task matches the entry point.
    configured_task = config["model"].get("task")
    if configured_task is not None:
        configured_task = str(configured_task).lower()
        if TASK_NAMES.get(configured_task) != task:
            raise ValueError(
                f"Task mismatch: entry point={task}, "
                f"config.model.task={configured_task}"
            )

    model_config = config["model"]
    dataset_config = config["dataset"]
    train_config = dataset_config["train"]

    dataset = safe_name(dataset_config["name"], 24)
    model_name = safe_name(model_config["name"], 32)
    encoder = safe_name(model_config["encoder"], 32)

    if task == "od":
        method = config["val"]["method"]
    elif task in {"ss", "is"}:
        method = "mask"
    else:
        method = "image"

    pooling = model_config.get("pooling", "cls")
    mask_config = config.get("maskcut", {})
    mask_encoder = mask_config.get("encoder", model_config["encoder"]) if method == "mask" else None
    mask_feature = mask_config.get("feature_type", "key") if method == "mask" else None
    feature_tag = safe_name(pooling, 12)
    if mask_encoder is not None:
        feature_tag += "_mc-" + safe_name(mask_encoder, 32) + "-" + safe_name(mask_feature, 8)

    shots = safe_name(train_config["shots"], 12)
    background = (
        "with-bg" if train_config["background"] else "without-bg"
    )

    # Use UTC to avoid inconsistent timestamps across server time zones.
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = uuid4().hex[:12]

    run_name = "_".join([
        task,
        dataset,
        model_name,
        encoder,
        safe_name(method, 12),
        feature_tag,
        f"{shots}shot",
        background,
        timestamp,
        run_id,
    ])

    logging_config = config.get("logging", {})
    logs_root = Path(
        logging_config.get("directory", "logs")
    ).expanduser()

    run_dir = logs_root / task / dataset / run_name
    run_dir.mkdir(parents=True, exist_ok=False)

    log_path = run_dir / f"{run_name}.log"

    run_info = {
        "id": run_id,
        "name": run_name,
        "task": task,
        "dataset": dataset_config["name"],
        "encoder": model_config["encoder"],
        "method": method,
        "encoder_type": model_config.get("encoder_type", "dino"),
        "pooling": pooling,
        "maskcut_encoder": mask_encoder,
        "maskcut_feature": mask_feature,
        "maskcut_encoder_type": mask_config.get("encoder_type", model_config.get("encoder_type", "dino")) if method == "mask" else None,
        "pid": os.getpid(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "directory": str(run_dir.resolve()),
        "log_file": str(log_path.resolve()),
        "config_path": (
            str(Path(config_path).expanduser().resolve())
            if config_path is not None else None
        ),
    }

    # Save separate configuration and metadata for each run.
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (run_dir / "run.json").write_text(
        json.dumps(run_info, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Each process manages one experiment. Remove default or previous logging sinks.
    logger.remove()
    logger.configure(extra={
        "task": task,
        "dataset": dataset,
        "run_id": run_id,
    })

    level = logging_config.get("level", "INFO")

    logger.add(
        sys.stderr,
        level=level,
        format=(
            "<green>{time:HH:mm:ss}</green> | "
            "<level>{level: <7}</level> | "
            "<cyan>{extra[task]}/{extra[dataset]}</cyan> | "
            "{extra[run_id]} | {message}"
        ),
        diagnose=False,
    )

    logger.add(
        log_path,
        level=level,
        format=(
            "{time:YYYY-MM-DD HH:mm:ss.SSS ZZ} | "
            "{level: <7} | "
            "{extra[task]}/{extra[dataset]} | "
            "{extra[run_id]} | "
            "{name}:{function}:{line} | {message}"
        ),
        encoding="utf-8",
        colorize=False,
        diagnose=False,
    )

    logger.info("Run: {}", run_name)
    logger.info("Log file: {}", run_info["log_file"])
    logger.info("Configuration saved to: {}", run_dir / "config.json")

    return logger, run_info


def init_wandb(config, run_info):
    """Use the same experiment name as the local logs."""
    wandb_config = config.get("wandb", {})

    if not wandb_config.get("enabled", False):
        return None

    import wandb

    options = {
        "project": wandb_config["project"],
        "name": run_info["name"],
        "id": run_info["id"],
        "dir": run_info["directory"],
        "job_type": run_info["task"],
        "config": config,
    }
    for key in ("entity", "mode", "group", "tags"):
        if wandb_config.get(key) is not None:
            options[key] = wandb_config[key]
    run = wandb.init(**options)
    if run_info["task"] == "mlic":
        run.define_metric("search_top_p")
        run.define_metric("search_*", step_metric="search_top_p")
    return run

def save_metrics(run_info, split, metrics):
    """Write standard JSON with null for nonfinite values."""
    if run_info is None:
        return
    import math
    def clean(value):
        if isinstance(value, dict):
            return {str(k): clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    path = Path(run_info["directory"]) / f"metrics_{safe_name(split)}.json"
    path.write_text(json.dumps(clean(metrics), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
