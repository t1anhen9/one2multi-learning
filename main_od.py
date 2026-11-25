import json
import argparse
from load_objection_detection_data import get_voc_obection_detection_data
from load_coco_data import get_coco_object_detection_data
from load_train_data import collate_raw_images
from datasets import SyntheticImageFolder
from torch.utils.data import DataLoader
import wandb
from trainers.prototype_od_trainer import Prototype_OD_Trainer
from utils.image_encoder import build_image_encoder
from utils.wandb_logger import log_wandb_metrics
from utils.setup_logger import setup_logger, init_wandb, save_metrics
import torch
import math


def log_detection_results(logger, split, metrics):
    def format_value(value):
        value = float(value)
        if not math.isfinite(value) or value < 0:
            return "N/A"
        return f"{value:.2%}"

    # The COCO evaluator returns AP75, whereas the VOC evaluator does not.
    is_coco = "AP75" in metrics

    logger.info(f"========== {split} ==========")

    metric_names = {
        "mAP": "AP@[0.50:0.95]" if is_coco else "mAP@0.50",
        "AP50": "AP@0.50",
        "AP75": "AP@0.75",
        "AP_small": "AP / small objects",
        "AP_medium": "AP / medium objects",
        "AP_large": "AP / large objects",
        "AR100": "AR / maxDets=100",
    }

    for key, name in metric_names.items():
        if key in metrics:
            logger.info(
                f"[{split}] {name:<24} {format_value(metrics[key])}"
            )

    per_class_ap = metrics.get("per_class_ap", {})
    per_class_ap50 = metrics.get("per_class_ap50", {})

    if per_class_ap:
        ap_name = "AP50:95" if is_coco else "AP50"

        logger.info(f"[{split}] Per-class results:")

        if per_class_ap50:
            logger.info(
                f"{'Class':<22} {ap_name:>10} {'AP50':>10}"
            )
        else:
            logger.info(f"{'Class':<22} {ap_name:>10}")

        for class_name, ap in per_class_ap.items():
            row = f"{class_name:<22} {format_value(ap):>10}"

            if per_class_ap50:
                row += (
                    f" {format_value(per_class_ap50.get(class_name, -1)):>10}"
                )

            logger.info(row)


def load_config(config_path):
    # Load settings from the configuration file
    with open(config_path, "r") as file:
        config = json.load(file)
    return config


def get_loader(config):

    # Loading generated single-label images as train images
    config["dataset"]["train"]["shots"] = 10
    config["evaluation_shots"] = [1, 5, 10]
    train_loader = DataLoader(
        SyntheticImageFolder(config),
        batch_size=config["dataset"]["train"]["batch_size"],
        shuffle=False,
        num_workers=config["dataset"]["workers"],
        collate_fn=collate_raw_images if config["dataset"]["transform_type"] == "NONE" else None,
        pin_memory=torch.cuda.is_available(),
    )

    # For voc
    if config["dataset"]["name"] == "voc":
        val_loader, test_loader = get_voc_obection_detection_data(config)
    elif config["dataset"]["name"] == "coco":
        val_loader, test_loader = get_coco_object_detection_data(config)
    else:
        raise ValueError(f"Unsupported dataset: {config['dataset']['name']}")

    return train_loader, val_loader, test_loader


def build_model(config):
    name = config["model"]["name"]
    if name != "prototype":
        raise ValueError(f"This task requires prototype; {name} is an MLIC trainer.")
    return build_image_encoder(config)


def main(config, run, run_info=None):
    if run_info is not None:
        config["_run_directory"] = run_info["directory"]

    model, processor = build_model(config)
    train_loader, val_loader, test_loader = get_loader(config)

    

    trainer = Prototype_OD_Trainer(
        config=config, model=model, processor=processor,
        train_loader=train_loader, val_loader=val_loader,
        test_loader=test_loader, run=run,
    )

    trainer.train()
    for split, evaluate in (("val", trainer.val), ("test", trainer.test)):
        results = evaluate()
        save_metrics(run_info, split, results)
        for shots, metrics in results.items():
            label = f"{split}_{shots}shot"
            save_metrics(run_info, label, metrics)
            log_wandb_metrics(run, label, metrics)
            log_detection_results(logger, label, metrics)


def str_to_bool(value):
    value = value.lower()
    if value in ("true", "1", "yes"):
        return True
    if value in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError("Expected true or false.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run one experiment.")
    parser.add_argument(
        "--config",
        default="config/train/objection_detection/voc/mae/voc_roi_prototype.json",
        help="Path to the configuration file",
    )
    parser.add_argument("--encoder", default=None)
    parser.add_argument("--background", type=str_to_bool, default=None)

    args = parser.parse_args()
    config = load_config(args.config)

    if args.encoder is not None:
        config["model"]["encoder"] = args.encoder
        if args.encoder.startswith("facebook/vit-mae-"):
            config["model"]["encoder_type"] = "mae"
        elif args.encoder.startswith("facebook/dino-"):
            config["model"]["encoder_type"] = "dino"
        if "maskcut" in config:
            config["maskcut"]["encoder"] = config["model"]["encoder"]
            config["maskcut"]["encoder_type"] = config["model"]["encoder_type"]
    config["dataset"]["train"]["shots"] = 10
    config["evaluation_shots"] = [1, 5, 10]
    if args.background is not None:
        config["dataset"]["train"]["background"] = args.background

    if config["model"]["task"] != "object_detection":
        raise ValueError(
            f"Expected task 'object_detection', but got '{config['model']['task']}'"
        )

    config.setdefault("wandb", {})["enabled"] = True
    gpu_count = torch.cuda.device_count()
    if gpu_count == 0:
        raise RuntimeError("No CUDA GPU is available.")
    gpu_id = int(config["train"]["gpu"])
    if not 0 <= gpu_id < gpu_count:
        print(f"GPU {gpu_id} is unavailable. Defaulting to GPU 0.")
        gpu_id = 0
    config["train"]["gpu"] = gpu_id
    torch.cuda.set_device(gpu_id)

    logger, run_info = setup_logger(
        config, task="od", config_path=args.config,
    )
    run = None
    try:
        run = init_wandb(config, run_info)
        if run is not None:
            logger.info("W&B URL: {}", run.url)
        logger.info("Configuration:")
        logger.info(json.dumps(config, indent=4, ensure_ascii=False))
        with logger.catch(reraise=True):
            main(config, run, run_info)
    finally:
        if run is not None:
            run.finish()
