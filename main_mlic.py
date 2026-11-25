import json
import argparse
from load_data import get_data
from load_train_data import get_data_loader, collate_raw_images
from datasets import SyntheticImageFolder
from torch.utils.data import DataLoader
import wandb
from trainers.prototype_mlic_trainer import Prototype_MLIC_Trainer
from trainers.lda_prototype_trainer import LDAPrototypeTrainer
from trainers.rca_prototype_trainer import RCAPrototypeTrainer
from utils.image_encoder import build_image_encoder
from utils.wandb_logger import log_wandb_metrics
from utils.setup_logger import setup_logger, init_wandb, save_metrics
import torch


def str_to_bool(value):
    value = value.lower()
    if value in ("true", "1", "yes"):
        return True
    if value in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError("Expected true or false")


def load_config(config_path):
    # Load settings from the configuration file
    with open(config_path, "r") as file:
        config = json.load(file)
    return config


def get_loader(config):

    # Loading generated single-label images as train images
    if config["model"]["name"] == "prototype":
        config["dataset"]["train"]["shots"] = 10
        config["evaluation_shots"] = [1, 5, 10]
        train_loader = DataLoader(
            SyntheticImageFolder(config),
            batch_size=config["dataset"]["train"]["batch_size"],
            shuffle=False,  # Keep the same ordered support prefixes as SS/IS.
            num_workers=config["dataset"]["workers"],
            collate_fn=collate_raw_images if config["dataset"]["transform_type"] == "NONE" else None,
            pin_memory=torch.cuda.is_available(),
        )
    else:
        train_loader = get_data_loader(config)

    # Loading open multi-label images as val and test images
    val_loader, test_loader = get_data(config)

    return train_loader, val_loader, test_loader


def build_model(config):
    name = config["model"]["name"]
    if name not in {"prototype", "lda_prototype", "rca_prototype"}:
        raise ValueError(f"Unknown model name: {name}")
    if config["model"].get("encoder_type", "dino").lower() == "mae" and name != "prototype":
        raise ValueError(
            "This MAE integration currently supports the prototype trainer.")
    return build_image_encoder(config)


def main(config, run, run_info=None):
    if run_info is not None:
        config["_run_directory"] = run_info["directory"]

    train_loader, val_loader, test_loader = get_loader(config)

    dataset_name = config["dataset"]["name"]

    model, processor = build_model(config)

    if config["model"]["name"] == "prototype":
        trainer = Prototype_MLIC_Trainer(
            config=config, model=model, processor=processor, train_loader=train_loader, val_loader=val_loader, test_loader=test_loader, run=run)
    elif config["model"]["name"] == "lda_prototype":
        trainer = LDAPrototypeTrainer(
            config=config, model=model, processor=processor, train_loader=train_loader, val_loader=val_loader, test_loader=test_loader, run=run)
    elif config["model"]["name"] == "rca_prototype":
        trainer = RCAPrototypeTrainer(
            config=config, model=model, processor=processor, train_loader=train_loader, val_loader=val_loader, test_loader=test_loader, run=run)
    else:
        raise ValueError(f"Unknown model name: {config['model']['name']}")

    trainer.train()

    # find the best top-p based on validation set

    top_p_values = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4,
                    0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]

    if config["model"]["name"] == "prototype":
        if run is not None:
            for shots in (1, 5, 10):
                step = f"search_{shots}shot_top_p"
                run.define_metric(step)
                for metric in ("mean_iou", "mean_precision", "mean_recall"):
                    run.define_metric(f"search_{shots}shot_{metric}", step_metric=step)
        search_results = trainer.val(top_p_values)
        val_results = {}
        best_top_p_by_shot = {}
        for shots, candidates in search_results.items():
            best_mean_iou = -1
            for top_p, (iou, precision, recall) in candidates.items():
                metrics = {"mean_iou": iou, "mean_precision": precision,
                           "mean_recall": recall, "top_p": top_p}
                log_wandb_metrics(run, f"search_{shots}shot", metrics, summary=False)
                logger.info(f"[{shots}shot] top_p: {top_p:.2f}, Mean IoU: {iou:.4g}, Mean P: {precision:.4g}, Mean R: {recall:.4g}")
                if iou > best_mean_iou:
                    best_mean_iou = iou
                    val_results[shots] = metrics
                    best_top_p_by_shot[shots] = top_p
            if shots not in best_top_p_by_shot:
                raise ValueError(f"Validation returned no usable IoU for {shots}-shot.")
            save_metrics(run_info, f"val_{shots}shot", val_results[shots])
            log_wandb_metrics(run, f"val_{shots}shot", val_results[shots])
            logger.info(f"[val_{shots}shot] [{dataset_name}] Best top_p: {best_top_p_by_shot[shots]:.2f}, Best Mean IoU: {best_mean_iou:.4g}")
        save_metrics(run_info, "val", val_results)

        test_results = {}
        for shots, (iou, precision, recall) in trainer.test(best_top_p_by_shot).items():
            metrics = {"mean_iou": iou, "mean_precision": precision,
                       "mean_recall": recall, "top_p": best_top_p_by_shot[shots]}
            test_results[shots] = metrics
            save_metrics(run_info, f"test_{shots}shot", metrics)
            log_wandb_metrics(run, f"test_{shots}shot", metrics)
            logger.info(f"[test_{shots}shot] [{dataset_name}] Mean IoU: {iou:.4g}, Mean P: {precision:.4g}, Mean R: {recall:.4g}")
        save_metrics(run_info, "test", test_results)
        return

    best_top_p = None
    best_mean_iou = -1
    for top_p in top_p_values:
        config["val"]["top_p"] = top_p
        Mean_IoU, Mean_P, Mean_R = trainer.val()
        log_wandb_metrics(run, "search", {
            "top_p": top_p, "mean_iou": Mean_IoU,
            "mean_precision": Mean_P, "mean_recall": Mean_R,
        }, summary=False)
        logger.info(
            f"top_p: {top_p:.2f}, Mean IoU: {Mean_IoU:.4g}, Mean P: {Mean_P:.4g}, Mean R: {Mean_R:.4g}"
        )

        if Mean_IoU > best_mean_iou:
            best_mean_iou = Mean_IoU
            best_top_p = top_p
            best_val_metrics = {
                "mean_iou": Mean_IoU, "mean_precision": Mean_P, "mean_recall": Mean_R, "top_p": top_p}

    if best_top_p is None:
        raise ValueError(
            "Validation returned no usable IoU; check dataset and features.")
    save_metrics(run_info, "val", best_val_metrics)
    log_wandb_metrics(run, "val", best_val_metrics)

    logger.info(
        f"[val] [{dataset_name}] Best top_p: {best_top_p:.2f}, Best Mean IoU: {best_mean_iou:.4g}")

    # Test the model with the best top-p
    config["val"]["top_p"] = best_top_p
    Mean_IoU, Mean_P, Mean_R = trainer.test()
    test_metrics = {"mean_iou": Mean_IoU, "mean_precision": Mean_P,
                    "mean_recall": Mean_R, "top_p": best_top_p}
    save_metrics(run_info, "test", test_metrics)
    log_wandb_metrics(run, "test", test_metrics)
    logger.info(
        f"[test] [{dataset_name}] Mean IoU: {Mean_IoU:.4g}, Mean P: {Mean_P:.4g}, Mean R: {Mean_R:.4g}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run one experiment."
    )

    parser.add_argument(
        "--config",
        type=str,
        default=(
            "config/train/multi_label_image_classification/"
            "voc/dino/voc_prototype.json"
        ),
    )
    parser.add_argument("--encoder", default=None)
    parser.add_argument("--shots", type=int, default=None)
    parser.add_argument("--background", type=str_to_bool, default=None)

    args = parser.parse_args()
    config = load_config(args.config)

    if args.encoder is not None:
        config["model"]["encoder"] = args.encoder

    if config["model"]["name"] == "prototype":
        if args.shots is not None:
            parser.error("Prototype MLIC evaluates 1/5/10-shot together; omit --shots.")
        config["dataset"]["train"]["shots"] = 10
        config["evaluation_shots"] = [1, 5, 10]
    elif args.shots is not None:
        config["dataset"]["train"]["shots"] = args.shots

    if args.background is not None:
        config["dataset"]["train"]["background"] = args.background

    config.setdefault("wandb", {})["enabled"] = True

    gpu_count = torch.cuda.device_count()
    if gpu_count == 0:
        raise RuntimeError("No CUDA GPU is available.")

    gpu_id = int(config["train"]["gpu"])
    if not 0 <= gpu_id < gpu_count:
        print(f"GPU {gpu_id} is unavailable. Falling back to GPU 0.")
        gpu_id = 0

    config["train"]["gpu"] = gpu_id
    torch.cuda.set_device(gpu_id)

    logger, run_info = setup_logger(
        config,
        task="mlic",
        config_path=args.config,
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
