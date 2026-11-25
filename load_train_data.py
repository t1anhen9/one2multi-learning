import json

from datasets import SyntheticImageFolder
from torch.utils.data import DataLoader
from torchvision import transforms
import argparse
import torch


def load_config(config_path):
    # Load settings from the configuration file
    with open(config_path, "r") as file:
        config = json.load(file)
    return config

def collate_raw_images(samples):
    """
    Keep PIL images as a list so the Hugging Face processor
    can process the complete batch later.
    """
    images, labels = zip(*samples)

    return (
        list(images),
        torch.stack(labels),
    )

def get_data_loader(config):
    dataset = SyntheticImageFolder(config)
    
    transform_type = config["dataset"]["transform_type"]

    if transform_type == "NONE":
        collate_fn = collate_raw_images
    else:
        # Dataset returns tensors, so PyTorch can collate them.
        collate_fn = None

    loader = DataLoader(
        dataset,
        batch_size=config["dataset"]["train"]["batch_size"],
        shuffle=True,
        num_workers=config["dataset"]["workers"],
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )

    return loader


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Script with configuration file.")
    
    parser.add_argument(
        "--config",
        type=str,
        default="config/train/voc_with_background.json",
        help="Path to the configuration file",
    )

    args = parser.parse_args()
    config = load_config(args.config)
    
    loader = get_data_loader(config)
    
    images, targets = next(iter(loader))
    

    print(images.shape)

    print(targets.shape)


