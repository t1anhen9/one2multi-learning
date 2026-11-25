from pathlib import Path

from torch.utils.data import DataLoader

from dataloaders.instance_segmentation_dataset import (
    VOC2007InstanceSegmentation,
)


def instance_segmentation_collate_fn(batch):
    """Use lists to batch images with different sizes and instance counts."""
    images = []
    targets = []

    for sample in batch:
        images.append(sample["image"])
        targets.append({
            key: value
            for key, value in sample.items()
            if key != "image"
        })

    return images, targets


def get_voc_instance_segmentation_data(config):
    dataset_config = config["dataset"]

    if dataset_config["name"].lower() != "voc":
        raise ValueError(
            f"Unsupported dataset: {dataset_config['name']}"
        )

    workers = dataset_config["workers"]

    def make_loader(split):
        split_config = dataset_config[split]

        # Use the validation data_root if no separate test data_root is configured.
        data_root = split_config.get(
            "data_root",
            dataset_config["val"]["data_root"],
        )
        voc_root = (
            Path(data_root) / "voc" / "VOCdevkit" / "VOC2007"
        )

        dataset = VOC2007InstanceSegmentation(
            voc_dir=voc_root,
            split=split,
            size=None,
        )

        return DataLoader(
            dataset,
            batch_size=split_config[f"{split}_batch_size"],
            shuffle=False,
            num_workers=workers,
            collate_fn=instance_segmentation_collate_fn,
        )

    val_loader = make_loader("val")
    test_loader = make_loader("test")

    return val_loader, test_loader