from pathlib import Path

from torch.utils.data import DataLoader

from dataloaders.objection_detection_dataset import COCODataset


def coco_collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def get_coco_data(config, task):
    cfg = config["dataset"]

    if cfg["name"].lower() != "coco":
        raise ValueError("Expected dataset.name == 'coco'.")

    class_mapping_file = cfg["train"]["class_to_idx"]

    # data_root is the parent directory of the coco folder.
    val_root = Path(cfg["val"]["data_root"]).expanduser() / "coco"
    test_root = Path(cfg["test"]["data_root"]).expanduser() / "coco"

    # Local validation partition. Refer to
    # Feedback-prop: Convolutional Neural Network Inference under Partial Evidence
    val_dataset = COCODataset(
        image_dir=val_root / "val2014",
        annotation_files=[
            val_root / "annotations" / "instances_val2014.json",
        ],
        class_mapping_file=class_mapping_file,
        task=task,
    )

    # Local test partition.
    test_dataset = COCODataset(
        image_dir=test_root / "val2014",
        annotation_files=[
            test_root / "annotations" / "instances_test2014.json",
        ],
        class_mapping_file=class_mapping_file,
        task=task,
    )

    overlap = set(val_dataset.ids) & set(test_dataset.ids)
    if overlap:
        raise ValueError(
            f"Validation/test overlap: {len(overlap)} images."
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["val"]["val_batch_size"],
        shuffle=False,
        num_workers=cfg["workers"],
        collate_fn=coco_collate_fn,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg["test"]["test_batch_size"],
        shuffle=False,
        num_workers=cfg["workers"],
        collate_fn=coco_collate_fn,
    )

    return val_loader, test_loader


def get_coco_object_detection_data(config):
    return get_coco_data(config, "object_detection")


def get_coco_semantic_segmentation_data(config):
    return get_coco_data(config, "semantic_segmentation")


def get_coco_instance_segmentation_data(config):
    return get_coco_data(config, "instance_segmentation")