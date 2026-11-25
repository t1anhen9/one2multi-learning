import torch
from torchvision.transforms.functional import InterpolationMode
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision import transforms as T
import os
from dataloaders.objection_detection_dataset import VOCDataset
import warnings


def detection_collate_fn(
    batch,
):
    """
    Object detection cannot directly use default collation
    because the number of bounding boxes varies across images.

    batch:

        [
            (image1, target1),
            (image2, target2),
            ...
        ]

    return:

        images:
            tuple(image1, image2, ...)

        targets:
            tuple(target1, target2, ...)
    """

    images = []
    targets = []

    for image, target in batch:

        images.append(image)

        targets.append(target)

    return (
        images,
        targets,
    )


warnings.filterwarnings("ignore")


def get_voc_obection_detection_data(config):
    dataset = config["dataset"]["name"]
    data_root = config["dataset"]["val"]["data_root"]
    scale_size = config["dataset"]["scale_size"]
    crop_size = config["dataset"]["crop_size"]
    workers = config["dataset"]["workers"]
    num_labels = config["dataset"]["num_labels"]

    val_batch_size = config["dataset"]["val"]["val_batch_size"]
    test_batch_size = config["dataset"]["test"]["test_batch_size"]

    collate_fn = detection_collate_fn

    if dataset == "voc":
        voc_root = os.path.join(data_root, "voc/VOCdevkit/VOC2007/")
        # img_dir = os.path.join(voc_root, "JPEGImages")
        # anno_dir = os.path.join(voc_root, "Annotations")
        # train_anno_path = os.path.join(voc_root, "ImageSets/Main/trainval.txt")
        # test_anno_path = os.path.join(voc_root, "ImageSets/Main/test.txt")

        train_dataset = VOCDataset(
            root=voc_root,
            image_set="train",
            transforms=None
        )
        valid_dataset = VOCDataset(
            root=voc_root,
            image_set="val",
            transforms=None,
        )

        val_loader = DataLoader(
            train_dataset,
            batch_size=val_batch_size,
            shuffle=True,
            num_workers=workers,
            pin_memory=True,
            collate_fn=collate_fn,
        )

        test_loader = DataLoader(
            valid_dataset,
            batch_size=test_batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=True,
            collate_fn=collate_fn,
        )
        
        return val_loader, test_loader

    else:
        print("no dataset avail")
        exit(0)

    # val_loader = DataLoader(
    #     train_dataset,
    #     batch_size=val_batch_size,
    #     shuffle=False,
    #     num_workers=workers,
    #     collate_fn=collate_fn,
    # )

    # test_loader = DataLoader(
    #     valid_dataset,
    #     batch_size=test_batch_size,
    #     shuffle=False,
    #     num_workers=workers,
    #     collate_fn=collate_fn,
    # )

