import torch
from torchvision.transforms.functional import InterpolationMode
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision import transforms as T
import os
from dataloaders.semantic_segmentation_dataset import VOC2007Segmentation
import warnings
from tqdm import tqdm
import json


def semantic_segmentation_collate_fn(batch):
    """Return lists of images and targets from dataset dictionaries."""
    images = []
    targets = []

    for sample in batch:
        images.append(sample["image"])
        targets.append({
            "mask": sample["mask"],
            "image_id": sample["image_id"],
        })

    return images, targets

warnings.filterwarnings("ignore")


def get_voc_semantic_segmentation_data(config):
    dataset = config["dataset"]["name"]
    data_root = config["dataset"]["val"]["data_root"]
    scale_size = config["dataset"]["scale_size"]
    workers = config["dataset"]["workers"]

    val_batch_size = config["dataset"]["val"]["val_batch_size"]
    test_batch_size = config["dataset"]["test"]["test_batch_size"]

    collate_fn = semantic_segmentation_collate_fn

    if dataset == "voc":
        voc_root = os.path.join(data_root, "voc/VOCdevkit/VOC2007/")
        # img_dir = os.path.join(voc_root, "JPEGImages")
        # anno_dir = os.path.join(voc_root, "Annotations")
        # train_anno_path = os.path.join(voc_root, "ImageSets/Main/trainval.txt")
        # test_anno_path = os.path.join(voc_root, "ImageSets/Main/test.txt")

        valid_dataset = VOC2007Segmentation(
            voc_dir=voc_root,
            split="val",
            size=None
        )
        
        test_dataset = VOC2007Segmentation(
            voc_dir=os.path.join(config["dataset"]["test"].get("data_root", data_root), "voc/VOCdevkit/VOC2007/"),
            split="test",
            size=None
        )
        
        val_loader = DataLoader(
            valid_dataset,
            batch_size=val_batch_size,
            shuffle=False,
            num_workers=workers,
            collate_fn=collate_fn,
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=test_batch_size,
            shuffle=False,
            num_workers=workers,
            collate_fn=collate_fn,
        )

        return val_loader, test_loader

    else:
        print("no dataset avail")
        exit(0)

