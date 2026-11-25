import torch
from torchvision.transforms.functional import InterpolationMode
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision import transforms as T
import os
from dataloaders.voc2007_20 import Voc07Dataset
from dataloaders.vg500_dataset import VGDataset
from dataloaders.coco80_dataset import Coco80Dataset
from dataloaders.nus81 import NusWideDataset
from dataloaders.opv6 import OpenImageV6
import warnings
from tqdm import tqdm
import json


warnings.filterwarnings("ignore")


def collate_raw_samples(samples):
    images = [
        sample["image"]
        for sample in samples
    ]

    labels = torch.stack([
        torch.as_tensor(
            sample["labels"],
            dtype=torch.float32,
        )
        for sample in samples
    ])

    image_ids = [
        sample["imageIDs"]
        for sample in samples
    ]

    return {
        "image": images,
        "labels": labels,
        "imageIDs": image_ids,
    }


def get_data(config):
    dataset = config["dataset"]["name"]
    data_root = config["dataset"]["val"]["data_root"]
    scale_size = config["dataset"]["scale_size"]
    crop_size = config["dataset"]["crop_size"]
    workers = config["dataset"]["workers"]
    num_labels = config["dataset"]["num_labels"]

    normTransform = transforms.Normalize(
        (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
    )
    val_batch_size = config["dataset"]["val"]["val_batch_size"]
    test_batch_size = config["dataset"]["test"]["test_batch_size"]

    transform_type = config["dataset"]["transform_type"]
    
    if transform_type == "default":
        
        valTransform = transforms.Compose(
            [
                transforms.Resize((scale_size, scale_size)),
                transforms.CenterCrop((crop_size, crop_size)),
                transforms.RandAugment(num_ops=2, magnitude=9),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normTransform,
            ]
        )
        testTransform = transforms.Compose(
            [
                transforms.Resize((scale_size, scale_size)),
                transforms.CenterCrop(crop_size),
                transforms.ToTensor(),
                normTransform,
            ]
        )
    elif transform_type == "NONE":
        valTransform = None
        testTransform = None
    
    else:
        raise ValueError(f"Unknown transform type: {transform_type}")   
    
    if transform_type == "NONE":
        collate_fn = collate_raw_samples
    else:
        collate_fn = None

    test_dataset = None
    test_loader = None
    drop_last = False

    if dataset == "voc":
        voc_root = os.path.join(data_root, "voc/VOCdevkit/VOC2007/")
        img_dir = os.path.join(voc_root, "JPEGImages")
        anno_dir = os.path.join(voc_root, "Annotations")
        val_split_file = os.path.join(voc_root, "ImageSets/Main/val.txt")
        test_split_file = os.path.join(voc_root, "ImageSets/Main/test.txt")

        train_dataset = Voc07Dataset(
            img_dir=img_dir,
            anno_path=val_split_file,
            image_transform=valTransform,
            labels_path=anno_dir,
            testing=False,
        )
        valid_dataset = Voc07Dataset(
            img_dir=img_dir,
            anno_path=test_split_file,
            image_transform=testTransform,
            labels_path=anno_dir,
            testing=True,
        )
    elif dataset == "vg":
        vg_root = os.path.join(data_root, "vg")
        train_dir = os.path.join(vg_root, "VG500/VG_100K")
        train_list = os.path.join(vg_root, "VG500_labels/train_list_500.txt")
        test_dir = os.path.join(vg_root, "VG500/VG_100K")
        test_list = os.path.join(vg_root, "VG500_labels/test_list_500.txt")
        train_label = os.path.join(
            vg_root, "VG500_labels/vg_category_500_labels_index.json"
        )
        test_label = os.path.join(
            vg_root, "VG500_labels/vg_category_500_labels_index.json"
        )
        train_dataset = VGDataset(
            train_dir,
            train_list,
            valTransform,
            train_label,
            testing=False,
        )
        valid_dataset = VGDataset(
            test_dir, test_list, testTransform, test_label, testing=True
        )
    elif dataset == "coco":
        coco_root = os.path.join(data_root, "coco")
        ann_dir = os.path.join(coco_root, "annotations_pytorch")
        train_img_root = os.path.join(coco_root, "train2014")
        test_img_root = os.path.join(coco_root, "val2014")
        train_data_name = "train.data"
        val_data_name = "val_test.data"

        train_dataset = Coco80Dataset(
            split="train",
            num_labels=num_labels,
            data_file=os.path.join(coco_root, train_data_name),
            img_root=train_img_root,
            annotation_dir=ann_dir,
            transform=valTransform,
            testing=False,
        )
        valid_dataset = Coco80Dataset(
            split="val",
            num_labels=num_labels,
            data_file=os.path.join(coco_root, val_data_name),
            img_root=test_img_root,
            annotation_dir=ann_dir,
            transform=valTransform,
            testing=True,
        )

    elif dataset == "nus_wid":
        transform = None

        data_url = os.path.join(data_root, "nus_wide")
        train_dataset = NusWideDataset(
            data_url, "train", config["dataset"]["num_labels"], transform
        )
        valid_dataset = NusWideDataset(
            data_url, "val", config["dataset"]["num_labels"], transform
        )

    else:
        print("no dataset avail")
        exit(0)

    
    val_loader = DataLoader(
        train_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=collate_fn,
    )

    test_loader = DataLoader(
        valid_dataset,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=collate_fn,
    )


    return val_loader, test_loader


if __name__ == "__main__":
    with open("config/224/swin_base_voc.json", "r") as file:
        config = json.load(file)

    train_loader, valid_loader, test_loader = get_data(config)
    train_max_len = 0
    valid_max_len = 0

    train_token_num = 0
    valid_token_num = 0

    train_img_num = 0
    valid_img_num = 0

    for batch in tqdm(
        train_loader, mininterval=0.5, desc="train set", leave=False, ncols=50
    ):
        batch = batch["labels"].cuda()
        train_token_num += torch.sum(batch).item()
        train_img_num += batch.shape[0]

        mid = torch.max(torch.sum(batch, -1)).item()
        if mid > train_max_len:
            train_max_len = mid

    for batch in tqdm(
        valid_loader, mininterval=0.5, desc="val set", leave=False, ncols=50
    ):
        valid_token_num += torch.sum(batch["labels"]).item()
        valid_img_num += batch["labels"].shape[0]
        mid = torch.max(torch.sum(batch["labels"], -1)).item()
        if mid > valid_max_len:
            valid_max_len = mid
    print(
        "Maximum labels per training image: ", train_max_len
    )  # For example, [1, 0, 0, 1] contains two labels

    print("Training-set token count ", train_token_num)

    print("Training-set image count ", train_img_num)

    print(
        "Maximum labels per validation image: ", valid_max_len
    )  # For example, [1, 0, 0, 1] contains two labels

    print("Validation-set token count ", valid_token_num)

    print("Validation-set image count ", valid_img_num)
