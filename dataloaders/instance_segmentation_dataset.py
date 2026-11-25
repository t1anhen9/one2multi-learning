from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class VOC2007InstanceSegmentation(Dataset):
    def __init__(self, voc_dir, split="train", size=None):
        """
        voc_dir: Path to VOCdevkit/VOC2007.
        split: train, val, trainval, or test.
        size: Optional (height, width). None preserves the original size.

        Return a PIL image, consistent with the semantic segmentation code.
        """
        if split not in {"train", "val", "trainval", "test"}:
            raise ValueError(f"Unsupported split: {split}")

        self.root = Path(voc_dir).expanduser()
        self.size = size

        split_file = (
            self.root / "ImageSets" / "Segmentation" / f"{split}.txt"
        )
        if not split_file.is_file():
            raise FileNotFoundError(split_file)

        self.ids = split_file.read_text().split()
        if not self.ids:
            raise ValueError(f"Empty segmentation split: {split_file}")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]

        image_path = self.root / "JPEGImages" / f"{image_id}.jpg"
        object_path = self.root / "SegmentationObject" / f"{image_id}.png"
        class_path = self.root / "SegmentationClass" / f"{image_id}.png"

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        # Preserve PNG palette indices rather than converting to RGB.
        with Image.open(object_path) as source:
            object_map = np.array(source, dtype=np.uint8)

        with Image.open(class_path) as source:
            class_map = np.array(source, dtype=np.uint8)

        expected_shape = (image.height, image.width)
        if (
            object_map.shape != expected_shape
            or class_map.shape != expected_shape
        ):
            raise ValueError(f"Image/mask dimensions differ: {image_id}")

        # Instance IDs are distinct from category IDs.
        # Determine each instance category from the semantic mask at the original resolution.
        instance_labels = {}

        for instance_id in np.unique(object_map):
            if instance_id in (0, 255):
                continue

            pixels = class_map[object_map == instance_id]
            valid_labels = np.unique(
                pixels[(pixels >= 1) & (pixels <= 20)]
            )

            if len(valid_labels) != 1:
                raise ValueError(
                    f"{image_id}: instance {instance_id} has "
                    f"unexpected class labels {valid_labels.tolist()}"
                )

            instance_labels[int(instance_id)] = int(valid_labels[0])

        if self.size is not None:
            height, width = self.size

            image = image.resize(
                (width, height), Image.Resampling.BILINEAR
            )
            object_map = np.array(
                Image.fromarray(object_map).resize(
                    (width, height), Image.Resampling.NEAREST
                )
            )
            class_map = np.array(
                Image.fromarray(class_map).resize(
                    (width, height), Image.Resampling.NEAREST
                )
            )

        masks = []
        labels = []
        boxes = []
        instance_ids = []

        for instance_id, class_id in instance_labels.items():
            mask = object_map == instance_id
            ys, xs = np.where(mask)

            # Small instances may disappear when downsampling.
            if xs.size == 0:
                continue

            masks.append(mask)
            labels.append(class_id)
            instance_ids.append(instance_id)

            # XYXY coordinates with exclusive right and bottom boundaries.
            boxes.append([
                xs.min(),
                ys.min(),
                xs.max() + 1,
                ys.max() + 1,
            ])

        height, width = object_map.shape
        num_instances = len(labels)

        if num_instances:
            masks = torch.from_numpy(
                np.stack(masks).astype(np.uint8)
            )
        else:
            masks = torch.zeros(
                (0, height, width), dtype=torch.uint8
            )

        return {
            "image": image,  # PIL RGB image
            "image_id": image_id,
            "masks": masks,  # uint8 [N, H, W], binary masks with values 0/1
            "labels": torch.tensor(
                labels, dtype=torch.int64
            ),  # [N], VOC category IDs 1-20
            "boxes": torch.tensor(
                boxes, dtype=torch.float32
            ).reshape(-1, 4),  # [N, 4]
            "instance_ids": torch.tensor(
                instance_ids, dtype=torch.int64
            ),  # Instance IDs in the original mask
            "area": masks.flatten(1).sum(1).float(),
            "iscrowd": torch.zeros(
                num_instances, dtype=torch.int64
            ),
            "ignore_mask": torch.from_numpy(
                (object_map == 255) | (class_map == 255)
            ),  # bool [H, W], True indicates ignored pixels
        }