from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class VOC2007InstanceSegmentation(Dataset):
    def __init__(self, voc_dir, split="train", size=None):
        """
        voc_dir: VOCdevkit/VOC2007 的路径。
        split: train、val、trainval 或 test。
        size: 可选 (height, width) None 保留原始尺寸。

        返回 PIL 图像，与现有 semantic segmentation 代码保持一致。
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

        # 保留 PNG 的调色板索引，不要转换成 RGB。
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

        # 实例编号不等于类别编号。
        # 在原始分辨率下，通过语义掩码确定每个实例的类别。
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

            # 小实例可能在缩小图像时消失。
            if xs.size == 0:
                continue

            masks.append(mask)
            labels.append(class_id)
            instance_ids.append(instance_id)

            # XYXY，右边界和下边界采用不包含端点的坐标。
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
            "image": image,  # PIL RGB 图像
            "image_id": image_id,
            "masks": masks,  # uint8 [N, H, W]，0/1 二值掩码
            "labels": torch.tensor(
                labels, dtype=torch.int64
            ),  # [N]，VOC 类别编号 1–20
            "boxes": torch.tensor(
                boxes, dtype=torch.float32
            ).reshape(-1, 4),  # [N, 4]
            "instance_ids": torch.tensor(
                instance_ids, dtype=torch.int64
            ),  # 原始掩码中的实例编号
            "area": masks.flatten(1).sum(1).float(),
            "iscrowd": torch.zeros(
                num_instances, dtype=torch.int64
            ),
            "ignore_mask": torch.from_numpy(
                (object_map == 255) | (class_map == 255)
            ),  # bool [H, W]，True 表示忽略区域
        }