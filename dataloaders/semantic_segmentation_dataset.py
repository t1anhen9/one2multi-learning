from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader


class VOC2007Segmentation(Dataset):
    def __init__(self, voc_dir, split="train", size=None):
        """
        voc_dir: Path to VOCdevkit/VOC2007.
        split: train, val, trainval, or test.
        size: Optional (height, width); None preserves original resolution.
        """
        if split not in {"train", "val", "trainval", "test"}:
            raise ValueError(f"Unsupported split: {split}")

        self.root = Path(voc_dir).expanduser()
        self.size = size

        split_file = self.root / "ImageSets" / "Segmentation" / f"{split}.txt"
        if not split_file.is_file():
            raise FileNotFoundError(f"Segmentation split not found: {split_file}")

        self.ids = split_file.read_text().split()
        if not self.ids:
            raise ValueError(f"Empty segmentation split: {split_file}")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        image_path = self.root / "JPEGImages" / f"{image_id}.jpg"
        mask_path = self.root / "SegmentationClass" / f"{image_id}.png"

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        with Image.open(mask_path) as source:
            mask = source.copy()  # Preserve palette indices as class IDs.

        if image.size != mask.size:
            raise ValueError(f"Image/mask dimensions differ: {image_id}")

        if self.size is not None:
            height, width = self.size
            image = image.resize(
                (width, height), Image.Resampling.BILINEAR
            )
            mask = mask.resize(
                (width, height), Image.Resampling.NEAREST
            )

        mask = torch.from_numpy(np.array(mask, dtype=np.int64))

        return {
            "image": image,       # float32 [3, H, W], range [0, 1]
            "mask": mask,         # int64 [H, W], labels 0–20 or 255
            "image_id": image_id,
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--voc-dir", required=True)
    parser.add_argument(
        "--split", default="train",
        choices=["train", "val", "trainval", "test"],
    )
    args = parser.parse_args()

    dataset = VOC2007Segmentation(
        voc_dir=args.voc_dir,
        split=args.split,
        size=(256, 256),  # Equal dimensions allow batching.
    )

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=args.split in {"train", "trainval"},
        num_workers=0,
    )

    batch = next(iter(loader))
    print("Number of images:", len(dataset))
    print("Image shape:", batch["image"].shape)
    print("Mask shape:", batch["mask"].shape)
    print("Mask labels:", torch.unique(batch["mask"]).tolist())