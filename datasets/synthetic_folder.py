import os
import torch

from PIL import Image
from torch.utils.data import Dataset
import json
from torchvision import transforms


class SyntheticImageFolder(Dataset):
    """
    Synthetic single-label images for multi-label classification.

    Directory:

    root/
        class1/
            0.png
            1.png
            ...
        class2/
            0.png
            ...

    shots:
        1  -> use 0.png
        5  -> use 0-4.png
        10 -> use 0-9.png
    """

    def __init__(
        self,
        config
    ):

        data_root = config["dataset"]["train"]["data_root"]
        dataset_name = config["dataset"]["name"]
        background = config["dataset"]["train"]["background"]
        background_str = "with_background" if background else "without_background"

        # root directory
        self.root = os.path.join(
            data_root,
            dataset_name,
            background_str
        )

        # transform type
        # resize and crop para
        resize = config["dataset"]["scale_size"]
        corp_size = config["dataset"]["crop_size"]

        if config['dataset']['transform_type'] == "NONE":
            self.transform = None
        elif config['dataset']['transform_type'] == "default":

            self.transform = transforms.Compose([
                transforms.Resize(
                    (resize)
                ),
                transforms.CenterCrop(
                    (corp_size)
                ),
                transforms.ToTensor(),

                transforms.Normalize(
                    (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
                )
            ])
        else:
            raise ValueError(
                f"Unknown transform type: {config['dataset']['transform_type']}"
            )

        # shots for training
        self.shots = config["dataset"]["train"]["shots"]

        # load class_to_idx mapping
        class_to_idx_path = config["dataset"]["train"]["class_to_idx"]
        with open(
            class_to_idx_path
        ) as f:
            self.class_to_idx = json.load(f)

        # index -> class name
        self.classes = [
            k for k, v in sorted(
                self.class_to_idx.items(),
                key=lambda x: x[1]
            )
        ]

        self.samples = []

        self._load_samples()

        print(
            f"Loaded {len(self.samples)} images "
            f"({self.shots}-shot)"
        )

    def _load_samples(self):

        for cls in self.classes:

            class_dir = os.path.join(
                self.root,
                cls
            )

            if not os.path.exists(class_dir):
                print(
                    f"Warning: {class_dir} not found"
                )
                continue

            # only png images
            images = [
                f for f in os.listdir(class_dir)
                if f.endswith(
                    (".png", ".jpg", ".jpeg")
                )
            ]

            # sort according to image index
            images.sort(
                key=lambda x: int(
                    os.path.splitext(x)[0]
                )
            )

            # select first K images
            selected_images = images[:self.shots]

            for img in selected_images:

                img_path = os.path.join(
                    class_dir,
                    img
                )

                label = self.class_to_idx[cls]

                self.samples.append(
                    (
                        img_path,
                        label
                    )
                )

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        img_path, label = self.samples[index]

        image = Image.open(
            img_path
        ).convert("RGB")

        if self.transform:
            image = self.transform(image)

        # convert single label to multi-hot
        target = torch.zeros(
            len(self.classes),
            dtype=torch.float32
        )

        target[label] = 1.0

        return image, target
