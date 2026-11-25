import os
import xml.etree.ElementTree as ET
import torch
from torch.utils.data import Dataset
from PIL import Image
import json
from pathlib import Path
import numpy as np
from pycocotools.coco import COCO



VOC_CLASSES = (
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
)


VOC_CLASS_TO_IDX = {
    class_name: idx + 1
    for idx, class_name in enumerate(VOC_CLASSES)
}

VOC_IDX_TO_CLASS = {
    idx + 1: class_name
    for idx, class_name in enumerate(VOC_CLASSES)
}


class VOCDataset(Dataset):

    def __init__(
        self,
        root,
        image_set="trainval",
        transforms=None,
        keep_difficult=True,
    ):
        """
        Pascal VOC Detection Dataset.

        Args:
            root:
                VOC2007 root directory.

                Example:
                /home/tianheng/datasets/voc/VOCdevkit/VOC2007

            image_set:
                train
                val
                trainval
                test

            transforms:
                detection transforms

            keep_difficult:
                Whether to retain difficult objects
        """

        super().__init__()

        self.root = os.path.expanduser(root)

        self.image_set = image_set

        self.transforms = transforms

        self.keep_difficult = keep_difficult

        self.class_to_idx = VOC_CLASS_TO_IDX

        self.idx_to_class = VOC_IDX_TO_CLASS

        # -------------------------------------------------
        # VOC directory
        # -------------------------------------------------

        self.image_dir = os.path.join(
            self.root,
            "JPEGImages",
        )

        self.annotation_dir = os.path.join(
            self.root,
            "Annotations",
        )

        self.image_set_dir = os.path.join(
            self.root,
            "ImageSets",
            "Main",
        )

        self.split_file = os.path.join(
            self.image_set_dir,
            f"{image_set}.txt",
        )

        # -------------------------------------------------
        # Check directory
        # -------------------------------------------------

        self._check_dataset()

        # -------------------------------------------------
        # Read image ids
        # -------------------------------------------------

        with open(
            self.split_file,
            "r",
        ) as file:

            self.image_ids = [
                line.strip()
                for line in file
                if line.strip()
            ]

        print(
            f"[VOC] image_set={image_set}, "
            f"images={len(self.image_ids)}"
        )

    def _check_dataset(self):

        required_directories = [
            self.image_dir,
            self.annotation_dir,
            self.image_set_dir,
        ]

        for directory in required_directories:

            if not os.path.isdir(directory):

                raise FileNotFoundError(
                    f"VOC directory not found: {directory}"
                )

        if not os.path.isfile(
            self.split_file
        ):

            raise FileNotFoundError(
                f"VOC split file not found: "
                f"{self.split_file}"
            )

    def __len__(self):

        return len(self.image_ids)

    def __getitem__(self, index):

        image_id = self.image_ids[index]

        # -------------------------------------------------
        # Image
        # -------------------------------------------------

        image_path = os.path.join(
            self.image_dir,
            f"{image_id}.jpg",
        )

        if not os.path.exists(image_path):

            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        image = Image.open(
            image_path
        ).convert("RGB")

        # -------------------------------------------------
        # Annotation
        # -------------------------------------------------

        annotation_path = os.path.join(
            self.annotation_dir,
            f"{image_id}.xml",
        )

        if not os.path.exists(
            annotation_path
        ):

            raise FileNotFoundError(
                f"Annotation not found: "
                f"{annotation_path}"
            )

        annotation = self.parse_annotation(
            annotation_path
        )

        boxes = annotation["boxes"]

        labels = annotation["labels"]

        difficult = annotation["difficult"]

        # -------------------------------------------------
        # Convert to torch.Tensor
        # -------------------------------------------------

        boxes = torch.as_tensor(
            boxes,
            dtype=torch.float32,
        ).reshape(-1, 4)

        labels = torch.as_tensor(
            labels,
            dtype=torch.int64,
        )

        difficult = torch.as_tensor(
            difficult,
            dtype=torch.int64,
        )

        # -------------------------------------------------
        # area
        # -------------------------------------------------

        if boxes.shape[0] > 0:

            widths = (
                boxes[:, 2]
                - boxes[:, 0]
            )

            heights = (
                boxes[:, 3]
                - boxes[:, 1]
            )

            area = widths * heights

        else:

            area = torch.zeros(
                (0,),
                dtype=torch.float32,
            )

        # -------------------------------------------------
        # Target
        # -------------------------------------------------

        target = {
            "boxes": boxes,
            "labels": labels,

            # numeric dataset index
            "image_id": torch.tensor(
                [index],
                dtype=torch.int64,
            ),

            # VOC string id
            "image_id": image_id,

            "area": area,

            "iscrowd": torch.zeros(
                (len(boxes),),
                dtype=torch.int64,
            ),

            "difficult": difficult,

            "original_size": torch.tensor(
                [
                    image.height,
                    image.width,
                ],
                dtype=torch.int64,
            ),
        }

        # -------------------------------------------------
        # Transform
        # -------------------------------------------------

        if self.transforms is not None:

            image, target = self.transforms(
                image,
                target,
            )

        return image, target

    def parse_annotation(
        self,
        annotation_path,
    ):

        tree = ET.parse(
            annotation_path
        )

        root = tree.getroot()

        boxes = []
        labels = []
        difficult_list = []

        for obj in root.findall(
            "object"
        ):

            # ---------------------------------------------
            # class
            # ---------------------------------------------

            class_node = obj.find(
                "name"
            )

            if class_node is None:
                continue

            class_name = (
                class_node.text
                .lower()
                .strip()
            )

            if class_name not in (
                self.class_to_idx
            ):
                continue

            # ---------------------------------------------
            # difficult
            # ---------------------------------------------

            difficult_node = obj.find(
                "difficult"
            )

            if difficult_node is None:
                difficult = 0
            else:
                difficult = int(
                    difficult_node.text
                )

            if (
                not self.keep_difficult
                and difficult == 1
            ):
                continue

            # ---------------------------------------------
            # bbox
            # ---------------------------------------------

            bbox_node = obj.find(
                "bndbox"
            )

            if bbox_node is None:
                continue

            xmin = float(
                bbox_node.find(
                    "xmin"
                ).text
            )

            ymin = float(
                bbox_node.find(
                    "ymin"
                ).text
            )

            xmax = float(
                bbox_node.find(
                    "xmax"
                ).text
            )

            ymax = float(
                bbox_node.find(
                    "ymax"
                ).text
            )

            xmin -= 1
            ymin -= 1

            # ---------------------------------------------
            # Validate bbox
            # ---------------------------------------------

            if xmax <= xmin:
                continue

            if ymax <= ymin:
                continue

            boxes.append(
                [
                    xmin,
                    ymin,
                    xmax,
                    ymax,
                ]
            )

            labels.append(
                self.class_to_idx[
                    class_name
                ]
            )

            difficult_list.append(
                difficult
            )

        return {
            "boxes": boxes,
            "labels": labels,
            "difficult": difficult_list,
        }

    def get_class_name(
        self,
        label,
    ):

        label = int(label)

        if label == 0:
            return "background"

        return self.idx_to_class[
            label
        ]




class COCODataset(Dataset):
    def __init__(
        self,
        image_dir,
        annotation_files,
        class_mapping_file,
        task="object_detection",
    ):
        """
        task:
            object_detection
            semantic_segmentation
            instance_segmentation

        Labels:
            0: background
            1-80: Ordered according to the synthetic training categories
            255: Ignored semantic segmentation pixels
        """
        valid_tasks = {
            "object_detection",
            "semantic_segmentation",
            "instance_segmentation",
        }
        if task not in valid_tasks:
            raise ValueError(f"Unsupported task: {task}")

        self.task = task
        self.image_dir = Path(image_dir).expanduser()
        self.ignore_index = 255
        self.num_classes = 81

        if not self.image_dir.is_dir():
            raise FileNotFoundError(self.image_dir)

        if isinstance(annotation_files, (str, Path)):
            annotation_files = [annotation_files]

        if not annotation_files:
            raise ValueError("annotation_files cannot be empty.")

        # Merge annotations in memory without writing server files.
        images = {}
        annotations = {}
        categories = None

        for annotation_file in annotation_files:
            with open(annotation_file, encoding="utf-8") as file:
                data = json.load(file)

            if "annotations" not in data:
                raise ValueError(
                    f"No ground-truth annotations: {annotation_file}"
                )

            current_categories = {
                item["id"]: item for item in data["categories"]
            }
            if categories is None:
                categories = current_categories
            elif categories != current_categories:
                raise ValueError("Category definitions differ between files.")

            for item in data["images"]:
                if item["id"] in images:
                    raise ValueError(f"Duplicate image ID: {item['id']}")
                images[item["id"]] = item

            for item in data["annotations"]:
                if item["id"] in annotations:
                    raise ValueError(
                        f"Duplicate annotation ID: {item['id']}"
                    )
                annotations[item["id"]] = item

        if not images:
            raise ValueError("The dataset is empty.")

        for annotation in annotations.values():
            if annotation["image_id"] not in images:
                raise ValueError(
                    f"Unknown image ID in annotation {annotation['id']}"
                )

        self.coco = COCO()
        self.coco.dataset = {
            "images": list(images.values()),
            "annotations": list(annotations.values()),
            "categories": list(categories.values()),
        }
        self.coco.createIndex()
        self.ids = sorted(images)

        # Use exactly the same category order as the synthetic training set.
        with open(class_mapping_file, encoding="utf-8") as file:
            training_mapping = json.load(file)

        if (
            len(training_mapping) != 80
            or any(type(v) is not int for v in training_mapping.values())
            or set(training_mapping.values()) != set(range(80))
        ):
            raise ValueError("Training class indices must be exactly 0–79.")

        category_names = {item["name"] for item in categories.values()}
        if len(categories) != 80 or category_names != set(training_mapping):
            raise ValueError("COCO categories do not match training classes.")

        self.classes = tuple(
            name for name, index in sorted(
                training_mapping.items(),
                key=lambda item: item[1],
            )
        )
        self.class_to_idx = {
            name: index + 1 for name, index in training_mapping.items()
        }
        self.category_id_to_label = {
            category_id: self.class_to_idx[item["name"]]
            for category_id, item in categories.items()
        }
        self.label_to_category_id = {
            label: category_id
            for category_id, label in self.category_id_to_label.items()
        }

    def __len__(self):
        return len(self.ids)

    def _decode_mask(self, annotation, height, width):
        mask = np.asarray(
            self.coco.annToMask(annotation), dtype=bool
        )
        if mask.shape != (height, width):
            raise ValueError(
                f"Invalid mask dimensions: annotation {annotation['id']}"
            )
        return mask

    def __getitem__(self, index):
        image_id = self.ids[index]
        info = self.coco.imgs[image_id]

        with Image.open(self.image_dir / info["file_name"]) as source:
            image = source.convert("RGB")

        height, width = image.height, image.width
        if (height, width) != (info["height"], info["width"]):
            raise ValueError(f"Image dimensions differ: {info['file_name']}")

        annotations = self.coco.imgToAnns[image_id]

        target = {
            "image_id": str(image_id),
            "image_id": image_id,
            "original_size": torch.tensor(
                [height, width], dtype=torch.int64
            ),
        }

        if self.task == "semantic_segmentation":
            semantic = np.zeros((height, width), dtype=np.int64)
            conflict = np.zeros((height, width), dtype=bool)
            crowd_region = np.zeros((height, width), dtype=bool)

            for annotation in annotations:
                mask = self._decode_mask(annotation, height, width)

                if annotation.get("iscrowd", 0):
                    crowd_region |= mask
                    continue

                label = self.category_id_to_label[
                    annotation["category_id"]
                ]

                # Merge same-category overlaps and ignore cross-category overlaps.
                conflict |= (
                    mask & (semantic != 0) & (semantic != label)
                )
                semantic[mask & (semantic == 0)] = label

            semantic[conflict | crowd_region] = self.ignore_index
            target["mask"] = torch.from_numpy(semantic)

            return image, target

        boxes = []
        labels = []
        masks = []
        areas = []
        crowds = []
        annotation_ids = []

        for annotation in annotations:
            x, y, w, h = map(float, annotation["bbox"])

            if not np.isfinite([x, y, w, h]).all():
                raise ValueError(f"Invalid bbox: {annotation['id']}")
            if w <= 0 or h <= 0:
                continue

            if self.task == "instance_segmentation":
                mask = self._decode_mask(annotation, height, width)
                if not mask.any():
                    # A subpixel COCO polygon can rasterize to zero pixels.
                    # Skip all fields together, preserving instance alignment.
                    import warnings
                    warnings.warn(
                        f"Skipping empty instance mask: annotation {annotation['id']}, "
                        f"image {image_id}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue
                masks.append(mask)

            # COCO: zero-based xywh -> xyxy, with no subtraction of 1.
            boxes.append([x, y, x + w, y + h])
            labels.append(
                self.category_id_to_label[annotation["category_id"]]
            )
            areas.append(float(annotation["area"]))
            crowds.append(int(annotation.get("iscrowd", 0)))
            annotation_ids.append(int(annotation["id"]))

        target.update({
            "boxes": torch.tensor(
                boxes, dtype=torch.float32
            ).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "area": torch.tensor(areas, dtype=torch.float32),
            "iscrowd": torch.tensor(crowds, dtype=torch.int64),
            "annotation_ids": torch.tensor(
                annotation_ids, dtype=torch.int64
            ),
        })

        if self.task == "instance_segmentation":
            target["masks"] = (
                torch.from_numpy(np.stack(masks).astype(np.uint8))
                if masks
                else torch.zeros((0, height, width), dtype=torch.uint8)
            )

        return image, target