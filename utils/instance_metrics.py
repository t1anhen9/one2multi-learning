"""COCO mask AP preserving empty prediction and empty-GT images."""
import contextlib
import io
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mask_utils


class MaskAveragePrecision:
    def __init__(self):
        self.reset()

    def reset(self):
        self.images = []
        self.targets = []
        self.predictions = []
        self.classes = set()

    def update(self, predictions, targets):
        for prediction, target in zip(predictions, targets):
            image_id = len(self.images)
            height, width = target["masks"].shape[-2:]
            self.images.append({"id": image_id, "height": height, "width": width})
            for sample, destination, is_prediction in (
                (prediction, self.predictions, True), (target, self.targets, False)
            ):
                for index, (mask, label) in enumerate(zip(sample["masks"], sample["labels"])):
                    category = int(label)
                    self.classes.add(category)
                    rle = mask_utils.encode(np.asfortranarray(mask.cpu().numpy(), dtype=np.uint8))
                    annotation = {
                        "id": len(destination) + 1, "image_id": image_id,
                        "category_id": category, "segmentation": rle,
                        "area": float(mask_utils.area(rle)),
                        "iscrowd": 0,
                    }
                    if is_prediction:
                        annotation["score"] = float(sample["scores"][index])
                    else:
                        if "area" in sample:
                            annotation["area"] = float(sample["area"][index])
                        if "iscrowd" in sample:
                            annotation["iscrowd"] = int(sample["iscrowd"][index])
                    destination.append(annotation)

    def compute(self):
        classes = sorted(self.classes)
        categories = [{"id": value, "name": str(value)} for value in classes]
        with contextlib.redirect_stdout(io.StringIO()):
            gt, pred = COCO(), COCO()
            for coco, annotations in ((gt, self.targets), (pred, self.predictions)):
                coco.dataset = {"images": self.images, "categories": categories, "annotations": annotations}
                coco.createIndex()
            if classes:
                evaluator = COCOeval(gt, pred, iouType="segm")
                evaluator.params.imgIds = [image["id"] for image in self.images]
                evaluator.params.catIds = classes
                evaluator.evaluate()
                evaluator.accumulate()
                evaluator.summarize()
                stats = evaluator.stats
                precision = evaluator.eval["precision"]
                per_class = []
                for index in range(len(classes)):
                    values = precision[:, :, index, 0, -1]
                    values = values[values >= 0]
                    per_class.append(float(values.mean()) if values.size else -1.0)
            else:
                stats, per_class = [-1.0] * 12, []
        names = ("map", "map_50", "map_75", "map_small", "map_medium", "map_large",
                 "mar_1", "mar_10", "mar_100", "mar_small", "mar_medium", "mar_large")
        result = {name: torch.tensor(float(value)) for name, value in zip(names, stats)}
        result["classes"] = torch.tensor(classes, dtype=torch.long)
        result["map_per_class"] = torch.tensor(per_class, dtype=torch.float32)
        return result
