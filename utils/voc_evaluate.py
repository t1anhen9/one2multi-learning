import torch
from torchvision.ops import box_iou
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


def voc_ap(
    recall,
    precision,
    use_07_metric=False,
):
    """
    Compute VOC AP.

    use_07_metric=True:
        VOC2007 original 11-point AP

    use_07_metric=False:
        continuous/interpolated AP
    """

    if use_07_metric:

        ap = 0.0

        for threshold in torch.arange(
            0.0,
            1.1,
            0.1,
        ):

            if torch.any(
                recall >= threshold
            ):

                p = torch.max(
                    precision[
                        recall
                        >= threshold
                    ]
                )

            else:

                p = torch.tensor(
                    0.0
                )

            ap += p.item() / 11.0

        return ap

    # ---------------------------------------------
    # Continuous VOC AP
    # ---------------------------------------------

    mrec = torch.cat(
        [
            torch.tensor([0.0]),
            recall,
            torch.tensor([1.0]),
        ]
    )

    mpre = torch.cat(
        [
            torch.tensor([0.0]),
            precision,
            torch.tensor([0.0]),
        ]
    )

    # Precision envelope
    for i in range(
        len(mpre) - 2,
        -1,
        -1,
    ):
        mpre[i] = torch.maximum(
            mpre[i],
            mpre[i + 1],
        )

    indices = torch.where(
        mrec[1:] != mrec[:-1]
    )[0]

    ap = torch.sum(
        (
            mrec[indices + 1]
            - mrec[indices]
        )
        * mpre[indices + 1]
    )

    return ap.item()


def compute_voc_map(
    predictions,
    targets,
    num_classes=20,
    iou_threshold=0.5,
    use_07_metric=False,
):
    """
    Compute Pascal VOC AP / mAP.

    Dataset label definition:

        0 = background
        1 = aeroplane
        ...
        20 = tvmonitor

    Parameters
    ----------
    predictions:
        list of:

        {
            boxes: [N, 4]
            labels: [N]
            scores: [N]
        }

    targets:
        list of VOC target dictionaries.

    Returns
    -------
    {
        "mAP": ...,
        "AP50": ...,
        "per_class_ap": {...}
    }
    """

    if len(predictions) != len(targets) or not targets:
        raise ValueError("Expected matching, nonempty prediction and target lists.")
    if not 1 <= num_classes <= len(VOC_CLASSES):
        raise ValueError("VOC evaluator requires 1..20 classes.")

    per_class_ap = {}

    # =====================================================
    # Evaluate every VOC class
    # =====================================================

    for class_id in range(
        1,
        num_classes + 1,
    ):

        ground_truth = {}

        num_positive = 0

        # =================================================
        # Build ground truth database
        # =================================================

        for image_index, target in enumerate(
            targets
        ):

            if "image_id" in target:

                image_id = str(
                    target[
                        "image_id"
                    ]
                )

            else:

                image_id = str(
                    image_index
                )

            labels = target[
                "labels"
            ]

            boxes = target[
                "boxes"
            ]

            mask = (
                labels
                == class_id
            )

            class_boxes = boxes[
                mask
            ]

            # -----------------------------------------
            # difficult
            # -----------------------------------------

            if "difficult" in target:

                difficult = target[
                    "difficult"
                ][mask].bool()

            else:

                difficult = torch.zeros(
                    len(class_boxes),
                    dtype=torch.bool,
                )

            detected = torch.zeros(
                len(class_boxes),
                dtype=torch.bool,
            )

            ground_truth[
                image_id
            ] = {
                "boxes":
                    class_boxes,

                "difficult":
                    difficult,

                "detected":
                    detected,
            }

            num_positive += (
                ~difficult
            ).sum().item()

        # =================================================
        # Collect predictions for this class
        # =================================================

        class_predictions = []

        for image_index, (
            prediction,
            target,
        ) in enumerate(
            zip(
                predictions,
                targets,
            )
        ):

            if "image_id" in target:

                image_id = str(
                    target[
                        "image_id"
                    ]
                )

            else:

                image_id = str(
                    image_index
                )

            labels = prediction[
                "labels"
            ]

            mask = (
                labels
                == class_id
            )

            boxes = prediction[
                "boxes"
            ][mask]

            scores = prediction[
                "scores"
            ][mask]

            for box, score in zip(
                boxes,
                scores,
            ):

                class_predictions.append(
                    (
                        image_id,
                        score.item(),
                        box,
                    )
                )

        # ---------------------------------------------
        # No detections
        # ---------------------------------------------

        if len(
            class_predictions
        ) == 0:

            per_class_ap[
                class_id
            ] = 0.0

            continue

        # =================================================
        # Sort predictions by confidence
        # =================================================

        class_predictions.sort(
            key=lambda x: x[1],
            reverse=True,
        )

        num_detections = len(
            class_predictions
        )

        true_positive = torch.zeros(
            num_detections
        )

        false_positive = torch.zeros(
            num_detections
        )

        ignored = torch.zeros(
            num_detections,
            dtype=torch.bool,
        )

        # =================================================
        # Match predictions with GT
        # =================================================

        for detection_index, (
            image_id,
            score,
            predicted_box,
        ) in enumerate(
            class_predictions
        ):

            gt = ground_truth.get(
                image_id
            )

            if gt is None:

                false_positive[
                    detection_index
                ] = 1

                continue

            gt_boxes = gt[
                "boxes"
            ]

            if len(gt_boxes) == 0:

                false_positive[
                    detection_index
                ] = 1

                continue

            # predicted_box:
            # [4]
            #
            # gt_boxes:
            # [N, 4]

            ious = box_iou(
                predicted_box.unsqueeze(
                    0
                ),
                gt_boxes,
            )[0]

            max_iou, max_index = (
                torch.max(
                    ious,
                    dim=0,
                )
            )

            if (
                max_iou.item()
                >= iou_threshold
            ):

                # VOC difficult target:
                #
                # detections matching difficult GT
                # are ignored.
                if gt[
                    "difficult"
                ][max_index]:

                    ignored[
                        detection_index
                    ] = True

                    continue

                # First detection = TP
                if not gt[
                    "detected"
                ][max_index]:

                    true_positive[
                        detection_index
                    ] = 1

                    gt[
                        "detected"
                    ][max_index] = True

                # Duplicate detection = FP
                else:

                    false_positive[
                        detection_index
                    ] = 1

            else:

                false_positive[
                    detection_index
                ] = 1

        # =================================================
        # Remove ignored detections
        # =================================================

        valid = ~ignored

        true_positive = (
            true_positive[
                valid
            ]
        )

        false_positive = (
            false_positive[
                valid
            ]
        )

        # =================================================
        # Precision / Recall
        # =================================================

        true_positive = torch.cumsum(
            true_positive,
            dim=0,
        )

        false_positive = torch.cumsum(
            false_positive,
            dim=0,
        )

        if num_positive > 0:

            recall = (
                true_positive
                / float(
                    num_positive
                )
            )

        else:

            recall = torch.zeros_like(
                true_positive
            )

        precision = (
            true_positive
            / torch.clamp(
                true_positive
                + false_positive,
                min=1e-10,
            )
        )

        ap = voc_ap(
            recall,
            precision,
            use_07_metric=(
                use_07_metric
            ),
        )

        per_class_ap[
            class_id
        ] = ap

    # =====================================================
    # mAP
    # =====================================================

    aps = list(
        per_class_ap.values()
    )

    mean_ap = (
        sum(aps)
        / len(aps)
    )

    # Add readable class names
    per_class_named = {}

    for class_id, ap in (
        per_class_ap.items()
    ):

        class_name = VOC_CLASSES[
            class_id - 1
        ]

        per_class_named[
            class_name
        ] = ap

    return {
        "mAP": mean_ap,
        "AP50": mean_ap,
        "per_class_ap": per_class_named,
    }


def compute_coco_map(predictions, targets, dataset):
    """
    COCO bounding-box evaluation.

    predictions:
        One dictionary per image:
        boxes:  [N, 4], xyxy coordinates in the original image
        labels: [N], internal one-based category labels
        scores: [N], finite scores, which may be raw cosine similarities

    targets:
        Aligned one-to-one with predictions and containing image_id.

    dataset:
        Current dataloader.dataset, providing:
        coco、label_to_category_id

    Evaluate with original COCO annotations, handling iscrowd and area.
    Do not apply NMS or additional score filtering.
    """
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if len(predictions) != len(targets):
        raise ValueError("Prediction and target counts differ.")
    if not targets:
        raise ValueError("No images to evaluate.")

    coco_gt = dataset.coco
    label_mapping = dataset.label_to_category_id

    image_ids = []
    seen_ids = set()
    detections = []

    for prediction, target in zip(predictions, targets):
        image_id = int(target["image_id"])

        if image_id not in coco_gt.imgs:
            raise ValueError(f"Unknown COCO image ID: {image_id}")
        if image_id in seen_ids:
            raise ValueError(f"Duplicate evaluated image ID: {image_id}")

        seen_ids.add(image_id)
        image_ids.append(image_id)

        boxes = torch.as_tensor(
            prediction["boxes"]
        ).detach().cpu().to(torch.float64)

        labels = torch.as_tensor(
            prediction["labels"]
        ).detach().cpu()

        scores = torch.as_tensor(
            prediction["scores"]
        ).detach().cpu().to(torch.float64)

        if boxes.ndim != 2 or boxes.shape[1] != 4:
            raise ValueError("boxes must have shape [N, 4].")

        count = boxes.shape[0]
        if labels.shape != (count,) or scores.shape != (count,):
            raise ValueError("labels and scores must have shape [N].")

        if labels.is_floating_point() or labels.dtype == torch.bool:
            raise TypeError("labels must contain integer IDs.")

        if not torch.isfinite(boxes).all():
            raise ValueError("boxes contain NaN or infinity.")
        if not torch.isfinite(scores).all():
            raise ValueError("scores contain NaN or infinity.")

        for box, label, score in zip(
            boxes.tolist(),
            labels.tolist(),
            scores.tolist(),
        ):
            label = int(label)
            if label not in label_mapping:
                raise ValueError(f"Unknown prediction label: {label}")

            x1, y1, x2, y2 = box
            width = x2 - x1
            height = y2 - y1

            if width <= 0 or height <= 0:
                raise ValueError(
                    f"Invalid predicted box in image {image_id}: {box}"
                )

            detections.append({
                "id": len(detections) + 1,
                "image_id": image_id,
                "category_id": int(label_mapping[label]),
                "bbox": [x1, y1, width, height],
                "score": float(score),
                "area": width * height,
                "iscrowd": 0,
            })

    # Build the prediction COCO object manually to support empty predictions for all images.
    coco_dt = COCO()
    coco_dt.dataset = {
        "images": [coco_gt.imgs[image_id] for image_id in image_ids],
        "categories": list(coco_gt.cats.values()),
        "annotations": detections,
    }
    coco_dt.createIndex()

    evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")

    # Evaluate only the processed images, including images without predictions.
    evaluator.params.imgIds = sorted(image_ids)
    evaluator.params.catIds = sorted(coco_gt.getCatIds())

    # Keep the official default IoU thresholds and maxDets.
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    # precision dimensions: [IoU, Recall, Category, Area, MaxDets]
    precision = evaluator.eval["precision"]
    area_index = evaluator.params.areaRngLbl.index("all")
    max_dets_index = len(evaluator.params.maxDets) - 1
    iou50_index = int(
        np.flatnonzero(
            np.isclose(evaluator.params.iouThrs, 0.5)
        )[0]
    )

    def valid_mean(values):
        values = values[values > -1]
        return float(values.mean()) if values.size else -1.0

    per_class_ap = {}
    per_class_ap50 = {}

    for category_index, category_id in enumerate(
        evaluator.params.catIds
    ):
        name = coco_gt.cats[category_id]["name"]

        per_class_ap[name] = valid_mean(
            precision[
                :, :, category_index, area_index, max_dets_index
            ]
        )
        per_class_ap50[name] = valid_mean(
            precision[
                iou50_index,
                :,
                category_index,
                area_index,
                max_dets_index,
            ]
        )

    stats = evaluator.stats

    return {
        "mAP": float(stats[0]),       # AP@[0.50:0.95]
        "AP50": float(stats[1]),
        "AP75": float(stats[2]),
        "AP_small": float(stats[3]),
        "AP_medium": float(stats[4]),
        "AP_large": float(stats[5]),
        "AR100": float(stats[8]),
        "per_class_ap": per_class_ap,
        "per_class_ap50": per_class_ap50,
    }