import torch
import numpy as np
from .instance_metrics import MaskAveragePrecision


def merge_masks(masks, results):
    height, width = masks.shape[1:]

    prediction = np.zeros((height, width), dtype=np.int64)
    best_scores = np.full((height, width), -np.inf)

    for result in results:
        mask = np.asarray(
            masks[result["mask_index"]], dtype=bool
        )
        score = result["score"]
        voc_label = result["label"] + 1

        update = mask & (score > best_scores)
        prediction[update] = voc_label
        best_scores[update] = score

    return prediction


def compute_iou_precision_recall(
    ground_truth,
    predicted_values,
    num_classes,
    cls_num_pre=None,
    end_token=None,
    skip_first_token=False,
):
    """
    计算单张图片的 Precision、Recall 和 IoU。

    Args:
        ground_truth:
            一维真实类别索引，例如 tensor([1, 3, 7])

        predicted_values:
            一维预测类别索引，例如 tensor([1, 2, 7])

        num_classes:
            类别总数。有效类别范围为
            [0, num_classes - 1]

        cls_num_pre:
            可选，最多保留多少个预测类别

        end_token:
            可选，预测序列的结束 token

        skip_first_token:
            如果预测序列包含 BOS token，则设为 True

    Returns:
        iou, precision, recall
    """

    if ground_truth.ndim != 1:
        raise ValueError(
            "ground_truth must be a 1D tensor "
            "for one image."
        )

    if predicted_values.ndim != 1:
        raise ValueError(
            "predicted_values must be a 1D tensor "
            "for one image."
        )

    predicted_values = predicted_values.reshape(-1)

    # 只有自回归序列存在 BOS token 时才跳过第一个
    if skip_first_token:
        predicted_values = (
            predicted_values[1:]
        )

    # 限制预测类别数量
    if cls_num_pre is not None:
        predicted_values = predicted_values[
            :int(cls_num_pre)
        ]

    # 遇到结束 token 后停止
    if end_token is not None:
        end_positions = torch.where(
            predicted_values == end_token
        )[0]

        if end_positions.numel() > 0:
            predicted_values = predicted_values[
                :end_positions[0].item()
            ]

    # 只保留有效类别
    ground_truth_mask = (
        (ground_truth >= 0)
        & (ground_truth < num_classes)
    )

    prediction_mask = (
        (predicted_values >= 0)
        & (predicted_values < num_classes)
    )

    ground_truth_set = set(
        ground_truth[
            ground_truth_mask
        ].detach().cpu().tolist()
    )

    prediction_set = set(
        predicted_values[
            prediction_mask
        ].detach().cpu().tolist()
    )

    if not ground_truth_set and not prediction_set:
        return 1.0, 1.0, 1.0

    if not ground_truth_set or not prediction_set:
        return 0.0, 0.0, 0.0

    intersection = len(
        ground_truth_set
        & prediction_set
    )

    union = len(
        ground_truth_set
        | prediction_set
    )

    precision = (
        intersection
        / len(prediction_set)
    )

    recall = (
        intersection
        / len(ground_truth_set)
    )

    iou = intersection / union

    return iou, precision, recall


class SemanticSegmentationEvaluator:
    def __init__(self, num_classes, ignore_index=255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        # Rows: ground truth; columns: prediction.
        self.confusion = np.zeros(
            (self.num_classes, self.num_classes),
            dtype=np.int64,
        )

    @staticmethod
    def _to_numpy(value):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        return np.asarray(value)

    def update(self, prediction, target):
        """
        prediction and target: integer label maps with matching shapes.
        Accepts [H, W] or [B, H, W].
        """
        prediction = self._to_numpy(prediction)
        target = self._to_numpy(target)

        if prediction.shape != target.shape:
            raise ValueError(
                f"Shape mismatch: {prediction.shape} vs {target.shape}"
            )

        if (
            not np.issubdtype(prediction.dtype, np.integer)
            or not np.issubdtype(target.dtype, np.integer)
        ):
            raise TypeError("Prediction and target must contain integer IDs.")

        valid = target != self.ignore_index
        prediction = prediction[valid].astype(np.int64)
        target = target[valid].astype(np.int64)

        n = self.num_classes

        if (
            np.any((prediction < 0) | (prediction >= n))
            or np.any((target < 0) | (target >= n))
        ):
            raise ValueError(f"Valid class IDs must be between 0 and {n - 1}.")

        indices = target * n + prediction

        self.confusion += np.bincount(
            indices,
            minlength=n * n,
        ).reshape(n, n)

    def compute(self):
        matrix = self.confusion.astype(np.float64)

        if matrix.sum() == 0:
            raise ValueError("No valid pixels were evaluated.")

        correct = np.diag(matrix)
        gt_count = matrix.sum(axis=1)
        pred_count = matrix.sum(axis=0)
        union = gt_count + pred_count - correct

        per_class_iou = np.divide(
            correct,
            union,
            out=np.full(self.num_classes, np.nan),
            where=union > 0,
        )

        per_class_accuracy = np.divide(
            correct,
            gt_count,
            out=np.full(self.num_classes, np.nan),
            where=gt_count > 0,
        )

        return {
            "miou": float(np.nanmean(per_class_iou)),
            "pixel_accuracy": float(correct.sum() / matrix.sum()),
            "mean_class_accuracy": float(
                np.nanmean(per_class_accuracy)
            ),
            "per_class_iou": per_class_iou.tolist(),
            "per_class_accuracy": per_class_accuracy.tolist(),
        }


class InstanceSegmentationEvaluator:
    def __init__(self, num_classes, mask_threshold=0.5):
        """
        num_classes: 包括背景 VOC 为 21。
        mask_threshold: 将预测概率掩码转换为二值掩码的阈值。

        类别编号沿用你的 VOC loader 1 20 背景 0 不作为实例。
        使用 COCO 风格 mask AP 不是 VOC2007 的 11-point AP。
        """
        self.num_classes = num_classes
        self.mask_threshold = mask_threshold

        self.metric = MaskAveragePrecision()
        self.reset()

    def reset(self):
        self.metric.reset()
        self.num_images = 0

    @staticmethod
    def _to_tensor(value):
        return torch.as_tensor(value).detach().cpu()

    def _prepare(self, sample, is_prediction):
        masks = self._to_tensor(sample["masks"])

        # 支持 [N, 1, H, W]，例如 Mask R-CNN 的输出。
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks[:, 0]

        if masks.ndim != 3:
            raise ValueError(
                f"Expected masks [N, H, W], got {tuple(masks.shape)}"
            )

        if not torch.isfinite(masks).all():
            raise ValueError("Masks contain NaN or infinity.")

        if is_prediction:
            # 输入应为二值掩码或概率；logits 请先执行 sigmoid()。
            masks = masks > self.mask_threshold
        else:
            if not ((masks == 0) | (masks == 1)).all():
                raise ValueError("Ground-truth masks must be binary.")
            masks = masks.bool()

        labels = self._to_tensor(sample["labels"])

        if labels.ndim != 1 or len(labels) != len(masks):
            raise ValueError("labels must have shape [N], matching masks.")

        if labels.is_floating_point() or labels.dtype == torch.bool:
            raise TypeError("labels must contain integer class IDs.")

        labels = labels.long()
        if ((labels < 1) | (labels >= self.num_classes)).any():
            raise ValueError(
                f"Instance class IDs must be 1–{self.num_classes - 1}."
            )

        result = {
            "masks": masks,
            # 内部使用从 0 开始的类别编号。
            "labels": labels - 1,
        }

        if is_prediction:
            scores = self._to_tensor(sample["scores"]).float()

            if scores.ndim != 1 or len(scores) != len(masks):
                raise ValueError("scores must have shape [N], matching masks.")

            if not torch.isfinite(scores).all():
                raise ValueError("scores must be finite.")

            result["scores"] = scores

        if not is_prediction and "area" in sample:
            area = self._to_tensor(sample["area"]).float()
            if area.shape != labels.shape or not torch.isfinite(area).all() or (area < 0).any():
                raise ValueError("area must be finite, nonnegative and have shape [N].")
            result["area"] = area

        if not is_prediction and "iscrowd" in sample:
            iscrowd = self._to_tensor(sample["iscrowd"])
            if (
                iscrowd.shape != labels.shape
                or not ((iscrowd == 0) | (iscrowd == 1)).all()
            ):
                raise ValueError("iscrowd must have shape [N] and values 0/1.")
            result["iscrowd"] = iscrowd.long()

        return result

    def update(self, prediction, target):
        """
        支持单张图片的字典，或一批图片的字典列表。

        prediction:
            masks:  [N, H, W] 或 [N, 1, H, W]
            labels: [N]，VOC 类别编号 1–20
            scores: [N]，每个预测实例的置信度

        target:
            masks:       [M, H, W]，二值真实实例掩码
            labels:      [M]，VOC 类别编号 1–20
            ignore_mask: [H, W]，可选，True 表示忽略区域
            iscrowd:     [M]，可选

        N 和 M 可以不同，包括 0。
        空掩码仍需保持 [0, H, W] 的形状。
        """
        predictions = (
            [prediction] if isinstance(prediction, dict) else list(prediction)
        )
        targets = [target] if isinstance(target, dict) else list(target)

        if len(predictions) != len(targets):
            raise ValueError("Prediction and target batch sizes differ.")

        prepared_predictions = []
        prepared_targets = []

        for pred_sample, target_sample in zip(predictions, targets):
            pred = self._prepare(pred_sample, is_prediction=True)
            gt = self._prepare(target_sample, is_prediction=False)

            if pred["masks"].shape[1:] != gt["masks"].shape[1:]:
                raise ValueError("Prediction and target image sizes differ.")

            if "ignore_mask" in target_sample:
                ignore = self._to_tensor(
                    target_sample["ignore_mask"]
                ).bool()

                if ignore.shape != gt["masks"].shape[1:]:
                    raise ValueError("ignore_mask must have shape [H, W].")

                # 自定义 VOC void 处理：两侧均排除忽略像素。
                pred["masks"] = pred["masks"] & ~ignore.unsqueeze(0)
                gt["masks"] = gt["masks"] & ~ignore.unsqueeze(0)
                gt["area"] = gt["masks"].flatten(1).sum(1).float()

                # 完全位于忽略区域的预测不计入评估。
                original_masks = self._prepare(
                    pred_sample, is_prediction=True
                )["masks"]
                originally_nonempty = original_masks.flatten(1).any(1)
                still_nonempty = pred["masks"].flatten(1).any(1)
                keep = ~originally_nonempty | still_nonempty
                pred = {key: value[keep] for key, value in pred.items()}

            # 去掉没有有效像素的 GT，例如缩放后消失的实例。
            keep_gt = gt["masks"].flatten(1).any(1)
            gt = {key: value[keep_gt] for key, value in gt.items()}

            prepared_predictions.append(pred)
            prepared_targets.append(gt)

        if prepared_predictions:
            self.metric.update(prepared_predictions, prepared_targets)
            self.num_images += len(prepared_predictions)

    def compute(self):
        if self.num_images == 0:
            raise ValueError("No images were evaluated.")

        result = self.metric.compute()

        classes = result["classes"].reshape(-1)
        per_class_ap = result.get("map_per_class")

        if per_class_ap is None:
            per_class_ap = torch.full(
                classes.shape,
                -1.0,
                dtype=torch.float32,
            )
        else:
            per_class_ap = per_class_ap.reshape(-1)

        return {
            "map": float(result["map"]),
            "map_50": float(result["map_50"]),
            "map_75": float(result["map_75"]),
            "mar_100": float(result["mar_100"]),
            **{key: float(result[key]) for key in (
                "map_small", "map_medium", "map_large", "mar_1", "mar_10",
                "mar_small", "mar_medium", "mar_large",
            )},
            "per_class_ap": per_class_ap.tolist(),
            "classes": (classes + 1).tolist(),
        }