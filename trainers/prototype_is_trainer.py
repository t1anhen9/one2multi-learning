from collections import deque
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from utils.maskcut_cpu import generate_masks_worker, init_maskcut_worker
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from utils.voc_evaluate import VOC_CLASSES
import torch
import torch.nn.functional as F
from tqdm import tqdm
from .base_trainer import BaseTrainer
from utils.image_encoder import extract_image_features
from utils.maskcut_builder import build_maskcut_generator
from utils.voc_evaluate import compute_voc_map
from utils.roi_generator import generate_rois, reduce_rois
from utils.maskcut_generator import MaskCutGenerator, save_maskcut_results
from utils.evaluate import merge_masks, InstanceSegmentationEvaluator
from PIL import Image
import cv2
from torchvision.ops import batched_nms
import numpy as np
import hashlib
import json
from pathlib import Path
import random
import inspect
import os
import tempfile
import zipfile




class Prototype_IS_Trainer(BaseTrainer):
    SHOTS = (1, 5, 10)

    def _progress_label(self, stage):
        dataset = self.config["dataset"]["name"]
        encoder = self.config["model"]["encoder"].rsplit("/", 1)[-1]
        background = "with-bg" if self.config["dataset"]["train"]["background"] else "without-bg"
        method = self.config["val"].get("method", "mask")
        return f"[IS][{dataset}][{stage}] {encoder} {method} 1/5/10-shot {background}"

    def train(self):
        """
        Compute 1/5/10-shot prototypes for every class.

        Each prototype averages the first k support features for its class.
        """

        from torch.utils.data import SequentialSampler
        if not isinstance(self.train_loader.sampler, SequentialSampler):
            raise ValueError("IS needs a sequential support loader for fixed 1/5/10-shot subsets.")

        self.model.cuda()
        self.mask_generator = build_maskcut_generator(
            self.config, self.model, self.processor
        )

        self.model.cuda()
        self.model.eval()

        num_classes = self.config["dataset"]["num_labels"]

        # Index corresponds to class ID
        features_by_class = [
            [] for _ in range(num_classes)
        ]

        with torch.no_grad():

            for images, labels in tqdm(
                self.train_loader,
                desc=self._progress_label("support"),
                total=len(self.train_loader),
            ):

                labels = labels.cuda()

                if self.processor is not None:
                    inputs = self.processor(
                        images=images,
                        return_tensors="pt",
                    )
                    pixel_values = inputs["pixel_values"]
                else:
                    if isinstance(images, list):
                        raise ValueError(
                            "Processor is None, but training "
                            "images are PIL images."
                        )

                    pixel_values = images

                pixel_values = pixel_values.cuda()
                # --------------------------------
                # 1. Extract image features
                # --------------------------------
                features = self.extract_features(pixel_values)

                # Labels are one-hot: [batch_size, num_classes]
                class_indices = labels.argmax(dim=1)

                # Move raw features to CPU before saving
                features = features.cpu()
                class_indices = class_indices.cpu()

                for feature, class_index in zip(
                    features,
                    class_indices,
                ):
                    class_id = class_index.item()
                    features_by_class[class_id].append(feature)

        self.features_by_class = features_by_class
        self.compute_prototypes()

        return features_by_class

    def extract_features(self, images):
        return extract_image_features(
            self.model, images,
            pooling=self.config["model"].get("pooling", "cls"),
        )

    def compute_prototypes(self):
        missing = [i for i, features in enumerate(self.features_by_class) if len(features) < 10]
        if missing:
            raise ValueError(f"IS requires 10 support images per class; insufficient classes: {missing}")
        if self.config["val"]["prototype"] != "mean":
            raise ValueError(f"Unknown prototype method: {self.config['val']['prototype']}")
        self.prototypes_by_shot = {}
        for shots in self.SHOTS:
            prototypes = torch.stack([
                torch.stack(features[:shots]).mean(dim=0)
                for features in self.features_by_class
            ]).cuda()
            if self.config["val"]["normalize"]:
                prototypes = F.normalize(prototypes, dim=-1)
            self.prototypes_by_shot[shots] = prototypes
        self.prototypes = self.prototypes_by_shot[10]

    @torch.no_grad()
    def classify_rois(self, image, rois, roi_batch_size=32):
        """
        image: Original BGR image
        rois: [(x, y, w, h), ...]
        """
        if roi_batch_size <= 0:
            raise ValueError("roi_batch_size must be greater than zero")

        if len(rois) == 0:
            return []

        self.model.eval()

        image = Image.fromarray(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        )

        results = []

        for start in range(0, len(rois), roi_batch_size):
            # Use the remaining proposals when fewer than roi_batch_size remain.
            batch_rois = rois[start:start + roi_batch_size]

            crops = [
                image.crop((x, y, x + w, y + h))
                for x, y, w, h in batch_rois
            ]

            pixels = self.processor(
                images=crops,
                return_tensors="pt",
            )["pixel_values"].to(self.prototypes.device)

            # Reuse the existing feature extraction method.
            features = self.extract_features(pixels)

            if self.config["val"]["normalize"]:
                features = F.normalize(features, dim=-1)

            similarity = features @ self.prototypes.T
            scores, labels = similarity.max(dim=-1)

            for box, label, score in zip(
                batch_rois,
                labels.cpu().tolist(),
                scores.cpu().tolist(),
            ):
                results.append({
                    "box": box,       # (x, y, w, h)
                    "label": label,   # Category index corresponding to the prototype
                    "score": score,   # Similarity
                })

        return results

    @torch.no_grad()
    def evaluate(self, dataloader, split):
        self.model.eval()
        evaluators = {
            shots: InstanceSegmentationEvaluator(self.config["dataset"]["num_labels"] + 1)
            for shots in self.SHOTS
        }

        preview_probability = float(
            self.config["maskcut"].get("visualization_probability", 0.05)
        )
        if not 0 <= preview_probability <= 1:
            raise ValueError("visualization_probability must be between 0 and 1.")

        with self._maskcut_pool() as mask_pool:
            for images, targets in tqdm(
                dataloader,
                desc=self._progress_label(split),
                total=len(dataloader),
            ):
                prepared = self.prepare_mask_batch(images, targets, split, mask_pool)
                for (image, masks), target in zip(prepared, targets):
                    if random.random() < preview_probability:
                        fig = visualize_instances(
                            image=image,
                            masks=target["masks"],
                            title=f"Ground truth: {target['image_id']}",
                        )

                        output_dir = Path(self.config.get("_run_directory", "outputs")) / "instance" / self.config["dataset"]["name"] / split
                        output_dir.mkdir(parents=True, exist_ok=True)

                        fig.savefig(
                            output_dir / f"{target['image_id']}.png",
                            dpi=150,
                            bbox_inches="tight",
                        )
                        plt.close(fig)

                    # Save mask previews with the configured probability.
                    if random.random() < preview_probability:
                        save_maskcut_results(
                            image,
                            masks,
                            output_dir=Path(self.config.get("_run_directory", "outputs")) / "maskcut" / self.config["dataset"]["name"] / split,
                            image_id=target["image_id"],
                        )


                    results = self.classify_masks(
                        image, masks,
                        mask_batch_size=self.config["maskcut"].get("mask_batch_size", 32),
                    )

                    height, width = target["masks"].shape[-2:]

                    for shots, shot_results in results.items():
                        if shot_results:
                            pred_masks = torch.stack([
                                torch.as_tensor(
                                    masks[result["mask_index"]],
                                    dtype=torch.bool,
                                ).detach().cpu()
                                for result in shot_results
                            ])

                            if pred_masks.shape[1:] != (height, width):
                                raise ValueError(
                                    f"Prediction/GT mask size mismatch: "
                                    f"{tuple(pred_masks.shape[1:])} vs {(height, width)}"
                                )

                            prediction = {
                                "masks": pred_masks,
                                "labels": torch.tensor(
                                    [
                                        int(result["label"]) + 1
                                        for result in shot_results
                                    ],
                                    dtype=torch.int64,
                                ),
                                "scores": torch.tensor(
                                    [float(result["score"]) for result in shot_results],
                                    dtype=torch.float32,
                                ),
                            }
                        else:
                            prediction = {
                                "masks": torch.zeros(
                                    (0, height, width),
                                    dtype=torch.bool,
                                ),
                                "labels": torch.empty(0, dtype=torch.int64),
                                "scores": torch.empty(0, dtype=torch.float32),
                            }

                        # Update once per image, including images without predictions.
                        evaluators[shots].update(prediction, target)

        return {shots: evaluator.compute() for shots, evaluator in evaluators.items()}

    def val(self):
        return self.evaluate(self.val_loader, split="val")

    def test(self):
        return self.evaluate(self.test_loader, split="test")

    def get_cached_rois(self, image, image_id, split):
        config = self.config["roi"]
        dataset_name = self.config["dataset"]["name"]

        # All parameters that affect the generated/filtered ROIs.
        params = {
            "mode": config["mode"],
            "max_side": config["max_side"],
            "max_rois": config["max_rois"],
            "min_area_ratio": config.get("min_area_ratio", 0.001),
            "max_area_ratio": config.get("max_area_ratio", 0.8),
            "max_aspect_ratio": config.get("max_aspect_ratio", 5.0),
            "iou_threshold": config.get("iou_threshold", 0.8),
        }

        if params["mode"] not in ("fast", "quality"):
            raise ValueError("ROI mode must be fast or quality")
        if params["max_side"] < 0 or params["max_rois"] <= 0:
            raise ValueError("Invalid max_side or max_rois")

        # Different parameters produce different cache directories.
        signature = hashlib.sha256(
            json.dumps(params, sort_keys=True).encode()
        ).hexdigest()[:16]

        folder_name = (
            f"{params['mode']}"
            f"_side{params['max_side']}"
            f"_rois{params['max_rois']}"
            f"_{signature}"
        )

        cache_dir = (
            Path(config.get("cache_dir", "cache/rois"))
            / dataset_name
            / split
            / folder_name
        )
        cache_dir.mkdir(parents=True, exist_ok=True)

        # Hash the image ID to make a safe filename.
        image_id = str(image_id)
        image_key = hashlib.sha256(image_id.encode()).hexdigest()
        cache_path = cache_dir / f"{image_key}.json"

        image_shape = list(image.shape[:2])

        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))

                if (
                    cached["image_id"] == image_id
                    and cached["image_shape"] == image_shape
                    and cached["params"] == params
                ):
                    return cached["boxes"]
            except (OSError, ValueError, KeyError):
                pass  # Regenerate an unreadable or incomplete cache.

        rois = generate_rois(
            image,
            mode=params["mode"],
            max_side=params["max_side"],
        )

        rois = reduce_rois(
            rois,
            image.shape,
            min_area_ratio=params["min_area_ratio"],
            max_area_ratio=params["max_area_ratio"],
            max_aspect_ratio=params["max_aspect_ratio"],
            iou_threshold=params["iou_threshold"],
            max_rois=params["max_rois"],
        )

        # Convert NumPy integers into JSON-compatible Python integers.
        rois = [[int(value) for value in box] for box in rois]

        cache_path.write_text(
            json.dumps({
                "image_id": image_id,
                "image_shape": image_shape,
                "params": params,
                "box_format": "xywh",
                "boxes": rois,
            }),
            encoding="utf-8",
        )

        return rois

    @torch.no_grad()
    def classify_masks(self, image, masks, mask_batch_size=32):
        """
        image:
            Original RGB PIL image or OpenCV BGR NumPy image.

        masks:
            Binary masks of shape [N, H, W], matching the original image size.

        returns:
            [
                {
                    "mask_index": Original mask index,
                    "box": (x, y, w, h),
                    "label": Category index corresponding to the prototype,
                    "score": Similarity,
                },
                ...
            ]
        """
        if mask_batch_size <= 0:
            raise ValueError("mask_batch_size must be greater than zero")

        if len(masks) == 0:
            return {shots: [] for shots in self.SHOTS}

        self.model.eval()

        if isinstance(image, Image.Image):
            image = image.convert("RGB")
        else:
            image = Image.fromarray(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            )

        if isinstance(masks, torch.Tensor):
            masks = masks.detach().cpu().numpy()

        masks = np.asarray(masks, dtype=bool)
        rgb = np.array(image)

        if masks.ndim != 3 or masks.shape[1:] != rgb.shape[:2]:
            raise ValueError("masks must have shape [N, H, W] and match the original image size")

        results = {shots: [] for shots in self.SHOTS}

        for start in range(0, len(masks), mask_batch_size):
            batch_masks = masks[start:start + mask_batch_size]

            crops = []
            boxes = []
            mask_indices = []

            for offset, mask in enumerate(batch_masks):
                ys, xs = np.where(mask)

                # Skip empty masks.
                if len(xs) == 0:
                    continue

                x1 = int(xs.min())
                y1 = int(ys.min())
                x2 = int(xs.max()) + 1
                y2 = int(ys.max()) + 1

                # Crop the bounding rectangle of the mask.
                crop = rgb[y1:y2, x1:x2].copy()
                crop_mask = mask[y1:y2, x1:x2]

                # Keep original pixels inside the mask and fill the outside with black.
                crop[~crop_mask] = 0

                crops.append(Image.fromarray(crop))
                boxes.append((x1, y1, x2 - x1, y2 - y1))
                mask_indices.append(start + offset)

            if not crops:
                continue

            pixels = self.processor(
                images=crops,
                return_tensors="pt",
            )["pixel_values"].to(self.prototypes.device)

            # Reuse the existing feature extraction method.
            features = self.extract_features(pixels)

            if self.config["val"]["normalize"]:
                features = F.normalize(features, dim=-1)

            for shots, prototypes in self.prototypes_by_shot.items():
                similarity = features @ prototypes.T
                scores, labels = similarity.max(dim=-1)
                for mask_index, box, label, score in zip(
                    mask_indices, boxes, labels.cpu().tolist(), scores.cpu().tolist(),
                ):
                    results[shots].append({
                        "mask_index": mask_index, "box": box,
                        "label": label, "score": score,
                    })

        return results

    def _mask_cache_context(self, image, image_id, split):
        """Return the RGB image, cache path and validation metadata."""
        if not isinstance(image, Image.Image):
            raise TypeError("Expected a PIL image.")

        generator = self.mask_generator
        config = self.config.get("maskcut", {})
        image = image.convert("RGB")
        rgb = np.asarray(image)
        image_shape = list(rgb.shape[:2])
        image_id = str(image_id)

        # Use the generator's effective parameters rather than separate defaults.
        params = {
            "encoder": generator.encoder_name,
            "fixed_size": generator.fixed_size,
            "tau": generator.tau,
            "min_area_ratio": generator.min_area_ratio,
            "use_crf": generator.use_crf,
            "crf_min_iou": generator.crf_min_iou,
            "feature_type": generator.feature_type,
        }

        # Preserve legacy DINO cache keys; MAE uses ordered, unmasked tokens.
        if generator.encoder_type != "dino":
            params["encoder_type"] = generator.encoder_type
            params["feature_extraction_version"] = "full_ordered_tokens_v1"

        # Keep the existing cache key for the original default algorithm.
        # Non-default settings absent from the old key must use a distinct key.
        extra_parameters = {
            name: getattr(generator, name)
            for name, default in (
                ("epsilon", 1e-5),
                ("crf_iterations", 10),
                ("crf_foreground_prob", 0.9),
            )
            if getattr(generator, name) != default
        }
        if extra_parameters:
            params["extra_parameters"] = extra_parameters

        signature = hashlib.sha256(
            json.dumps(params, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]

        folder_name = (
            f"{generator.feature_type}"
            f"_size{generator.fixed_size}"
            f"_tau{generator.tau}"
            f"_crf{int(generator.use_crf)}"
            f"_{signature}"
        )

        cache_dir = (
            Path(config.get("cache_dir", "cache/maskcut"))
            / self.config["dataset"]["name"]
            / split
            / folder_name
        )
        cache_dir.mkdir(parents=True, exist_ok=True)

        # Use a new cache file if the image content changes for the same ID.
        image_hash = hashlib.sha256(rgb.tobytes()).hexdigest()
        image_key = hashlib.sha256(
            json.dumps([image_id, image_shape, image_hash]).encode("utf-8")
        ).hexdigest()
        cache_path = cache_dir / f"{image_key}.npz"

        metadata = {
            "image_id": image_id,
            "image_shape": image_shape,
            "image_sha256": image_hash,
            "params": params,
        }

        return image, cache_path, metadata

    @staticmethod
    def _load_mask_cache(cache_path, metadata):
        if not cache_path.exists():
            return None
        try:
            with np.load(cache_path, allow_pickle=False) as cached:
                saved_metadata = json.loads(cached["metadata"].item())
                masks = cached["masks"]
                if (
                    saved_metadata == metadata
                    and masks.dtype == np.bool_
                    and masks.ndim == 3
                    and list(masks.shape[1:]) == metadata["image_shape"]
                ):
                    return masks.copy()
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            pass
        return None

    @staticmethod
    def _save_mask_cache(cache_path, metadata, masks):
        masks = np.asarray(masks)
        if (
            masks.dtype != np.bool_
            or masks.ndim != 3
            or list(masks.shape[1:]) != metadata["image_shape"]
        ):
            raise ValueError("Expected boolean masks [N, H, W].")
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=cache_path.parent, suffix=".npz", delete=False
            ) as handle:
                temporary_path = Path(handle.name)
                np.savez_compressed(
                    handle, masks=masks,
                    metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
                )
            os.replace(temporary_path, cache_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def get_cached_masks(self, image, image_id, split):
        image, path, metadata = self._mask_cache_context(image, image_id, split)
        masks = self._load_mask_cache(path, metadata)
        if masks is None:
            masks = self.mask_generator(image)
            self._save_mask_cache(path, metadata, masks)
        return masks

    @contextmanager
    def _maskcut_pool(self):
        config = self.config["maskcut"]
        workers = int(config.get("cpu_workers", 4))
        cpu_threads = int(config.get("cpu_threads", 1))
        if workers < 1 or cpu_threads < 1:
            raise ValueError("MaskCut cpu_workers and cpu_threads must be positive.")
        # spawn avoids inheriting an initialized CUDA context via fork.
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=init_maskcut_worker,
            initargs=(cpu_threads,),
        ) as pool:
            yield pool

    @torch.no_grad()
    def prepare_mask_batch(self, images, targets, split, pool):
        if len(images) != len(targets):
            raise ValueError("Images and targets must have matching lengths.")
        config = self.config["maskcut"]
        feature_batch_size = int(config.get("feature_batch_size", 2))
        max_pending = int(config.get("max_pending", 2 * int(config.get("cpu_workers", 4))))
        if feature_batch_size < 1 or max_pending < 1:
            raise ValueError("feature_batch_size and max_pending must be positive.")
        feature_batch_size = min(feature_batch_size, max_pending)
        prepared = [None] * len(images)
        missing = []
        for index, (image, target) in enumerate(zip(images, targets)):
            if isinstance(image, np.ndarray):
                image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            image, path, metadata = self._mask_cache_context(
                image, str(target["image_id"]), split
            )
            cached = self._load_mask_cache(path, metadata)
            if cached is not None:
                prepared[index] = (image, cached)
            else:
                missing.append((index, image, path, metadata))
        if not missing:
            return prepared
        if pool is None:
            raise ValueError("A CPU process pool is required for uncached masks.")

        pending = deque()
        parameters = self.mask_generator.cpu_parameters()

        def finish_one():
            index, image, path, metadata, future = pending.popleft()
            masks = future.result()
            self._save_mask_cache(path, metadata, masks)
            prepared[index] = (image, masks)

        try:
            for start in range(0, len(missing), feature_batch_size):
                group = missing[start:start + feature_batch_size]
                while pending and len(pending) + len(group) > max_pending:
                    finish_one()
                # Only the main process touches the GPU model and its hook.
                features, grid_size = self.mask_generator.extract_patch_features_batch(
                    [item[1] for item in group]
                )
                for (index, image, path, metadata), feature in zip(group, features):
                    future = pool.submit(
                        generate_masks_worker,
                        np.array(image, dtype=np.uint8, copy=True),
                        feature, grid_size, parameters,
                    )
                    pending.append((index, image, path, metadata, future))
            while pending:
                finish_one()
        finally:
            for *_, future in pending:
                future.cancel()
        return prepared


def visualize_instances(image, masks, alpha=0.45, title=None):
    # Support PIL images and image tensors of shape [C, H, W].
    # Image tensors must be in [0, 1] or [0, 255], not normalized feature ranges.
    if torch.is_tensor(image):
        image = image.detach().cpu().numpy()
        image = np.moveaxis(image, 0, -1)

    image = np.asarray(image)
    image = image.astype(np.float32)
    if image.max() > 1:
        image /= 255.0
    image = np.clip(image, 0, 1)

    if torch.is_tensor(masks):
        masks = masks.detach().cpu().numpy()
    elif isinstance(masks, (list, tuple)):
        masks = [
            mask.detach().cpu().numpy()
            if torch.is_tensor(mask) else np.asarray(mask)
            for mask in masks
        ]
        masks = np.stack(masks) if masks else np.empty(
            (0, *image.shape[:2])
        )

    masks = np.asarray(masks)

    # Also support a single [H, W] mask or masks of shape [N, 1, H, W].
    if masks.ndim == 2:
        masks = masks[None]
    elif masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]

    if masks.ndim != 3 or masks.shape[1:] != image.shape[:2]:
        raise ValueError(
            f"Expected masks [N, H, W] matching image "
            f"{image.shape[:2]}, got {masks.shape}"
        )

    masks = masks > 0.5
    rng = np.random.default_rng(42)
    colors = rng.uniform(0.2, 1.0, size=(len(masks), 3))
    overlay = image.copy()

    for mask, color in zip(masks, colors):
        overlay[mask] = (
            (1 - alpha) * overlay[mask] + alpha * color
        )

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(overlay)

    for instance_id, mask in enumerate(masks, start=1):
        ys, xs = np.where(mask)
        if xs.size == 0:
            continue

        # Place the index at an interior mask pixel near its center.
        center = np.argmin(
            (xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2
        )
        ax.text(
            xs[center],
            ys[center],
            str(instance_id),
            color="white",
            fontsize=11,
            ha="center",
            va="center",
            bbox=dict(facecolor="black", alpha=0.6, pad=2),
        )

    ax.set_title(title or f"{len(masks)} instances")
    ax.axis("off")
    fig.tight_layout()
    return fig
