import torch
import torch.nn.functional as F
from tqdm import tqdm
from utils.image_encoder import extract_image_features
from .base_trainer import BaseTrainer


class Prototype_MLIC_Trainer(BaseTrainer):
    SHOTS = (1, 5, 10)

    def _progress_label(self, stage):
        dataset = self.config["dataset"]["name"]
        encoder = self.config["model"]["encoder"].rsplit("/", 1)[-1]
        background = "with-bg" if self.config["dataset"]["train"]["background"] else "without-bg"
        method = self.config["val"].get("method", "image")
        return f"[MLIC][{dataset}][{stage}] {encoder} {method} 1/5/10-shot {background}"

    @torch.no_grad()
    def train(self):
        """
        Compute 1/5/10-shot prototypes from ordered support features.

        Each prototype averages the first k features of its class.
        """

        from torch.utils.data import SequentialSampler
        if not isinstance(self.train_loader.sampler, SequentialSampler):
            raise ValueError("MLIC needs a sequential support loader for fixed 1/5/10-shot subsets.")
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
            self.model,
            images,
            pooling=self.config["model"].get("pooling", "cls"),
        )

    def compute_prototypes(self):
        missing = [i for i, features in enumerate(self.features_by_class) if len(features) < 10]
        if missing:
            raise ValueError(f"MLIC requires 10 support images per class; insufficient classes: {missing}")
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

    @staticmethod
    def _top_p_metrics(similarity, labels, top_p_values, temperature):
        """Per-image IoU/P/R for all thresholds, with one sort per shot/batch."""
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero")
        if not top_p_values or any(not 0 < p <= 1 for p in top_p_values):
            raise ValueError("top_p must be in (0, 1]")
        probabilities = F.softmax(similarity / temperature, dim=-1)
        probabilities, indices = probabilities.sort(dim=-1, descending=True)
        cumulative_before = probabilities.cumsum(dim=-1) - probabilities
        thresholds = similarity.new_tensor(top_p_values)[:, None, None]
        selected = cumulative_before.unsqueeze(0) < thresholds
        # Work in sorted class order; scattering predictions is unnecessary.
        truth = (labels == 1).gather(1, indices).unsqueeze(0)
        intersection = (selected & truth).sum(dim=-1).double()
        predicted_count = selected.sum(dim=-1)
        target_count = truth.sum(dim=-1)
        union = predicted_count + target_count - intersection
        iou = intersection / union.clamp_min(1)
        precision = intersection / predicted_count.clamp_min(1)
        recall = intersection / target_count.clamp_min(1)
        both_empty = (predicted_count == 0) & (target_count == 0)
        # Match the original Python division followed by float32 metric storage.
        return torch.stack([
            torch.where(both_empty, 1.0, value)
            for value in (iou, precision, recall)
        ], dim=-1).float()

    def generate_iou_precision_recall(self, dataloader, top_p_by_shot, split="eval"):
        self.model.eval()

        thresholds = {shots: list(dict.fromkeys(top_p_by_shot[shots])) for shots in self.SHOTS}
        metric_batches = {shots: [] for shots in self.SHOTS}

        with torch.no_grad():
            for batch in tqdm(
                dataloader,
                desc=self._progress_label(split),
                total=len(dataloader),
            ):
                images = batch["image"]
                labels = batch["labels"].cuda()

                if self.processor is not None:
                    # images is a list of PIL images
                    inputs = self.processor(
                        images=images,
                        return_tensors="pt",
                    )
                    pixel_values = inputs["pixel_values"]

                else:
                    # Dataset transform should return a batched tensor
                    if isinstance(images, list):
                        raise ValueError(
                            "Processor is None, but validation "
                            "images are PIL images."
                        )

                    pixel_values = images

                pixel_values = pixel_values.cuda()

                # [batch_size, feature_dimension]
                features = self.extract_features(
                    pixel_values
                )

                if self.config["val"]["normalize"]:
                    features = F.normalize(features, dim=-1)
                    
                for shots, prototypes in self.prototypes_by_shot.items():
                    similarity = features @ prototypes.T
                    values = self._top_p_metrics(
                        similarity, labels, thresholds[shots],
                        self.config["val"]["temperature"],
                    )
                    # One small transfer per shot/batch, rather than per image/threshold.
                    metric_batches[shots].append(values.cpu())

        results = {}
        for shots, batches in metric_batches.items():
            values = torch.cat(batches, dim=1) if batches else torch.empty(len(thresholds[shots]), 0, 3)
            results[shots] = {
                top_p: tuple(values[i, :, j].contiguous().mean().item() for j in range(3))
                for i, top_p in enumerate(thresholds[shots])
            }
        return results

    def val(self, top_p_values):
        return self.generate_iou_precision_recall(
            self.val_loader, {shots: top_p_values for shots in self.SHOTS}, split="val"
        )

    def test(self, best_top_p_by_shot):
        results = self.generate_iou_precision_recall(
            self.test_loader,
            {shots: [best_top_p_by_shot[shots]] for shots in self.SHOTS},
            split="test",
        )
        return {shots: candidates[best_top_p_by_shot[shots]]
                for shots, candidates in results.items()}
