import numpy as np
import torch
import torch.nn.functional as F

from tqdm import tqdm
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from utils.util import select_top_p_labels
from .base_trainer import BaseTrainer
from utils.image_encoder import extract_image_features
from utils.evaluate import compute_iou_precision_recall


class LDAPrototypeTrainer(BaseTrainer):

    def train(self):
        """
        1. Extract DINO features from the few-shot single-label support set.
        2. Fit Regularized LDA using all support features and labels.
        3. Store original support features.
        """

        self.model.cuda()
        self.model.eval()

        num_classes = self.config["dataset"]["num_labels"]

        # --------------------------------------------------
        # Store original DINO features for every class
        # --------------------------------------------------
        features_by_class = [
            [] for _ in range(num_classes)
        ]

        with torch.no_grad():

            for images, labels in tqdm(
                self.train_loader,
                desc="Extracting features",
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

                # ==================================================
                # 1. DINO feature extraction
                # ==================================================
                features = self.extract_features(
                    pixel_values
                )

                # labels:
                # [batch_size, num_classes]
                #
                # training images are single-label
                class_indices = labels.argmax(dim=1)

                # Move to CPU because sklearn runs on CPU
                features = features.cpu()
                class_indices = class_indices.cpu()

                for feature, class_index in zip(
                    features,
                    class_indices,
                ):
                    class_id = class_index.item()

                    features_by_class[
                        class_id
                    ].append(feature)

        self.features_by_class = features_by_class

        # ==================================================
        # 2. Fit Regularized LDA
        # ==================================================
        self.fit_lda()

        return features_by_class


    def extract_features(self, images):
        return extract_image_features(self.model, images, pooling=self.config["model"].get("pooling", "cls"))

    def fit_lda(self):
        """
        Fit Regularized LDA from the few-shot support features.

        Input:
            DINO feature space: [N, D]

        Output:
            LDA discriminative space:
            [N, <= num_classes - 1]
        """

        all_features = []
        all_labels = []

        # --------------------------------------------------
        # Build:
        #
        # X = [all support features]
        # y = [corresponding class IDs]
        # --------------------------------------------------
        for class_id, class_features in enumerate(
            self.features_by_class
        ):

            if len(class_features) == 0:
                continue

            for feature in class_features:

                all_features.append(feature)

                all_labels.append(
                    class_id
                )

        # [N, D]
        X = torch.stack(
            all_features
        ).numpy()

        # [N]
        y = np.asarray(
            all_labels
        )

        print(
            f"DINO support feature shape: {X.shape}"
        )

        print(
            f"Number of LDA classes: "
            f"{len(np.unique(y))}"
        )

        # Optional dimensionality from config
        #
        # None:
        # automatically use <= C - 1 dimensions
        n_components = self.config[
            "val"
        ].get(
            "lda_components",
            None
        )

        # ==================================================
        # Regularized LDA
        # ==================================================
        self.lda = LinearDiscriminantAnalysis(
            solver="eigen",
            shrinkage="auto",
            n_components=n_components,
        )

        # Fit using support features ONLY
        self.lda.fit(
            X,
            y,
        )

        # Just for checking the resulting dimension
        X_lda = self.lda.transform(X)

        print(
            f"LDA feature shape: {X_lda.shape}"
        )


    def project_features(self, features):
        """
        Project DINO features into the LDA discriminative space.

        features:
            torch.Tensor [N, D]

        return:
            torch.Tensor [N, L]
        """

        device = features.device

        # sklearn -> CPU numpy
        X = features.detach().cpu().numpy()

        # ==================================================
        # DINO space -> LDA space
        # ==================================================
        X_lda = self.lda.transform(X)

        # numpy -> torch
        X_lda = torch.from_numpy(
            X_lda
        ).float().to(device)

        return X_lda


    def compute_prototypes(self):
        """
        Compute prototypes AFTER LDA projection.

        DINO:
            feature_i

        becomes:

            LDA(feature_i)

        then:

            prototype_c =
                mean(LDA(feature_i))
        """

        prototypes = []

        for class_id, class_features in enumerate(
            self.features_by_class
        ):

            if len(class_features) == 0:
                raise ValueError(
                    f"Class {class_id} has no "
                    f"support features."
                )

            # ----------------------------------------------
            # [shots, DINO_dim]
            # ----------------------------------------------
            class_features = torch.stack(
                class_features
            ).cuda()

            # ==================================================
            # DINO space -> LDA space
            # ==================================================
            class_features = self.project_features(
                class_features
            )

            # ----------------------------------------------
            # Prototype in LDA space
            # ----------------------------------------------
            if self.config["val"]["prototype"] == "mean":

                prototype = class_features.mean(
                    dim=0
                )

            else:
                raise ValueError(
                    f"Unknown prototype method: "
                    f"{self.config['val']['prototype']}"
                )

            prototypes.append(
                prototype
            )

        # ==================================================
        # [num_classes, lda_dimension]
        # ==================================================
        prototypes = torch.stack(
            prototypes
        )

        # ==================================================
        # Normalize for cosine similarity
        # ==================================================
        if self.config["val"]["normalize"]:

            prototypes = F.normalize(
                prototypes,
                dim=-1,
            )

        self.prototypes = prototypes

        return prototypes


    def generate_iou_precision_recall(
        self,
        dataloader,
    ):

        # ==================================================
        # Prototypes are now in LDA space
        # ==================================================
        prototypes = self.compute_prototypes()

        self.model.eval()

        IoUs = []
        Ps = []
        Rs = []

        with torch.no_grad():

            for batch in tqdm(
                dataloader,
                desc="Processing multi-label images",
                total=len(dataloader),
            ):

                images = batch["image"]

                labels = batch[
                    "labels"
                ].cuda()

                list_labels = [
                    torch.where(row == 1)[0]
                    for row in labels
                ]

                if self.processor is not None:

                    inputs = self.processor(
                        images=images,
                        return_tensors="pt",
                    )

                    pixel_values = inputs[
                        "pixel_values"
                    ]

                else:

                    if isinstance(images, list):
                        raise ValueError(
                            "Processor is None, but validation "
                            "images are PIL images."
                        )

                    pixel_values = images

                pixel_values = pixel_values.cuda()

                # ==================================================
                # 1. Extract DINO features
                # ==================================================
                features = self.extract_features(
                    pixel_values
                )

                # ==================================================
                # 2. Project DINO features into LDA space
                # ==================================================
                features = self.project_features(
                    features
                )

                # ==================================================
                # 3. L2 normalization
                # ==================================================
                if self.config["val"]["normalize"]:

                    features = F.normalize(
                        features,
                        dim=-1,
                    )

                # ==================================================
                # 4. Cosine similarity
                #
                # [B, L] @ [L, C]
                #
                # -> [B, C]
                # ==================================================
                similarity = (
                    features
                    @ prototypes.T
                )

                # ==================================================
                # 5. Multi-label prediction
                # ==================================================
                top_p_results = select_top_p_labels(
                    similarity,
                    top_p=self.config[
                        "val"
                    ]["top_p"],
                    temperature=self.config[
                        "val"
                    ]["temperature"],
                )

                for p, g in zip(
                    top_p_results[0],
                    list_labels,
                ):

                    (
                        iou,
                        precision,
                        recall,
                    ) = compute_iou_precision_recall(
                        predicted_values=p,
                        ground_truth=g,
                        num_classes=self.config[
                            "dataset"
                        ]["num_labels"],
                    )

                    IoUs.append(iou)
                    Ps.append(precision)
                    Rs.append(recall)

        Mean_IoU = torch.tensor(
            IoUs
        ).mean().item()

        Mean_P = torch.tensor(
            Ps
        ).mean().item()

        Mean_R = torch.tensor(
            Rs
        ).mean().item()

        return (
            Mean_IoU,
            Mean_P,
            Mean_R,
        )


    def val(self):

        return self.generate_iou_precision_recall(
            self.val_loader
        )


    def test(self):

        return self.generate_iou_precision_recall(
            self.test_loader
        )