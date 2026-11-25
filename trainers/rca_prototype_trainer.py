import numpy as np
import torch
import torch.nn.functional as F

from tqdm import tqdm
from sklearn.decomposition import PCA
from metric_learn import RCA

from utils.util import select_top_p_labels
from .base_trainer import BaseTrainer
from utils.image_encoder import extract_image_features
from utils.evaluate import compute_iou_precision_recall


class RCAPrototypeTrainer(BaseTrainer):

    def train(self):
        """
        Pipeline:

        support image
            -> DINO feature
            -> collect features by class
            -> PCA fit
            -> RCA fit
            -> prototype in PCA+RCA space
        """

        self.model.cuda()
        self.model.eval()

        num_classes = self.config["dataset"]["num_labels"]

        features_by_class = [
            [] for _ in range(num_classes)
        ]

        # ============================================
        # 1. Extract DINO support features
        # ============================================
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

                    pixel_values = inputs[
                        "pixel_values"
                    ]

                else:

                    if isinstance(images, list):
                        raise ValueError(
                            "Processor is None, but training "
                            "images are PIL images."
                        )

                    pixel_values = images

                pixel_values = pixel_values.cuda()

                # ----------------------------------------
                # DINO feature
                # ----------------------------------------
                features = self.extract_features(
                    pixel_values
                )

                # single-label support
                # labels: [B, num_classes]
                class_indices = labels.argmax(dim=1)

                # save on CPU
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

        # ============================================
        # 2. Fit PCA + RCA
        # ============================================
        self.fit_rca()

        return features_by_class


    def extract_features(self, images):
        return extract_image_features(self.model, images, pooling=self.config["model"].get("pooling", "cls"))

    def fit_rca(self):
        """
        Fit:

            DINO
              ->
            PCA
              ->
            RCA

        PCA is used first to avoid singular covariance
        in the high-dimensional few-shot setting.
        """

        all_features = []
        chunks = []

        # ============================================
        # Build support feature matrix
        # ============================================
        for class_id, class_features in enumerate(
            self.features_by_class
        ):

            if len(class_features) == 0:
                continue

            for feature in class_features:

                all_features.append(
                    feature
                )

                # same class -> same chunk ID
                chunks.append(
                    class_id
                )

        # [N, D]
        X = torch.stack(
            all_features
        ).numpy()

        # [N]
        chunks = np.asarray(
            chunks,
            dtype=np.int64,
        )

        # ============================================
        # 1. PCA
        # ============================================

        pca_components = self.config[
            "val"
        ].get(
            "pca_components",
            32,
        )

        # PCA dimension must not exceed:
        # min(num_samples, feature_dim)
        max_pca_components = min(
            X.shape[0],
            X.shape[1],
        )

        if pca_components > max_pca_components:

            print(
                f"Warning: pca_components="
                f"{pca_components} is too large. "
                f"Use {max_pca_components} instead."
            )

            pca_components = max_pca_components

        self.pca = PCA(
            n_components=pca_components,
            whiten=False,
            random_state=0,
        )

        X_pca = self.pca.fit_transform(
            X
        )

        # ============================================
        # 2. RCA
        # ============================================

        rca_components = self.config[
            "val"
        ].get(
            "rca_components",
            None,
        )

        if (
            rca_components is not None
            and rca_components > X_pca.shape[1]
        ):
            rca_components = X_pca.shape[1]

        self.rca = RCA(
            n_components=rca_components
        )

        self.rca.fit(
            X_pca,
            chunks,
        )

        X_rca = self.rca.transform(
            X_pca
        )

        if np.isnan(X_rca).any():

            raise ValueError(
                "RCA output contains NaN. "
                "Try reducing pca_components, "
                "for example 16 or 32."
            )

        if np.isinf(X_rca).any():

            raise ValueError(
                "RCA output contains Inf."
            )


    def project_features(self, features):
        """
        Project features:

            DINO
              ->
            PCA
              ->
            RCA

        Input:
            [N, DINO_dim]

        Output:
            [N, RCA_dim]
        """

        device = features.device

        X = (
            features
            .detach()
            .cpu()
            .numpy()
        )

        # ============================================
        # DINO -> PCA
        # ============================================
        X = self.pca.transform(
            X
        )

        # ============================================
        # PCA -> RCA
        # ============================================
        X = self.rca.transform(
            X
        )

        if np.isnan(X).any():

            raise ValueError(
                "Projected RCA feature contains NaN."
            )

        if np.isinf(X).any():

            raise ValueError(
                "Projected RCA feature contains Inf."
            )

        X = torch.from_numpy(
            X
        ).float().to(device)

        return X


    def compute_prototypes(self):
        """
        Compute prototype in PCA + RCA space.

        prototype_c =
            mean(
                RCA(
                    PCA(
                        DINO(x_i)
                    )
                )
            )
        """

        prototypes = []

        for class_id, class_features in enumerate(
            self.features_by_class
        ):

            if len(class_features) == 0:

                raise ValueError(
                    f"Class {class_id} has "
                    f"no support features."
                )

            # ----------------------------------------
            # [shots, DINO_dim]
            # ----------------------------------------
            class_features = torch.stack(
                class_features
            ).cuda()

            # ========================================
            # DINO -> PCA -> RCA
            # ========================================
            class_features = self.project_features(
                class_features
            )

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

        # [num_classes, RCA_dim]
        prototypes = torch.stack(
            prototypes
        )

        # ============================================
        # Normalize prototype for cosine similarity
        # ============================================
        if self.config["val"]["normalize"]:

            prototypes = F.normalize(
                prototypes,
                dim=-1,
            )

        if torch.isnan(prototypes).any():

            raise ValueError(
                "Prototype contains NaN."
            )

        if torch.isinf(prototypes).any():

            raise ValueError(
                "Prototype contains Inf."
            )

        self.prototypes = prototypes

        return prototypes


    def generate_iou_precision_recall(
        self,
        dataloader,
    ):

        # ============================================
        # Prototypes in RCA space
        # ============================================
        prototypes = self.compute_prototypes()

        self.model.eval()

        IoUs = []
        Ps = []
        Rs = []

        with torch.no_grad():

            for batch_idx, batch in enumerate(
                tqdm(
                    dataloader,
                    desc="Processing multi-label images",
                    total=len(dataloader),
                )
            ):

                images = batch[
                    "image"
                ]

                labels = batch[
                    "labels"
                ].cuda()

                list_labels = [
                    torch.where(row == 1)[0]
                    for row in labels
                ]

                # ====================================
                # Image preprocessing
                # ====================================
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
                            "Processor is None, but "
                            "validation images are PIL images."
                        )

                    pixel_values = images

                pixel_values = pixel_values.cuda()

                # ====================================
                # 1. DINO feature
                # ====================================
                features = self.extract_features(
                    pixel_values
                )

                # ====================================
                # 2. PCA + RCA
                # ====================================
                features = self.project_features(
                    features
                )

                # ====================================
                # 3. Normalize
                # ====================================
                if self.config["val"]["normalize"]:

                    features = F.normalize(
                        features,
                        dim=-1,
                    )

                # ====================================
                # 4. Cosine similarity
                # ====================================
                similarity = (
                    features
                    @ prototypes.T
                )

                if torch.isnan(similarity).any():

                    raise ValueError(
                        "Similarity contains NaN."
                    )

                if torch.isinf(similarity).any():

                    raise ValueError(
                        "Similarity contains Inf."
                    )


                # ====================================
                # 5. Multi-label selection
                # ====================================
                top_p_results = select_top_p_labels(
                    similarity,
                    top_p=self.config[
                        "val"
                    ]["top_p"],
                    temperature=self.config[
                        "val"
                    ]["temperature"],
                )

                # ====================================
                # 6. Evaluation
                # ====================================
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

                    IoUs.append(
                        iou
                    )

                    Ps.append(
                        precision
                    )

                    Rs.append(
                        recall
                    )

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