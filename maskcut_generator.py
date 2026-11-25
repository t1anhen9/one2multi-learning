import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from scipy.linalg import eigh
from transformers import ViTImageProcessor, ViTModel

import pydensecrf.densecrf as dcrf
from pydensecrf.utils import unary_from_softmax


def refine_mask_crf(
    image,
    mask,
    iterations=10,
    foreground_prob=0.9,
):
    """
    Refine a binary mask using the original RGB image.

    Args:
        image: PIL image.
        mask: Boolean array [H, W].
        iterations: Number of CRF inference iterations.
        foreground_prob: Confidence assigned to the coarse mask.

    Returns:
        Boolean array [H, W].
    """
    rgb = np.array(
        image.convert("RGB"),
        dtype=np.uint8,
        copy=True,
        order="C",
    )
    mask = np.asarray(mask, dtype=bool)

    if mask.shape != rgb.shape[:2]:
        raise ValueError("Image and mask dimensions must match.")

    if not 0.5 < foreground_prob < 1.0:
        raise ValueError("foreground_prob must be in (0.5, 1).")

    if iterations < 1:
        raise ValueError("iterations must be positive.")

    if not mask.any() or mask.all():
        return mask.copy()

    height, width = mask.shape

    foreground = np.where(
        mask,
        foreground_prob,
        1.0 - foreground_prob,
    ).astype(np.float32)

    probabilities = np.stack(
        [1.0 - foreground, foreground],
        axis=0,
    )

    unary = np.ascontiguousarray(
        unary_from_softmax(probabilities),
        dtype=np.float32,
    )

    crf = dcrf.DenseCRF2D(width, height, 2)
    crf.setUnaryEnergy(unary)

    crf.addPairwiseGaussian(
        sxy=3,
        compat=3,
    )
    crf.addPairwiseBilateral(
        sxy=50,
        srgb=10,
        rgbim=rgb,
        compat=5,
    )

    result = np.asarray(
        crf.inference(iterations),
        dtype=np.float32,
    ).reshape(2, height, width)

    return result.argmax(axis=0) == 1


class MaskCutGenerator:
    """
    DINO attention keys + adaptive normalized cuts + optional DenseCRF.

    Input:
        Original RGB PIL image.

    Output:
        Boolean NumPy array [N, original_height, original_width].

    Masks are class-agnostic: they do not contain VOC category IDs.

    The stopping threshold is applied BEFORE CRF refinement.
    """

    def __init__(
        self,
        model,
        processor,
        fixed_size=320,
        tau=0.2,
        min_area_ratio=0.01,
        epsilon=1e-5,
        use_crf=True,
        crf_iterations=10,
        crf_foreground_prob=0.9,
        crf_min_iou=0.5,
    ):
        self.model = model
        self.processor = processor
        self.fixed_size = fixed_size
        self.tau = tau
        self.min_area_ratio = min_area_ratio
        self.epsilon = epsilon

        self.use_crf = use_crf
        self.crf_iterations = crf_iterations
        self.crf_foreground_prob = crf_foreground_prob
        self.crf_min_iou = crf_min_iou

        patch_size = model.config.patch_size

        if isinstance(patch_size, (tuple, list)):
            if len(patch_size) != 2 or patch_size[0] != patch_size[1]:
                raise ValueError("Only square patches are supported.")
            patch_size = patch_size[0]

        self.patch_size = int(patch_size)

        if (
            not isinstance(fixed_size, int)
            or fixed_size < 2 * self.patch_size
            or fixed_size % self.patch_size != 0
        ):
            raise ValueError(
                "fixed_size must be divisible by patch_size "
                "and at least twice patch_size."
            )

        if not 0 <= tau < 1:
            raise ValueError("tau must be in [0, 1).")

        if not 0 < min_area_ratio <= 1:
            raise ValueError("min_area_ratio must be in (0, 1].")

        if not 0 < epsilon < 1:
            raise ValueError("epsilon must be in (0, 1).")

        if not isinstance(crf_iterations, int) or crf_iterations < 1:
            raise ValueError("crf_iterations must be a positive integer.")

        if not 0.5 < crf_foreground_prob < 1:
            raise ValueError("crf_foreground_prob must be in (0.5, 1).")

        if not 0 <= crf_min_iou <= 1:
            raise ValueError("crf_min_iou must be in [0, 1].")

        # Final attention layer's key projection.
        self.key_layer = self.model.layers[-1].attention.k_proj

    @torch.no_grad()
    def _extract_patch_features(self, image):
        resized = image.resize(
            (self.fixed_size, self.fixed_size),
            Image.Resampling.LANCZOS,
        )

        # Input remains PIL RGB. Processor rescales and normalizes it.
        pixels = self.processor(
            images=resized,
            do_resize=False,
            return_tensors="pt",
        )["pixel_values"]

        expected_shape = (self.fixed_size, self.fixed_size)
        if tuple(pixels.shape[-2:]) != expected_shape:
            raise ValueError("Processor unexpectedly changed image size.")

        parameter = next(self.model.parameters())
        pixels = pixels.to(
            device=parameter.device,
            dtype=parameter.dtype,
        )

        captured = {}

        def capture_keys(module, inputs, output):
            captured["keys"] = output.detach()

        handle = self.key_layer.register_forward_hook(capture_keys)
        was_training = self.model.training

        try:
            self.model.eval()
            self.model(
                pixel_values=pixels,
                interpolate_pos_encoding=True,
            )
        finally:
            handle.remove()
            self.model.train(was_training)

        if "keys" not in captured:
            raise RuntimeError("Failed to capture DINO key features.")

        # Exclude CLS:
        # [1, 1 + patches, D] -> [patches, D].
        features = (
            captured["keys"][0, 1:, :]
            .float()
            .cpu()
            .numpy()
            .copy()
        )

        grid_size = self.fixed_size // self.patch_size

        if features.shape[0] != grid_size**2:
            raise ValueError("Unexpected number of patch features.")

        if not np.isfinite(features).all():
            raise ValueError("DINO features contain NaN or infinity.")

        norms = np.linalg.norm(features, axis=1, keepdims=True)
        features /= np.maximum(norms, 1e-12)

        return features, grid_size

    def _normalized_cut(self, features, covered, grid_size):
        available = ~covered.reshape(-1)

        if available.sum() < 2:
            return None

        # Suppress regions accepted during earlier iterations.
        working = features.copy()
        working[~available] = 0.0

        similarity = working @ working.T

        affinity = np.where(
            similarity > self.tau,
            1.0,
            self.epsilon,
        ).astype(np.float64)
        del similarity

        # Uniform off-diagonal affinities give no useful partition.
        upper = affinity[np.triu_indices(affinity.shape[0], k=1)]
        if upper.size == 0 or upper.min() == upper.max():
            return None
        del upper

        degree = affinity.sum(axis=1)
        inverse_sqrt_degree = 1.0 / np.sqrt(degree)

        # Symmetric normalized Laplacian:
        # L = I - D^(-1/2) A D^(-1/2).
        laplacian = (
            -affinity
            * inverse_sqrt_degree[:, None]
            * inverse_sqrt_degree[None, :]
        )
        laplacian.flat[:: laplacian.shape[0] + 1] += 1.0
        del affinity

        _, eigenvectors = eigh(
            laplacian,
            subset_by_index=[1, 1],
            check_finite=False,
            overwrite_a=True,
        )

        # Generalized NCut eigenvector:
        # (D - A)y = lambda D y.
        vector = eigenvectors[:, 0] * inverse_sqrt_degree

        if not np.isfinite(vector).all():
            raise RuntimeError("NCut produced non-finite values.")

        if np.ptp(vector) < 1e-12:
            return None

        foreground = vector > vector.mean()
        grid = foreground.reshape(grid_size, grid_size)

        foreground_corners = sum(
            bool(value)
            for value in (
                grid[0, 0],
                grid[0, -1],
                grid[-1, 0],
                grid[-1, -1],
            )
        )

        peak = int(np.argmax(np.abs(vector)))

        # Object-centric foreground-selection heuristic.
        reverse = (
            foreground_corners >= 3
            or (
                foreground_corners < 3
                and not foreground[peak]
            )
        )

        if reverse:
            foreground = ~foreground
            vector = -vector

        components, _ = ndimage.label(
            foreground.reshape(grid_size, grid_size)
        )

        seed = int(np.argmax(vector))
        row, col = divmod(seed, grid_size)
        component_id = components[row, col]

        if component_id == 0:
            return None

        return components == component_id

    @staticmethod
    def _largest_component(mask):
        components, count = ndimage.label(mask)

        if count == 0:
            return np.zeros_like(mask, dtype=bool)

        sizes = np.bincount(components.ravel())
        sizes[0] = 0

        return components == int(sizes.argmax())

    def _refine(self, image, coarse_mask):
        if not self.use_crf:
            return coarse_mask

        refined = refine_mask_crf(
            image=image,
            mask=coarse_mask,
            iterations=self.crf_iterations,
            foreground_prob=self.crf_foreground_prob,
        )

        if not refined.any():
            return None

        intersection = np.logical_and(coarse_mask, refined).sum()
        union = np.logical_or(coarse_mask, refined).sum()

        if union == 0 or intersection / union < self.crf_min_iou:
            return None

        return refined

    @torch.no_grad()
    def __call__(self, image):
        if not isinstance(image, Image.Image):
            raise TypeError(
                "Expected an RGB PIL image, not a tensor or BGR array."
            )

        image = image.convert("RGB")
        original_width, original_height = image.size

        features, grid_size = self._extract_patch_features(image)

        minimum_area = max(
            1,
            int(np.ceil(self.min_area_ratio * grid_size**2)),
        )

        covered = np.zeros(
            (grid_size, grid_size),
            dtype=bool,
        )
        masks = []

        while np.count_nonzero(~covered) >= max(2, minimum_area):
            candidate = self._normalized_cut(
                features,
                covered,
                grid_size,
            )

            if candidate is None:
                break

            new_region = candidate & ~covered
            new_region = self._largest_component(new_region)

            if np.count_nonzero(new_region) < minimum_area:
                break

            # Suppress the coarse region even if CRF later rejects it.
            # This prevents rediscovering the same candidate indefinitely.
            covered |= new_region

            restored = Image.fromarray(
                new_region.astype(np.uint8) * 255
            ).resize(
                (original_width, original_height),
                Image.Resampling.NEAREST,
            )

            coarse_mask = np.asarray(restored) > 0
            if not coarse_mask.any():
                continue

            refined_mask = self._refine(image, coarse_mask)

            if refined_mask is not None:
                masks.append(refined_mask)

        if not masks:
            return np.zeros(
                (0, original_height, original_width),
                dtype=bool,
            )

        return np.stack(masks, axis=0)


def save_maskcut_results(image, masks, output_dir, image_id):
    output_dir = Path(output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    rgb = np.array(image.convert("RGB"))
    overlay = rgb.copy()
    rng = np.random.default_rng(0)

    for index, mask in enumerate(masks):
        color = rng.integers(32, 256, size=3)

        overlay[mask] = (
            0.5 * overlay[mask].astype(np.float32)
            + 0.5 * color
        ).round().astype(np.uint8)

        Image.fromarray(mask.astype(np.uint8) * 255).save(
            output_dir / f"{image_id}_mask_{index:03d}.png"
        )

    np.save(output_dir / f"{image_id}_masks.npy", masks)

    preview = np.concatenate([rgb, overlay], axis=1)
    Image.fromarray(preview).save(
        output_dir / f"{image_id}_preview.png"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Adaptive DINO + NCut + DenseCRF mask generation."
    )
    parser.add_argument("--image", required=True)
    parser.add_argument("--model", default="facebook/dino-vits8")
    parser.add_argument("--fixed-size", type=int, default=320)
    parser.add_argument("--tau", type=float, default=0.2)
    parser.add_argument("--min-area-ratio", type=float, default=0.01)
    parser.add_argument("--crf-iterations", type=int, default=10)
    parser.add_argument("--crf-foreground-prob", type=float, default=0.9)
    parser.add_argument("--crf-min-iou", type=float, default=0.5)
    parser.add_argument("--no-crf", action="store_true")
    parser.add_argument("--output-dir", default="outputs/maskcut")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    processor = ViTImageProcessor.from_pretrained(
        args.model,
        local_files_only=args.local_files_only,
    )
    model = ViTModel.from_pretrained(
        args.model,
        add_pooling_layer=False,
        local_files_only=args.local_files_only,
    ).to(args.device).eval()

    generator = MaskCutGenerator(
        model=model,
        processor=processor,
        fixed_size=args.fixed_size,
        tau=args.tau,
        min_area_ratio=args.min_area_ratio,
        use_crf=not args.no_crf,
        crf_iterations=args.crf_iterations,
        crf_foreground_prob=args.crf_foreground_prob,
        crf_min_iou=args.crf_min_iou,
    )

    image_path = Path(args.image).expanduser()

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    masks = generator(image)

    save_maskcut_results(
        image=image,
        masks=masks,
        output_dir=args.output_dir,
        image_id=image_path.stem,
    )

    print(f"Generated masks: {len(masks)}")
    print(f"Mask shape: {masks.shape}")
    print(f"CRF enabled: {not args.no_crf}")
    print(f"Output: {Path(args.output_dir).expanduser().resolve()}")


if __name__ == "__main__":
    main()
