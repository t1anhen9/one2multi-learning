import argparse
from loguru import logger
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import ViTImageProcessor, ViTModel

if __package__:
    from .maskcut_cpu import MaskCutCPU, refine_mask_crf
    from .image_encoder import forward_image_encoder
else:
    from maskcut_cpu import MaskCutCPU, refine_mask_crf
    from image_encoder import forward_image_encoder





class MaskCutGenerator(MaskCutCPU):
    """
    DINO/MAE patch features + adaptive normalized cuts + optional DenseCRF.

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
        fixed_size=480,
        tau=0.2,
        min_area_ratio=0.01,
        epsilon=1e-5,
        use_crf=True,
        crf_iterations=10,
        crf_foreground_prob=0.9,
        crf_min_iou=0.5,
        feature_type="key",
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
        ):
            raise ValueError(
                "fixed_size must be an integer "
                "and at least twice patch_size."
            )

        self.fixed_size = ((fixed_size + self.patch_size - 1) // self.patch_size) * self.patch_size
        if self.fixed_size != fixed_size:
            logger.warning("MaskCut fixed_size {} -> {} for patch_size {}", fixed_size, self.fixed_size, self.patch_size)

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

        if feature_type not in {"key", "query", "value", "output"}:
            raise ValueError(
                "feature_type must be 'key', 'query', 'value', or 'output'."
            )

        self.feature_type = feature_type

    @torch.no_grad()
    def extract_patch_features_batch(self, images):
        images = list(images)
        if not images:
            return [], self.fixed_size // self.patch_size
        if not all(isinstance(image, Image.Image) for image in images):
            raise TypeError("Expected PIL images.")
        resized = [
            image.convert("RGB").resize(
                (self.fixed_size, self.fixed_size), Image.Resampling.LANCZOS
            )
            for image in images
        ]

        pixels = self.processor(
            images=resized,
            do_resize=False,
            return_tensors="pt",
        )["pixel_values"]

        if tuple(pixels.shape[-2:]) != (self.fixed_size, self.fixed_size):
            raise ValueError("Processor unexpectedly changed image size.")

        parameter = next(self.model.parameters())
        pixels = pixels.to(
            device=parameter.device,
            dtype=parameter.dtype,
        )

        captured = {}
        handle = None

        def capture_features(module, inputs, output):
            captured["features"] = output.detach()

        if self.feature_type != "output":
            projection_names = {
                "key": "k_proj",
                "query": "q_proj",
                "value": "v_proj",
            }
            if hasattr(self.model, "layers"):
                attention = self.model.layers[-1].attention
                projection_name = projection_names[self.feature_type]
            else:
                attention = self.model.encoder.layer[-1].attention.attention
                projection_name = self.feature_type
            projection = getattr(attention, projection_name, None)

            if projection is None:
                raise ValueError(
                    f"The last attention layer has no {projection_name}."
                )

            handle = projection.register_forward_hook(capture_features)

        was_training = self.model.training

        try:
            self.model.eval()
            outputs = forward_image_encoder(self.model, pixels)

            if self.feature_type == "output":
                captured["features"] = outputs.last_hidden_state.detach()
        finally:
            if handle is not None:
                handle.remove()
            self.model.train(was_training)

        if "features" not in captured:
            raise RuntimeError(
                f"Failed to capture {self.feature_type} features."
            )

        tokens = captured["features"]
        grid_size = self.fixed_size // self.patch_size

        # Expected: [B, CLS + patch tokens, feature dimension].
        if (
            tokens.ndim != 3
            or tokens.shape[0] != len(images)
            or tokens.shape[1] != 1 + grid_size**2
        ):
            raise ValueError(f"Unexpected feature shape: {tuple(tokens.shape)}")

        features = (
            tokens[:, 1:, :]
            .float()
            .cpu()
            .numpy()
            .copy()
        )

        if not np.isfinite(features).all():
            raise ValueError("Features contain NaN or infinity.")

        norms = np.linalg.norm(features, axis=2, keepdims=True)
        features /= np.maximum(norms, 1e-12)

        return [feature.copy() for feature in features], grid_size

    @torch.no_grad()
    def _extract_patch_features(self, image):
        features, grid_size = self.extract_patch_features_batch([image])
        return features[0], grid_size

    def cpu_parameters(self):
        return {
            "tau": self.tau,
            "epsilon": self.epsilon,
            "min_area_ratio": self.min_area_ratio,
            "use_crf": self.use_crf,
            "crf_iterations": self.crf_iterations,
            "crf_foreground_prob": self.crf_foreground_prob,
            "crf_min_iou": self.crf_min_iou,
        }







    @torch.no_grad()
    def __call__(self, image):
        if not isinstance(image, Image.Image):
            raise TypeError("Expected an RGB PIL image.")
        image = image.convert("RGB")
        features, grid_size = self._extract_patch_features(image)
        return self.generate_masks(image, features, grid_size)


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
