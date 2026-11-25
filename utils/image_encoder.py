"""Shared DINO/MAE loading and deterministic full-image feature extraction."""
import torch
from transformers import AutoConfig, AutoImageProcessor, ViTModel, ViTMAEModel


def build_image_encoder(config):
    settings = config["model"]
    family = settings.get("encoder_type", "dino").lower()
    pooling = settings.get("pooling", "cls")
    if pooling not in {"cls", "mean_patch"}:
        raise ValueError(f"Unsupported pooling: {pooling}")
    if family not in {"dino", "mae"}:
        raise ValueError(f"Unsupported encoder_type: {family}")

    checkpoint = settings["encoder"]
    architecture = AutoConfig.from_pretrained(checkpoint)
    expected = {"dino": "vit", "mae": "vit_mae"}[family]
    if architecture.model_type != expected:
        raise ValueError(f"encoder_type={family} requires {expected}; {checkpoint} has {architecture.model_type}. Only DINO v1 ViT and MAE ViT are supported.")
    processor = AutoImageProcessor.from_pretrained(checkpoint)
    if family == "mae":
        model = ViTMAEModel.from_pretrained(checkpoint)
        model.config.mask_ratio = 0.0
    else:
        # This branch supports DINO v1 ViT, not DINOv2/v3.
        model = ViTModel.from_pretrained(checkpoint, add_pooling_layer=False)
    return model.eval(), processor


def forward_image_encoder(model, pixel_values):
    """Return full encoder outputs with patches in original spatial order.

    Input must already be normalized by the checkpoint's processor.
    This function preserves autograd; inference callers use no_grad().
    """
    if pixel_values.ndim != 4:
        raise ValueError("Expected pixel_values [B, C, H, W].")
    if model.config.model_type not in {"vit", "vit_mae"}:
        raise ValueError(f"Unsupported model_type: {model.config.model_type}")

    parameter = next(model.parameters())
    pixels = pixel_values.to(device=parameter.device, dtype=parameter.dtype)
    patch = model.config.patch_size
    patch_h, patch_w = (patch, patch) if isinstance(patch, int) else patch
    height, width = pixels.shape[-2:]
    if height < patch_h or width < patch_w or height % patch_h or width % patch_w:
        raise ValueError("Input height and width must be positive multiples of patch size.")

    arguments = {
        "pixel_values": pixels,
        "interpolate_pos_encoding": True,
        "return_dict": True,
    }
    if model.config.model_type == "vit_mae":
        if model.config.mask_ratio != 0.0:
            raise ValueError("Set MAE model.config.mask_ratio = 0.0 before extracting features.")
        count = (height // patch_h) * (width // patch_w)
        # Zero masking alone still shuffles tokens in ViTMAE.
        # Unique ascending noise makes the shuffle an identity permutation.
        arguments["noise"] = torch.arange(
            count, device=pixels.device, dtype=torch.float32
        ).unsqueeze(0).expand(pixels.shape[0], -1)

    return model(**arguments)


def extract_image_features(model, pixel_values, pooling="cls"):
    if pooling not in {"cls", "mean_patch"}:
        raise ValueError(f"Unsupported pooling: {pooling}")
    tokens = forward_image_encoder(model, pixel_values).last_hidden_state
    if pooling == "cls":
        return tokens[:, 0, :]
    return tokens[:, 1:, :].mean(dim=1)
