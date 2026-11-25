"""Independent classification and MaskCut encoder configuration."""
from .image_encoder import build_image_encoder
from .maskcut_generator import MaskCutGenerator


def build_maskcut_generator(config, classification_model, classification_processor):
    settings = config.get("maskcut", {})
    classification = config["model"]
    explicit = "encoder" in settings or "encoder_type" in settings
    if explicit and not all(key in settings for key in ("encoder", "encoder_type")):
        raise ValueError("Set both maskcut.encoder and maskcut.encoder_type, or omit both to reuse the classification encoder.")
    checkpoint = settings.get("encoder", classification["encoder"])
    family = settings.get("encoder_type", classification.get("encoder_type", "dino")).lower()
    same_encoder = (
        checkpoint == classification["encoder"]
        and family == classification.get("encoder_type", "dino").lower()
    )
    if same_encoder:
        model, processor = classification_model, classification_processor
    else:
        model, processor = build_image_encoder({"model": {
            "encoder": checkpoint, "encoder_type": family,
        }})
        model.to(next(classification_model.parameters()).device)
    generator = MaskCutGenerator(
        model=model, processor=processor,
        **{key: settings[key] for key in (
            "fixed_size", "tau", "min_area_ratio", "epsilon", "use_crf",
            "crf_iterations", "crf_foreground_prob", "crf_min_iou", "feature_type",
        ) if key in settings},
    )
    generator.encoder_name = checkpoint
    generator.encoder_type = family
    return generator
