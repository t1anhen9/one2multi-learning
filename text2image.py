import json
import argparse
import torch
from diffusers import Flux2KleinPipeline
from pathlib import Path
from PIL.PngImagePlugin import PngInfo
from PIL import Image


def load_config(config_path):
    # Load settings from the configuration file
    with open(config_path, "r") as file:
        config = json.load(file)
    return config


def is_valid_image(path: Path) -> bool:
    """Check that the image exists and can be opened successfully."""
    if not path.is_file():
        return False

    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:
        return False


def main(config):
    # Load the model
    gpu_id = config.get("gpu", 0)
    device = f"cuda:{gpu_id}"
    dtype = torch.bfloat16

    model_name = config.get(
        "target_model",
        "black-forest-labs/FLUX.2-klein-9B",
    )

    pipe = Flux2KleinPipeline.from_pretrained(
        model_name,
        torch_dtype=dtype,
    )
    pipe.enable_model_cpu_offload(gpu_id=gpu_id)

    # Read prompts for the target dataset
    suffix = (
        "_with_background"
        if config.get("background", False)
        else "_without_background"
    )

    target_dataset_path = (
        Path(config["save_path"])
        / f"{config['dataset']}{suffix}.json"
    )
    target_dataset = load_config(target_dataset_path)

    output_dir = Path(config.get("image_save_path", "data"))
    background = (
        "with_background"
        if config.get("background", False)
        else "without_background"
    )

    base_seed = 0
    global_index = 0

    for label, prompt_result in target_dataset.items():
        print(f"Generating images for category {label}...")

        prompts = prompt_result.get("prompts", [])

        for i, prompt in enumerate(prompts):
            seed = base_seed + global_index

            # Increment even for existing images to preserve the seed sequence
            global_index += 1

            save_path = (
                output_dir
                / background
                / str(label)
                / f"{i}.png"
            )
            save_path.parent.mkdir(parents=True, exist_ok=True)

            # Skip an image that has already been generated successfully
            if is_valid_image(save_path):
                print(f"Image already exists, skipping: {save_path}")
                continue

            # Treat an unreadable existing file as incomplete and overwrite it
            if save_path.exists():
                print(f"Found an invalid image, regenerating: {save_path}")

            print(f"Generating an image with prompt: {prompt}")

            image = pipe(
                prompt=prompt,
                height=1024,
                width=1024,
                guidance_scale=1.0,
                num_inference_steps=4,
                generator=torch.Generator(
                    device=device
                ).manual_seed(seed),
            ).images[0]

            metadata = {
                "prompt": prompt,
                "model_name": model_name,
                "seed": seed,
            }

            png_info = PngInfo()
            for key, value in metadata.items():
                png_info.add_text(key, str(value))

            # Write to a temporary file before moving it to the final path.
            # An interrupted save will not leave an apparently complete PNG.
            temp_path = save_path.with_suffix(".tmp.png")

            image.save(
                temp_path,
                format="PNG",
                pnginfo=png_info,
            )
            temp_path.replace(save_path)

            print(f"Image saved to: {save_path}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Script with configuration file.")
    parser.add_argument(
        "--config",
        type=str,
        default="config/prompt/VocPrompter.json",
        help="Path to the configuration file",
    )

    args = parser.parse_args()
    config = load_config(args.config)

    # Select the GPU
    gpu_id = config["gpu"]
    # Check whether the specified GPU is available
    if gpu_id >= torch.cuda.device_count():
        print(f"GPU {gpu_id} not available. Defaulting to GPU 0.")
        gpu_id = 0

    # Set the device
    config["gpu"] = gpu_id
    print(f"Using GPU {gpu_id} for image generation.")
    torch.cuda.set_device(gpu_id)

    main(config)
