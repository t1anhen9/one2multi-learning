import json
import argparse
import torch
from diffusers import Flux2KleinPipeline
from pathlib import Path
from PIL.PngImagePlugin import PngInfo
from PIL import Image


def load_config(config_path):
    # 从配置文件中加载设置
    with open(config_path, "r") as file:
        config = json.load(file)
    return config


def is_valid_image(path: Path) -> bool:
    """检查图片是否存在且完整。"""
    if not path.is_file():
        return False

    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:
        return False


def main(config):
    # 加载模型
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

    # 读取目标数据集提示词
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
        print(f"开始生成标签 {label} 的图像...")

        prompts = prompt_result.get("prompts", [])

        for i, prompt in enumerate(prompts):
            seed = base_seed + global_index

            # 即使图片已经生成，也需要递增，以保持原有 seed 顺序
            global_index += 1

            save_path = (
                output_dir
                / background
                / str(label)
                / f"{i}.png"
            )
            save_path.parent.mkdir(parents=True, exist_ok=True)

            # 图片已经成功生成，直接跳过
            if is_valid_image(save_path):
                print(f"图片已存在，跳过：{save_path}")
                continue

            # 文件存在但无法正常打开，视为未完成并覆盖
            if save_path.exists():
                print(f"发现损坏图片，重新生成：{save_path}")

            print(f"根据这个提示生成图像：{prompt}")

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

            # 先写入临时文件，写完后再变成正式文件。
            # 如果保存途中程序中断，不会留下看似完成的 PNG。
            temp_path = save_path.with_suffix(".tmp.png")

            image.save(
                temp_path,
                format="PNG",
                pnginfo=png_info,
            )
            temp_path.replace(save_path)

            print(f"图像已保存至：{save_path}")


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

    # 指定GPU
    gpu_id = config["gpu"]
    # 检查系统中是否存在指定的 GPU
    if gpu_id >= torch.cuda.device_count():
        print(f"GPU {gpu_id} not available. Defaulting to GPU 0.")
        gpu_id = 0

    # 设置设备
    config["gpu"] = gpu_id
    print(f"Using GPU {gpu_id} for image generation.")
    torch.cuda.set_device(gpu_id)

    main(config)
