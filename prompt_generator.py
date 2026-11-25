import json
from openai import OpenAI
import argparse
import httpx
from pathlib import Path
import os
import time


def parse_model_json(content: str) -> dict:
    content = content.strip()

    if content.startswith("```json"):
        content = content[len("```json"):]

    elif content.startswith("```"):
        content = content[len("```"):]

    if content.endswith("```"):
        content = content[:-3]

    content = content.strip()
    return json.loads(content)


def save_json(data: dict, output_path: str) -> None:
    """保存为 JSON 文件。"""
    path = Path(output_path)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
        )


def load_config(config_path):
    # 从配置文件中加载设置
    with open(config_path, "r") as file:
        config = json.load(file)
    return config


def generate_prompt(client, system, user):
    # 使用配置文件中的设置生成提示
    response = client.chat.completions.create(
        model=config.get("language_model", "deepseek-v4-flash"),
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        stream=False,
        reasoning_effort=config.get("reasoning_effort", "high"),
        extra_body={"thinking": {"type": "enabled"}}
    )

    return response.choices[0].message.content


def main(client, config):
    label_list_url = config["label_list_url"]
    label_list = load_config(label_list_url)

    system_prompt = config.get("system_prompt", "You are a error assistant")
    template = config.get("user_prompt", "Tell me the error in the code")

    background = "with background" if config.get(
        "background", False) else "without background"

    dataset = config["dataset"] + (
        "_with_background"
        if config.get("background", False)
        else "_without_background"
    )

    output_path = os.path.join(
        config["save_path"],
        f"{dataset}.json"
    )

    # 断点续传
    if os.path.exists(output_path):
        print(f"发现已有结果文件：{output_path}")
        prompt_results = load_config(output_path)
        print(f"已经完成 {len(prompt_results)} 个标签")
    else:
        prompt_results = {}

    total = len(label_list)

    for i, label in enumerate(label_list, 1):

        # 已生成则跳过
        if label in prompt_results:
            print(f"[{i}/{total}] {label} 已存在，跳过")
            continue

        user_prompt = (
            template
            .replace("{{number}}", str(config["number"]))
            .replace("{{label}}", label)
            .replace("{{dataset}}", str(config["dataset"]))
            .replace("{{target_model}}", str(config["target_model"]))
            .replace("{{background}}", background)
        )

        print(f"[{i}/{total}] 正在生成：{label}")

        # 网络失败自动重试
        while True:
            try:
                prompt_result = generate_prompt(
                    client,
                    system_prompt,
                    user_prompt
                )

                result_json = parse_model_json(prompt_result)

                prompt_results[label] = result_json

                # 每生成成功一个标签立即保存
                save_json(prompt_results, output_path)

                print(f"[{i}/{total}] {label} 生成成功")
                break

            except Exception as e:
                print(f"{label} 生成失败：{e}")
                print("5 秒后重新尝试...")
                time.sleep(5)

    print(f"全部完成，结果保存在：{output_path}")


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

    api_key = config["api_key"]

    client = OpenAI(
        api_key=api_key,
        base_url="https://api.deepseek.com",
        timeout=httpx.Timeout(
            timeout=300.0,   # 默认总超时
            connect=60.0,   # SSL 建连最多等待 60 秒
            read=300.0,     # 等待模型返回最多 300 秒
            write=60.0,
            pool=60.0,
        ),
        max_retries=3,
    )

    main(client, config)
