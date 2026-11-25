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
    """Save to a JSON file."""
    path = Path(output_path)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
        )


def load_config(config_path):
    # Load settings from the configuration file
    with open(config_path, "r") as file:
        config = json.load(file)
    return config


def generate_prompt(client, system, user):
    # Generate prompts using the configuration settings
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

    # Resume from saved results
    if os.path.exists(output_path):
        print(f"Found existing results: {output_path}")
        prompt_results = load_config(output_path)
        print(f"Completed {len(prompt_results)} categories")
    else:
        prompt_results = {}

    total = len(label_list)

    for i, label in enumerate(label_list, 1):

        # Skip categories that have already been generated
        if label in prompt_results:
            print(f"[{i}/{total}] {label} already exists, skipping")
            continue

        user_prompt = (
            template
            .replace("{{number}}", str(config["number"]))
            .replace("{{label}}", label)
            .replace("{{dataset}}", str(config["dataset"]))
            .replace("{{target_model}}", str(config["target_model"]))
            .replace("{{background}}", background)
        )

        print(f"[{i}/{total}] Generating: {label}")

        # Retry automatically after network failures
        while True:
            try:
                prompt_result = generate_prompt(
                    client,
                    system_prompt,
                    user_prompt
                )

                result_json = parse_model_json(prompt_result)

                prompt_results[label] = result_json

                # Save immediately after successfully generating each category
                save_json(prompt_results, output_path)

                print(f"[{i}/{total}] {label} generated successfully")
                break

            except Exception as e:
                print(f"{label} generation failed: {e}")
                print("Retrying in 5 seconds...")
                time.sleep(5)

    print(f"Completed. Results saved to: {output_path}")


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
            timeout=300.0,   # Default overall timeout
            connect=60.0,   # Allow up to 60 seconds to establish the SSL connection
            read=300.0,     # Allow up to 300 seconds for the model response
            write=60.0,
            pool=60.0,
        ),
        max_retries=3,
    )

    main(client, config)
