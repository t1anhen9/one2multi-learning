#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash generate_prompt_and_generate_image.sh CONFIG.json"
    echo "Generate prompts and images using the same configuration."
    echo "Prompt generation uses a paid API. Keep populated credentials private."
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    usage
    exit 0
fi
if [[ $# -ne 1 ]]; then
    usage >&2
    exit 2
fi
# Resolve relative configuration paths against the caller's working directory.
CONFIG=$(realpath -- "$1")
[[ -f "$CONFIG" ]] || { echo "Configuration not found: $CONFIG" >&2; exit 1; }
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
command -v python >/dev/null || { echo "Activate a Python environment first." >&2; exit 1; }
python prompt_generator.py --config "$CONFIG"
python text2image.py --config "$CONFIG"
