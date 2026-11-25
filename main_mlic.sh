#!/usr/bin/env bash
set -euo pipefail

# Change to the directory containing this script.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

ENTRY="main_mlic.py"
CONFIG="${1:-config/train/multi_label_image_classification/voc/dino/voc_prototype.json}"
GLOBAL="${2:-config/train/global_dino.json}"

command -v jq >/dev/null || {
    echo "Error: jq is not installed."
    exit 1
}

command -v python >/dev/null || {
    echo "Error: python was not found. Activate your training environment."
    exit 1
}

for file in "$ENTRY" "$CONFIG" "$GLOBAL"; do
    [[ -f "$file" ]] || {
        echo "Error: file not found: $file"
        exit 1
    }
done

# Validate experiment parameter lists.
jq -e '
    (.encoder_list | type == "array" and length > 0) and
    (.background_list | type == "array" and length > 0)
' "$GLOBAL" >/dev/null

TASK_LABEL="MLIC"
DATASET_LABEL=$(jq -er '.dataset.name' "$CONFIG")
MODEL_LABEL=$(jq -er '.model.name' "$CONFIG")
METHOD_LABEL=$(jq -r '.val.method // "image"' "$CONFIG")
echo "[$TASK_LABEL][$DATASET_LABEL] Batch start | model=$MODEL_LABEL | method=$METHOD_LABEL | config=$CONFIG | global=$GLOBAL"

mapfile -t encoders < <(jq -r '.encoder_list[]' "$GLOBAL")
if [[ "$(jq -r '.model.name' "$CONFIG")" == "prototype" ]]; then
    shots_list=("1-5-10")
    DONE_DIR="cache/bash_experiment_done/mlic_1_5_10"
else
    jq -e '.shots_list | type == "array" and length > 0' "$GLOBAL" >/dev/null
    mapfile -t shots_list < <(jq -r '.shots_list[]' "$GLOBAL")
    DONE_DIR="cache/bash_experiment_done"
fi
mapfile -t backgrounds < <(jq -r '.background_list[]' "$GLOBAL")

mkdir -p "$DONE_DIR"

config_hash=$(sha256sum "$CONFIG")
config_hash="${config_hash%% *}"

for shots in "${shots_list[@]}"; do
    shot_args=()
    if [[ "$shots" != "1-5-10" ]]; then
        shot_args=(--shots "$shots")
    fi
    for background in "${backgrounds[@]}"; do
        for encoder in "${encoders[@]}"; do
            key=$(
                printf '%s\0' \
                    "$ENTRY" "$config_hash" \
                    "$shots" "$background" "$encoder" |
                    sha256sum
            )
            key="${key%% *}"
            marker="$DONE_DIR/${key}.done"

            if [[ -f "$marker" ]]; then
                echo "[$TASK_LABEL][$DATASET_LABEL] Skipping: shots=$shots background=$background encoder=$encoder"
                continue
            fi

            echo "[$TASK_LABEL][$DATASET_LABEL] Running: shots=$shots background=$background encoder=$encoder"

            python -u "$ENTRY" \
                --config "$CONFIG" \
                --encoder "$encoder" \
                "${shot_args[@]}" \
                --background "$background"

            # Mark the experiment as completed only after success.
            touch "$marker"
        done
    done
done

echo "[$TASK_LABEL][$DATASET_LABEL] All experiments completed."