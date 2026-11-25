#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

ENTRY="main_od.py"
CONFIG="${1:-config/train/objection_detection/voc/mae/voc_roi_prototype.json}"

for tool in jq python sha256sum; do
    command -v "$tool" >/dev/null || {
        echo "Error: $tool was not found. Check your training environment."
        exit 1
    }
done

for file in "$ENTRY" "$CONFIG"; do
    [[ -f "$file" ]] || {
        echo "Error: file not found: $file"
        exit 1
    }
done

if [[ -n "${2:-}" ]]; then
    GLOBAL="$2"
else
    family=$(jq -er '.model.encoder_type // "dino"' "$CONFIG")
    case "$family" in
        dino|mae) GLOBAL="config/train/global_${family}.json" ;;
        *) echo "Error: unsupported encoder type: $family"; exit 1 ;;
    esac
fi

[[ -f "$GLOBAL" ]] || {
    echo "Error: file not found: $GLOBAL"
    exit 1
}

# Validate parameter types before launching any experiments.
jq -e '
    (.encoder_list | type == "array" and length > 0) and
    (.encoder_list | all(.[]; type == "string" and length > 0 and (contains("\n") | not))) and
    (.background_list | type == "array" and length > 0) and
    (.background_list | all(.[]; type == "boolean"))
' "$GLOBAL" >/dev/null

TASK_LABEL="OD"
DATASET_LABEL=$(jq -er '.dataset.name' "$CONFIG")
MODEL_LABEL=$(jq -er '.model.name' "$CONFIG")
METHOD_LABEL=$(jq -r '.val.method // "image"' "$CONFIG")
echo "[$TASK_LABEL][$DATASET_LABEL] Batch start | model=$MODEL_LABEL | method=$METHOD_LABEL | config=$CONFIG | global=$GLOBAL"

mapfile -t encoders < <(jq -r '.encoder_list[]' "$GLOBAL")
method=$(jq -er '.val.method' "$CONFIG")
case "$method" in
    mask|roi) DONE_DIR="cache/bash_experiment_done/od_${method}_1_5_10" ;;
    *) echo "Error: unsupported OD method: $method"; exit 1 ;;
esac
mapfile -t backgrounds < <(jq -r '.background_list[]' "$GLOBAL")

mkdir -p "$DONE_DIR"
config_hash=$(sha256sum "$CONFIG")
config_hash="${config_hash%% *}"

for background in "${backgrounds[@]}"; do
    for encoder in "${encoders[@]}"; do
        key=$(
            printf '%s\0' "$ENTRY" "$config_hash" "1-5-10" "$background" "$encoder" |
                sha256sum
        )
        key="${key%% *}"
        marker="$DONE_DIR/${key}.done"
        if [[ -f "$marker" ]]; then
            echo "[$TASK_LABEL][$DATASET_LABEL] Skipping: shots=1,5,10 background=$background encoder=$encoder"
            continue
        fi
        echo "[$TASK_LABEL][$DATASET_LABEL] Running: shots=1,5,10 background=$background encoder=$encoder"
        python -u "$ENTRY" \
            --config "$CONFIG" \
            --encoder "$encoder" \
            --background "$background"
        # Only successful experiments receive a completion marker.
        touch "$marker"
    done
done

echo "[$TASK_LABEL][$DATASET_LABEL] All experiments completed."
