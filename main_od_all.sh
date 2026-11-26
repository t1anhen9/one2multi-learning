#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    echo "Run all configured datasets, encoders, and backgrounds for this task."
    echo "Use --dry-run to list commands without running experiments."
    exit 0
fi
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--dry-run" ) ]]; then
    echo "Usage: bash ${0##*/} [--dry-run]" >&2
    exit 2
fi
run() {
    if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '%s\n' "$*"; else "$@"; fi
}
DRY_RUN=0
[[ "${1:-}" != "--dry-run" ]] || DRY_RUN=1
run bash main_od.sh config/train/objection_detection/voc/dino/voc_mask_prototype.json config/train/global_dino.json
run bash main_od.sh config/train/objection_detection/voc/dino/voc_roi_prototype.json config/train/global_dino.json
run bash main_od.sh config/train/objection_detection/voc/mae/voc_mask_prototype.json config/train/global_mae.json
run bash main_od.sh config/train/objection_detection/voc/mae/voc_roi_prototype.json config/train/global_mae.json
run bash main_od.sh config/train/objection_detection/coco/dino/coco_mask_prototype.json config/train/global_dino.json
run bash main_od.sh config/train/objection_detection/coco/dino/coco_roi_prototype.json config/train/global_dino.json
run bash main_od.sh config/train/objection_detection/coco/mae/coco_mask_prototype.json config/train/global_mae.json
run bash main_od.sh config/train/objection_detection/coco/mae/coco_roi_prototype.json config/train/global_mae.json
