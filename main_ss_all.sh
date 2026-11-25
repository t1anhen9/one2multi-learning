#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# bash main_ss.sh config/train/semantic_segmentation/voc/dino/voc_prototype.json config/train/global_dino.json
# bash main_ss.sh config/train/semantic_segmentation/voc/mae/voc_prototype.json config/train/global_mae.json
bash main_ss.sh config/train/semantic_segmentation/coco/dino/coco_prototype.json config/train/global_dino.json
bash main_ss.sh config/train/semantic_segmentation/coco/mae/coco_prototype.json config/train/global_mae.json
