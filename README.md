# one2multi learning

[![arXiv](https://img.shields.io/badge/arXiv-2611.35696-b31b1b.svg)](https://arxiv.org/abs/2611.35696)
[![Dataset](https://img.shields.io/badge/Dataset-Hugging%20Face-FFD21E?logo=huggingface)](https://huggingface.co/datasets/hengtian/one2multi-training)

Learning from a few category-labeled single-object images to perform multiple visual tasks in multi-object scenes.

This repository contains the benchmark evaluation code and a unified baseline for **multi-label image classification (MLIC), object detection (OD), semantic segmentation (SS), and instance segmentation (IS)**. The baseline separates class-agnostic localization from category recognition.

## Paper and dataset

- **Paper:** [One2multi Learning](https://arxiv.org/abs/2611.35696) ([PDF](https://arxiv.org/pdf/2611.35696)), arXiv preprint, 2026.
- **Authors:** Heng Tian, Dequan Gong, Tingyi Chen, Shaobo Ma, Su Liu, Fubo Zhang.
- **Synthetic training dataset:** [hengtian/one2multi-training on Hugging Face](https://huggingface.co/datasets/hengtian/one2multi-training).

The dataset contains **13,620 synthetic images** at 1024 x 1024 resolution. Each category has ten contextual-background images and ten plain-background images. Only category labels are supplied for learning, without bounding boxes or segmentation masks.

| Category vocabulary | Categories | Contextual | Plain | Total |
|---|---:|---:|---:|---:|
| VOC | 20 | 200 | 200 | 400 |
| COCO | 80 | 800 | 800 | 1,600 |
| NUS-WIDE | 81 | 810 | 810 | 1,620 |
| VG-500 | 500 | 5,000 | 5,000 | 10,000 |
| **Total** | — | **6,810** | **6,810** | **13,620** |

The release includes category mappings, image-generation prompts and recorded metadata, nested 1/5/10-shot sample manifests, and image checksums. Generation seeds are recorded for 7,467 images and missing for 6,153 images. Missing seeds are not reconstructed. See the dataset card for provenance, quality checks, limitations, and licensing status. Original benchmark images and pretrained model weights are not included.

## Method overview

1. Use a publicly available self-supervised DINO or MAE ViT as a frozen encoder. The current experiments do not perform additional base-set pretraining.
2. Construct category prototypes by averaging CLS features from labeled single-object images and then applying L2 normalization.
3. For MLIC, compare the global image feature with the prototypes and select labels using temperature-scaled softmax and top-p selection.
4. For OD, SS, and IS, use Adaptive MaskCut (AMC) to obtain class-agnostic masks, derive bounding boxes, and recognize masked region crops using the prototypes.
5. Return task-specific labels, boxes, or masks. Selective Search proposals (SSP) provide a separate OD comparison pipeline.

The encoder remains frozen. No additional classification head, box regressor, or segmentation decoder is trained. New categories can be added by constructing additional prototypes without retraining the encoder or localization component.

## Release status

This is a source-only code repository. Synthetic training images are hosted separately in the Hugging Face dataset repository linked above. Original datasets, experiment logs, cached masks, and model weights are **not included** in this code repository. Exact reproduction also requires the processed evaluation manifests and local COCO partition definitions described below. Do not substitute official COCO test data for these annotated local partitions.

Some configuration files retain machine-specific dataset paths. Update them before running. This release contains the prototype baseline and its SSP detection comparison. Exploratory LDA/RCA and Open Images configurations are excluded.

## Environment

Run from the repository root on Linux with Bash and an NVIDIA CUDA GPU. The existing experiment environment uses Python 3.10. Batch shell launchers additionally require `jq`.

Core Python dependencies include:

```text
torch
torchvision
transformers
numpy
scipy
Pillow
pandas
opencv-contrib-python
pycocotools
pydensecrf
wandb
loguru
tqdm
matplotlib
requests
```

Prompt generation additionally uses `openai` and `httpx`. Image synthesis uses `diffusers` and `accelerate`, with a Diffusers version exposing `Flux2KleinPipeline`. Selective Search requires the OpenCV contrib modules. DenseCRF may require a platform-specific build.

Install a compatible CUDA-enabled PyTorch/torchvision pair for your platform first, then install the remaining dependencies in an isolated Python 3.10 environment:

```bash
python -m pip install -r requirements.txt
# Optional prompt generation and image synthesis:
python -m pip install -r requirements-generation.txt
```

`constraints-server.txt` records selected versions observed on the experiment server, including PyTorch `2.13.0+cu126`, torchvision `0.28.0+cu126`, Transformers `5.14.1`, Diffusers `0.39.0`, and Accelerate `1.14.0`. To request these package versions, add `-c constraints-server.txt` to the installation command. The CUDA build must be selected separately through your PyTorch installation source. The constraints are a reference snapshot, not a complete environment lock or a verified fresh-install recipe. DenseCRF and CUDA dependencies may require platform-specific installation steps.

## Repository layout

```text
config/datasets/       Category-to-index mappings
config/prompt/         Prompt and image-generation configurations
config/train/          Task configurations and encoder/background sweeps
datasets/             Synthetic single-object training-image loader
dataloaders/          Task-specific real-image dataset loaders
trainers/             Prototype-based task implementations
utils/                Encoders, AMC, evaluation, and logging
prompt_results/       Saved category-wise generation prompts
tests/                Regression tests
scripts/              Dataset preparation utilities
main_mlic.py          MLIC entry point
main_od.py            OD entry point
main_ss.py            SS entry point
main_is.py            IS entry point
prompt_generator.py   LLM prompt generation
text2image.py         Synthetic image generation
```

The directory name `config/train/objection_detection/` is retained exactly as used by the code, despite its spelling.

## Data preparation

### Single-object training images

Download the original synthetic training collection used in the experiments instead of regenerating images when reproducing the reported results:

```bash
hf download hengtian/one2multi-training \
  --repo-type dataset \
  --local-dir /path/to/one2multi-training
```

Use `hf auth login` first if authentication is required. The download contains all eight vocabulary/background configurations. The dataset repository uses descriptive folder names that differ from the code's historical names:

| Dataset repository directory | Directory expected by this code |
|---|---|
| `data/voc/contextual` | `data/voc/with_background` |
| `data/voc/plain` | `data/voc/without_background` |
| `data/coco/contextual` | `data/coco/with_background` |
| `data/coco/plain` | `data/coco/without_background` |
| `data/nus-wide/contextual` | `data/nus_wid/with_background` |
| `data/nus-wide/plain` | `data/nus_wid/without_background` |
| `data/vg500/contextual` | `data/vg/with_background` |
| `data/vg500/plain` | `data/vg/without_background` |

Arrange copies or symbolic links using the code-side names above, preserving the category folders and numeric filenames. Set `dataset.train.data_root` to the resulting parent `data/` directory. Downloading the snapshot alone does not perform this layout conversion.

The resulting training layout should contain ten images per category for each background condition you intend to evaluate:

```text
data/
  voc/
    with_background/
      bicycle/0.png ... 9.png
    without_background/
      bicycle/0.png ... 9.png
  coco/
  nus_wid/
  vg/
```

Each condition must contain all category directories specified by its mapping in `config/datasets/`. Filenames must have integer stems because the loader sorts them numerically. PNG, JPG, and JPEG images are supported. The 1-, 5-, and 10-shot subsets use the first 1, 5, and 10 images in this order.

`with_background` means contextual backgrounds. `without_background` means plain backgrounds, not necessarily transparent images. Category labels come from the directory mapping. No boxes or masks are used as training annotations.

### Multi-object validation and test data

Set `dataset.val.data_root` and `dataset.test.data_root` to the parent directory containing the dataset folders. The supplied paths must be adapted to your machine.

| Task | Dataset | Validation | Test |
|---|---|---|---|
| MLIC | VOC 2007 | Main/val, 2,510 images | Main/test, 4,952 images |
| MLIC | COCO | train2014 manifest, 82,783 images | val2014 manifest, 40,504 images |
| MLIC | NUS-WIDE | Processed training manifest, 119,103 entries | Processed validation manifest, 50,720 entries |
| MLIC | VG-500 | Training list, 82,904 entries | Test list, 10,000 entries |
| OD | VOC 2007 | Main/train, 2,501 images | Main/val, 2,510 images |
| OD / SS / IS | COCO | Local val2014 partition, 20,000 images | Local val2014 partition, 20,504 images |
| SS / IS | VOC 2007 | Segmentation/val, 213 images | Segmentation/test, 210 images |

Expected locations include:

- VOC: `<data_root>/voc/VOCdevkit/VOC2007/`, including images, annotations, split files, and segmentation annotations where required.
- COCO MLIC: `<data_root>/coco/train2014/`, `val2014/`, `train.data`, and `val_test.data`.
- COCO OD/SS/IS: `<data_root>/coco/val2014/` and the local annotation files `annotations/instances_val2014.json` and `annotations/instances_test2014.json`. These files define disjoint subsets of val2014. Their names do not indicate the official COCO validation/test split.
- NUS-WIDE: `<data_root>/nus_wide/`, with `train_processed_images.csv` and `val_processed_images.csv` and the image paths they reference.
- VG-500: `<data_root>/vg/VG500/VG_100K/` and `VG500_labels/`, containing the train/test lists and `vg_category_500_labels_index.json`.

Real-image manifests with names such as `train` are used for validation in this benchmark, not for prototype construction. Preserve the category-index mappings. Only load trusted pickle-based `.data` manifests.

COCO semantic targets are derived from instance annotations. Same-category masks are merged, cross-category overlaps and crowd regions are ignored, and remaining pixels are background. This is not an official COCO semantic or panoptic protocol.

## Optional synthetic-image generation

Saved prompts are included in `prompt_results/`. To use those prompts, skip the LLM step and run image generation directly.

To generate new prompts, copy a prompt configuration to a private location outside this repository, fill in its `api_key`, and run:

```bash
python prompt_generator.py --config /absolute/path/to/private-voc-config.json
python text2image.py --config /absolute/path/to/private-voc-config.json
```

Use the **same configuration** for both steps. The current prompt generator reads `api_key` from JSON and uses the DeepSeek API endpoint. Setting an environment variable alone does not override this field. Never commit a populated private configuration. API calls may incur charges.

The wrapper runs both steps sequentially with the same configuration and stops if prompt generation fails:

```bash
bash generate_prompt_and_generate_image.sh /absolute/path/to/private-voc-config.json
```

For example, to synthesize plain-background VOC images from the saved prompts:

```bash
python text2image.py --config config/prompt/VocPrompterWithoutBackground.json
```

Image generation uses the configured model, 1024-by-1024 resolution, four inference steps, guidance scale 1.0, and BF16. A compatible GPU and access to the model weights are required. Valid existing images are skipped. Prompts request a single target instance, but the script verifies file integrity rather than category correctness or object count.

To download model files without running inference:

```bash
bash download.sh --model facebook/dino-vits8
# Optional: --revision COMMIT_ID --local-dir /path/to/model
```

This downloads a Hugging Face repository snapshot. Authentication, cache location, and endpoint follow `huggingface_hub` settings. Downloads may be large and require accepting the model provider's access conditions separately.

## Run the baseline

Before running, update the selected task configuration:

- `dataset.train.data_root`: parent of the synthetic dataset folders.
- `dataset.val.data_root` and `dataset.test.data_root`: real-image dataset roots.
- `train.gpu`: GPU index visible to the process.
- `dataset.workers` and batch sizes: adjust to available resources.

The entry points enable W&B logging. For local execution without online logging, set `WANDB_MODE=disabled`, or use `offline` to retain local W&B records. For online logging, authenticate separately. A `wandb.mode` field in your configuration can explicitly select the mode.

Run one encoder/background configuration on VOC:

```bash
export WANDB_MODE=disabled

python main_mlic.py --config config/train/multi_label_image_classification/voc/dino/voc_prototype.json --encoder facebook/dino-vits8 --background false

python main_od.py --config config/train/objection_detection/voc/dino/voc_mask_prototype.json --encoder facebook/dino-vits8 --background false

python main_ss.py --config config/train/semantic_segmentation/voc/dino/voc_prototype.json --encoder facebook/dino-vits8 --background false

python main_is.py --config config/train/instance_segmentation/voc/dino/voc_prototype.json --encoder facebook/dino-vits8 --background false
```

The prototype baseline evaluates **1/5/10-shot jointly** and therefore requires ten training images per category even when examining the one-shot result. Do not pass `--shots` to these prototype runs. Set `--background true` for contextual training images. Use the corresponding `mae/` configurations for MAE encoders.

For the SSP detection comparison, use `voc_roi_prototype.json` instead of `voc_mask_prototype.json`.

### Encoder and background sweeps

```bash
export WANDB_MODE=disabled
bash main_mlic.sh config/train/multi_label_image_classification/voc/dino/voc_prototype.json config/train/global_dino.json
bash main_od.sh config/train/objection_detection/voc/dino/voc_mask_prototype.json config/train/global_dino.json
bash main_ss.sh config/train/semantic_segmentation/voc/dino/voc_prototype.json config/train/global_dino.json
bash main_is.sh config/train/instance_segmentation/voc/dino/voc_prototype.json config/train/global_dino.json
```

The global configurations specify encoder and background lists. Use a MAE task configuration together with `global_mae.json` for MAE sweeps. Shell launchers record successful completion under `cache/bash_experiment_done*` and may skip completed configurations. Use the Python entry point for an explicit rerun.

## Metrics and outputs

| Task | Primary metric |
|---|---|
| MLIC | Image-averaged label-set IoU |
| OD | VOC Box AP50 / COCO Box AP50:95 |
| SS | Dataset-level mIoU, including background and excluding ignored pixels |
| IS | COCO-style Mask AP50:95 on both VOC and COCO |

MLIC selects top-p on the validation set for each configuration before testing. Recognition uses category prototypes shared across tasks. OD and SS apply a 0.2 similarity-score threshold. IS does not apply an additional classification-score threshold or NMS.

Runs create task- and dataset-specific directories under `logs/`, with configuration and metric records including `metrics_test.json`. Joint-shot results are indexed by `1`, `5`, and `10`. Raw metric fractions should be multiplied by 100 when reporting percentages. Intermediate localization results and launcher completion markers are stored under `cache/`.

## Tests

After installing the dependencies, run the included regression tests:

```bash
python -B -m unittest discover -s tests -p 'test_*.py'
```

These tests exercise components such as feature extraction, metrics, and logging. They do not replace complete benchmark evaluation or verify a new environment's full compatibility.

The entry-point tests cover joint 1/5/10-shot outputs, per-shot validation selection, and forwarding selected thresholds to testing. Helper-script tests mock generation and model downloads, so they do not make API calls or download weights. The full benchmark is not rerun by these component tests.

## Known release-preparation limitations

- Exact processed evaluation manifests, local COCO partitions, and model weights are not bundled here. Synthetic training images and few-shot manifests are distributed separately through the linked Hugging Face dataset repository.
- Dependency lists and a server-version reference are included, but clean installation on a new machine has not yet been validated.
- API credentials have been removed from the release configurations. A repository-wide security and dependency review is still advisable before public release.

`.gitignore` excludes common credential files, `config/private/`, local JSON configurations ending in `.local.json`, datasets, weights, logs, and caches. It does not protect credentials inserted into already tracked files such as `config/prompt/*.json`. Keep those `api_key` values empty and use a separate private configuration. Ignore rules also do not remove files from existing Git history.

Existing datasets and pretrained models remain subject to their respective terms. They are not redistributed by this source-only directory. This snapshot does not yet include a project license. The paper citation is provided below.

## Full task sweeps

The `main_mlic_all.sh`, `main_od_all.sh`, `main_ss_all.sh`, and `main_is_all.sh` launch all corresponding dataset/family configurations sequentially. OD includes both AMC and SSP. Each underlying launcher evaluates its configured encoder/background sweep and joint 1/5/10-shot settings. Full sweeps can be expensive.

Preview before running:

```bash
bash main_mlic_all.sh --dry-run
bash main_od_all.sh --dry-run
```

Omit `--dry-run` to execute the listed experiments. Completion markers in the task launchers may skip previously completed configurations.

## NUS-WIDE manifest preparation

`scripts/prepare_nuswide.py` preserves the existing CSV preprocessing utility. It expects `nus_wid_data.csv` with image paths in the first column, string-encoded category-name lists in the second, and `train`/`val` split names in the third. It is not a downloader or a converter from arbitrary raw NUS-WIDE annotations. It refuses to overwrite existing manifests.

```bash
python scripts/prepare_nuswide.py --root /path/to/nus_wide
```

Use the benchmark's exact manifests for reproducing the reported results. A newly prepared source CSV may define a different split.

## Citation

If you use the benchmark, synthetic training data, or baseline implementation in your research, please cite:

```bibtex
@misc{tian2026one2multi,
  title         = {One2multi Learning},
  author        = {Heng Tian and Dequan Gong and Tingyi Chen and Shaobo Ma and Su Liu and Fubo Zhang},
  year          = {2026},
  eprint        = {2611.35696},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.35696}
}
```
