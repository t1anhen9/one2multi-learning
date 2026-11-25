import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def generate_rois(image, mode="fast", max_side=800):
    """Generate (x, y, width, height) boxes in original-image coordinates."""
    original_h, original_w = image.shape[:2]

    # Smaller processing images usually reduce runtime and proposal count.
    scale = min(1.0, max_side / max(original_h, original_w)) if max_side else 1.0
    resized_w = max(1, round(original_w * scale))
    resized_h = max(1, round(original_h * scale))

    resized = cv2.resize(image, (resized_w, resized_h))

    search = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    search.setBaseImage(resized)

    if mode == "fast":
        search.switchToSelectiveSearchFast()
    else:
        search.switchToSelectiveSearchQuality()

    rectangles = search.process()

    # Map coordinates back to the original image.
    sx = original_w / resized_w
    sy = original_h / resized_h

    boxes = []
    seen = set()

    for x, y, w, h in rectangles:
        x1 = max(0, int(np.floor(x * sx)))
        y1 = max(0, int(np.floor(y * sy)))
        x2 = min(original_w, int(np.ceil((x + w) * sx)))
        y2 = min(original_h, int(np.ceil((y + h) * sy)))

        box = (x1, y1, x2 - x1, y2 - y1)

        if box not in seen:
            seen.add(box)
            boxes.append(box)

    return boxes


def reduce_rois(
    boxes,
    image_shape,
    min_area_ratio=0.001,
    max_area_ratio=0.8,
    max_aspect_ratio=5.0,
    iou_threshold=0.8,
    max_rois=300,
):
    """Filter boxes and suppress overlap in the original proposal order.

    Selective Search provides no confidence scores. This is greedy overlap
    suppression, not confidence-ranked NMS.
    """
    image_h, image_w = image_shape[:2]
    image_area = image_h * image_w

    candidates = []

    for x, y, w, h in boxes:
        if w <= 0 or h <= 0:
            continue

        area_ratio = w * h / image_area
        aspect_ratio = max(w / h, h / w)

        if (
            min_area_ratio <= area_ratio <= max_area_ratio
            and aspect_ratio <= max_aspect_ratio
        ):
            candidates.append((x, y, w, h))

    kept = []

    for x, y, w, h in candidates:
        if kept:
            previous = np.asarray(kept, dtype=np.float64)

            left = np.maximum(x, previous[:, 0])
            top = np.maximum(y, previous[:, 1])
            right = np.minimum(x + w, previous[:, 0] + previous[:, 2])
            bottom = np.minimum(y + h, previous[:, 1] + previous[:, 3])

            intersection = (
                np.maximum(0, right - left)
                * np.maximum(0, bottom - top)
            )
            union = w * h + previous[:, 2] * previous[:, 3] - intersection
            iou = intersection / np.maximum(union, 1e-9)

            if np.any(iou > iou_threshold):
                continue

        kept.append((x, y, w, h))

        if len(kept) >= max_rois:
            break

    return kept


def save_image(path, image):
    """Save an image, including to paths containing Unicode characters."""
    success, encoded = cv2.imencode(path.suffix, image)
    if not success:
        raise RuntimeError(f"Cannot encode image: {path}")
    encoded.tofile(str(path))


def main():
    parser = argparse.ArgumentParser(
        description="Generate and reduce training-free Selective Search ROIs."
    )
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, default=Path("roi_output"))
    parser.add_argument("--mode", choices=["fast", "quality"], default="quality")
    parser.add_argument("--max-side", type=int, default=800,
                        help="Processing resolution cap; 0 keeps original size")
    parser.add_argument("--max-rois", type=int, default=300)
    parser.add_argument("--min-area-ratio", type=float, default=0.001)
    parser.add_argument("--max-area-ratio", type=float, default=0.8)
    parser.add_argument("--max-aspect-ratio", type=float, default=5.0)
    parser.add_argument("--iou-threshold", type=float, default=0.8)
    parser.add_argument("--preview-count", type=int, default=100)
    parser.add_argument("--save-crops", action="store_true")
    args = parser.parse_args()

    if args.max_side < 0 or args.max_rois < 1 or args.preview_count < 0:
        parser.error("Invalid resolution, proposal count, or preview count.")
    if not 0 <= args.min_area_ratio <= args.max_area_ratio <= 1:
        parser.error("Area ratios must satisfy 0 <= min <= max <= 1.")
    if args.max_aspect_ratio < 1:
        parser.error("--max-aspect-ratio must be at least 1.")
    if not 0 <= args.iou_threshold <= 1:
        parser.error("--iou-threshold must be between 0 and 1.")
    if not args.image.is_file():
        parser.error(f"Image does not exist: {args.image}")
    if not hasattr(cv2, "ximgproc"):
        parser.error("Install opencv-contrib-python for Selective Search.")

    image = cv2.imdecode(
        np.fromfile(str(args.image), dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if image is None:
        parser.error(f"Cannot decode image: {args.image}")

    boxes = generate_rois(image, args.mode, args.max_side)

    filtered = reduce_rois(
        boxes,
        image.shape,
        min_area_ratio=args.min_area_ratio,
        max_area_ratio=args.max_area_ratio,
        max_aspect_ratio=args.max_aspect_ratio,
        iou_threshold=args.iou_threshold,
        max_rois=args.max_rois,
    )

    args.output.mkdir(parents=True, exist_ok=True)

    metadata = {
        "image": str(args.image.resolve()),
        "width": image.shape[1],
        "height": image.shape[0],
        "box_format": "x, y, width, height",
        "generated_count": len(boxes),
        "retained_count": len(filtered),
        "settings": {
            "mode": args.mode,
            "max_side": args.max_side,
            "max_rois": args.max_rois,
            "min_area_ratio": args.min_area_ratio,
            "max_area_ratio": args.max_area_ratio,
            "max_aspect_ratio": args.max_aspect_ratio,
            "iou_threshold": args.iou_threshold,
        },
        "boxes": filtered,
    }

    (args.output / "rois.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    if args.preview_count:
        preview = image.copy()
        rng = np.random.default_rng(42)

        for x, y, w, h in filtered[:args.preview_count]:
            color = tuple(int(v) for v in rng.integers(40, 256, size=3))
            cv2.rectangle(
                preview, (x, y), (x + w - 1, y + h - 1), color, 2
            )

        save_image(args.output / "preview.jpg", preview)

    if args.save_crops:
        crop_dir = args.output / "crops"
        crop_dir.mkdir(exist_ok=True)

        for index, (x, y, w, h) in enumerate(filtered):
            crop = image[y:y + h, x:x + w]
            save_image(crop_dir / f"roi_{index:04d}.jpg", crop)

    print(f"Generated: {len(boxes)} ROIs")
    print(f"Retained:  {len(filtered)} ROIs")
    print(f"Saved to:  {args.output.resolve()}")


if __name__ == "__main__":
    main()