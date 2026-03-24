from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from ultralytics import YOLO


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crop detected license plates from all images in a folder.",
    )
    parser.add_argument("--source-dir", default="laos car", help="Folder containing source images.")
    parser.add_argument("--output-dir", default="crop_laos", help="Folder for cropped plate images.")
    parser.add_argument("--model-path", default="model/bestlaos_lpr.pt", help="YOLO plate detection model.")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=1280, help="YOLO inference image size.")
    parser.add_argument("--padding", type=float, default=0.10, help="Padding ratio added around each box.")
    return parser.parse_args()


def iter_images(source_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in source_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def expand_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    image_width: int,
    image_height: int,
    padding: float,
) -> tuple[int, int, int, int]:
    width = x2 - x1
    height = y2 - y1
    pad_x = width * padding
    pad_y = height * padding

    return (
        max(0, int(round(x1 - pad_x))),
        max(0, int(round(y1 - pad_y))),
        min(image_width, int(round(x2 + pad_x))),
        min(image_height, int(round(y2 + pad_y))),
    )


def main() -> None:
    args = parse_args()
    source_dir = Path(args.source_dir)
    output_dir = Path(args.output_dir)

    if not source_dir.exists():
        raise SystemExit(f"Source folder not found: {source_dir}")

    image_paths = iter_images(source_dir)
    if not image_paths:
        raise SystemExit(f"No images found in: {source_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model_path)

    saved_count = 0
    skipped_count = 0

    for image_path in image_paths:
        image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
        image_array = np.array(image)
        result = model.predict(source=image_array, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]

        if result.boxes is None or len(result.boxes) == 0:
            skipped_count += 1
            print(f"NO_DETECTION {image_path}")
            continue

        detections = sorted(
            result.boxes.xyxy.cpu().tolist(),
            key=lambda bbox: (bbox[1], bbox[0]),
        )
        relative_parent = image_path.relative_to(source_dir).parent
        crop_dir = output_dir / relative_parent
        crop_dir.mkdir(parents=True, exist_ok=True)

        for index, bbox in enumerate(detections, start=1):
            crop_box = expand_box(*bbox, image.width, image.height, args.padding)
            crop = image.crop(crop_box)
            output_path = crop_dir / f"{image_path.stem}__plate_{index:02d}.jpg"
            crop.save(output_path, format="JPEG", quality=95)
            saved_count += 1
            print(f"SAVED {output_path}")

    print(f"SUMMARY images={len(image_paths)} saved={saved_count} skipped={skipped_count}")


if __name__ == "__main__":
    main()
