from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ocrloas.pt on a single image and print grouped OCR text.",
    )
    parser.add_argument("--image", default="download.jpeg", help="Input image path.")
    parser.add_argument("--model-path", default="model/ocrloas.pt", help="YOLO OCR model path.")
    parser.add_argument("--conf", type=float, default=0.05, help="OCR confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=1280, help="YOLO inference image size.")
    parser.add_argument("--dedupe-iou", type=float, default=0.55, help="IoU threshold for duplicate token removal.")
    parser.add_argument("--project", default="runs", help="Directory used by Ultralytics for saved outputs.")
    parser.add_argument("--name", default="ocrloas_predict", help="Run name used by Ultralytics for saved outputs.")
    return parser.parse_args()


def iou(box_a: dict[str, float], box_b: dict[str, float]) -> float:
    inter_x1 = max(box_a["x1"], box_b["x1"])
    inter_y1 = max(box_a["y1"], box_b["y1"])
    inter_x2 = min(box_a["x2"], box_b["x2"])
    inter_y2 = min(box_a["y2"], box_b["y2"])

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h

    if intersection <= 0:
        return 0.0

    area_a = max(0.0, box_a["x2"] - box_a["x1"]) * max(0.0, box_a["y2"] - box_a["y1"])
    area_b = max(0.0, box_b["x2"] - box_b["x1"]) * max(0.0, box_b["y2"] - box_b["y1"])
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def build_tokens(result, labels: dict[int, str], dedupe_iou: float) -> list[dict[str, float | int | str]]:
    if result.boxes is None:
        return []

    tokens: list[dict[str, float | int | str]] = []
    xyxy = result.boxes.xyxy.cpu().tolist()
    confs = result.boxes.conf.cpu().tolist()
    class_ids = result.boxes.cls.cpu().tolist()

    for bbox, score, class_id in zip(xyxy, confs, class_ids):
        x1, y1, x2, y2 = bbox
        tokens.append(
            {
                "label": labels.get(int(class_id), str(int(class_id))),
                "class_id": int(class_id),
                "confidence": round(float(score), 4),
                "bbox": {
                    "x1": round(float(x1), 2),
                    "y1": round(float(y1), 2),
                    "x2": round(float(x2), 2),
                    "y2": round(float(y2), 2),
                },
                "center_x": round(float((x1 + x2) / 2), 2),
                "center_y": round(float((y1 + y2) / 2), 2),
                "height": round(float(y2 - y1), 2),
            }
        )

    deduped_tokens = []
    for token in sorted(tokens, key=lambda item: item["confidence"], reverse=True):
        if any(iou(token["bbox"], kept["bbox"]) >= dedupe_iou for kept in deduped_tokens):
            continue
        deduped_tokens.append(token)

    return sorted(deduped_tokens, key=lambda item: (item["center_y"], item["center_x"]))


def build_lines(tokens: list[dict[str, float | int | str]], image_height: int) -> list[list[dict[str, float | int | str]]]:
    rows: list[dict[str, float | list[dict[str, float | int | str]]]] = []

    for token in tokens:
        matched_row = None
        for row in rows:
            tolerance = max(row["avg_height"] * 0.6, image_height * 0.12)
            if abs(token["center_y"] - row["center_y"]) <= tolerance:
                matched_row = row
                break

        if matched_row is None:
            rows.append(
                {
                    "center_y": token["center_y"],
                    "avg_height": token["height"],
                    "tokens": [token],
                }
            )
            continue

        matched_row["tokens"].append(token)
        matched_row["center_y"] = sum(item["center_y"] for item in matched_row["tokens"]) / len(matched_row["tokens"])
        matched_row["avg_height"] = sum(item["height"] for item in matched_row["tokens"]) / len(matched_row["tokens"])

    lines = []
    for row in sorted(rows, key=lambda item: item["center_y"]):
        lines.append(sorted(row["tokens"], key=lambda item: item["center_x"]))

    return lines


def join_tokens(tokens: list[dict[str, float | int | str]]) -> str:
    text = ""
    previous = None

    for token in tokens:
        label = str(token["label"])
        if not text:
            text = label
        elif len(label) == 1 and previous is not None and len(previous) == 1:
            text += label
        else:
            text += f" {label}"
        previous = label

    return text


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)

    if not image_path.exists():
        raise SystemExit(f"Image not found: {image_path}")

    image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    image_array = np.array(image)

    model = YOLO(args.model_path)
    result = model.predict(
        source=image_array,
        conf=args.conf,
        imgsz=args.imgsz,
        save=True,
        project=args.project,
        name=args.name,
        exist_ok=True,
        verbose=False,
    )[0]

    labels = {int(key): value for key, value in model.names.items()}
    tokens = build_tokens(result, labels, args.dedupe_iou)
    lines = build_lines(tokens, image.height)
    text_lines = [join_tokens(line) for line in lines if line]
    text_single_line = " | ".join(text_lines)

    print(f"image={image_path}")
    print(f"model={args.model_path}")
    print(f"saved={result.save_dir}")
    print(f"detections={len(tokens)}")
    print(f"text={text_single_line}")

    for index, token in enumerate(tokens, start=1):
        bbox = token["bbox"]
        print(
            "token"
            f" index={index}"
            f" label={token['label']}"
            f" conf={token['confidence']:.4f}"
            f" bbox=({bbox['x1']:.2f},{bbox['y1']:.2f},{bbox['x2']:.2f},{bbox['y2']:.2f})"
        )


if __name__ == "__main__":
    main()
