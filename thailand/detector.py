from __future__ import annotations

from typing import Any

import numpy as np
from ultralytics import YOLO


def crop_frame_xyxy(frame: np.ndarray, box_coords: Any) -> np.ndarray:
    x1, y1, x2, y2 = map(int, box_coords)
    x_min, y_min = min(x1, x2), min(y1, y2)
    x_max, y_max = max(x1, x2), max(y1, y2)
    padding = int(max((y_max - y_min) * 0.25, (x_max - x_min) * 0.5))
    height, width = frame.shape[:2]
    return frame[
        max(0, y_min - padding) : min(height, y_max + padding),
        max(0, x_min - padding) : min(width, x_max + padding),
    ]


class LicensePlateDetector:
    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        self.model = YOLO(model_path)

    def detect_license_plate(self, image: np.ndarray, conf: float = 0.3) -> dict[str, Any] | None:
        try:
            result = self.model(image, conf=conf, verbose=False)[0]
            if result.boxes is None or len(result.boxes) == 0:
                return None

            best = None
            xyxy = result.boxes.xyxy.cpu().tolist()
            confs = result.boxes.conf.cpu().tolist()

            for box, score in zip(xyxy, confs):
                x1, y1, x2, y2 = map(int, box)
                area = max(0, x2 - x1) * max(0, y2 - y1)
                candidate = {
                    "bbox": {
                        "left": x1,
                        "top": y1,
                        "right": x2,
                        "bottom": y2,
                        "width": x2 - x1,
                        "height": y2 - y1,
                    },
                    "confidence": round(float(score), 4),
                    "area": area,
                    "crop": crop_frame_xyxy(image, box),
                }
                if best is None or candidate["area"] > best["area"]:
                    best = candidate

            return best
        except Exception:
            return None
