from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
from ultralytics import YOLO

from ..core.config import Settings


class LocalYOLOWeightsMissingError(RuntimeError):
    pass


@dataclass(frozen=True)
class YOLODetection:
    class_name: str
    confidence: float
    x: float
    y: float
    width: float
    height: float
    left: int
    top: int
    right: int
    bottom: int


class LocalYOLOPlateDetector:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model: YOLO | None = None
        self.loaded = False

    def load(self) -> None:
        if self.loaded:
            return
        if not self.settings.yolo_detector_path.exists():
            raise LocalYOLOWeightsMissingError(f"Missing YOLO detector weights: {self.settings.yolo_detector_path}")
        self.model = YOLO(str(self.settings.yolo_detector_path))
        self.loaded = True

    def detect(self, image: Image.Image) -> list[YOLODetection]:
        if not self.loaded:
            self.load()
        assert self.model is not None

        rgb = image.convert("RGB")
        results = self.model.predict(
            source=np.array(rgb),
            conf=self.settings.yolo_confidence,
            iou=self.settings.yolo_iou,
            verbose=False,
        )

        detections: list[YOLODetection] = []
        for result in results:
            if result.boxes is None:
                continue

            xyxy = result.boxes.xyxy.cpu().numpy()
            xywh = result.boxes.xywh.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()

            for box_xyxy, box_xywh, confidence, class_id in zip(xyxy, xywh, confs, classes):
                left, top, right, bottom = [int(round(value)) for value in box_xyxy.tolist()]
                x, y, width, height = [float(value) for value in box_xywh.tolist()]
                class_name = result.names.get(int(class_id), str(int(class_id)))
                detections.append(
                    YOLODetection(
                        class_name=class_name,
                        confidence=float(confidence),
                        x=x,
                        y=y,
                        width=width,
                        height=height,
                        left=left,
                        top=top,
                        right=right,
                        bottom=bottom,
                    )
                )

        detections.sort(key=lambda item: item.confidence, reverse=True)
        return detections[: self.settings.max_predictions]
