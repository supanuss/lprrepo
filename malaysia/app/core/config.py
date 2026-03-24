from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")


def _to_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


@dataclass(frozen=True)
class Settings:
    roboflow_api_key: str | None
    roboflow_model_id: str
    roboflow_base_url: str
    roboflow_confidence: int
    roboflow_overlap: int
    ocr_weights_path: Path
    ocr_decoder: str
    ocr_normalise: bool
    local_alpr_east_path: Path
    local_alpr_crnn_path: Path
    yolo_detector_path: Path
    yolo_confidence: float
    yolo_iou: float
    yolo_bbox_padding_ratio: float
    bbox_padding_ratio: float
    max_predictions: int
    request_timeout_seconds: int

    @property
    def detector_configured(self) -> bool:
        return bool(self.roboflow_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        roboflow_api_key=os.getenv("ROBOFLOW_API_KEY") or None,
        roboflow_model_id=os.getenv("ROBOFLOW_MODEL_ID", "malaysia-car-plate-number/3"),
        roboflow_base_url=os.getenv("ROBOFLOW_BASE_URL", "https://detect.roboflow.com").rstrip("/"),
        roboflow_confidence=int(os.getenv("ROBOFLOW_CONFIDENCE", "40")),
        roboflow_overlap=int(os.getenv("ROBOFLOW_OVERLAP", "30")),
        ocr_weights_path=_resolve_path(
            os.getenv("OCR_WEIGHTS_PATH", str(BASE_DIR / "vendor/crnn_ocr/model/weights/best-fyp-improved.pth"))
        ),
        ocr_decoder=os.getenv("OCR_DECODER", "bestPath"),
        ocr_normalise=_to_bool(os.getenv("OCR_NORMALISE"), True),
        local_alpr_east_path=_resolve_path(
            os.getenv(
                "LOCAL_ALPR_EAST_PATH",
                str(BASE_DIR / "vendor/crnn_alpr/model/trained_model_weights/frozen_east_text_detection.pb"),
            )
        ),
        local_alpr_crnn_path=_resolve_path(
            os.getenv(
                "LOCAL_ALPR_CRNN_PATH",
                str(BASE_DIR / "vendor/crnn_alpr/model/trained_model_weights/CRNN30.pth"),
            )
        ),
        yolo_detector_path=_resolve_path(os.getenv("YOLO_DETECTOR_PATH", str(BASE_DIR / "model/best.pt"))),
        yolo_confidence=float(os.getenv("YOLO_CONFIDENCE", "0.25")),
        yolo_iou=float(os.getenv("YOLO_IOU", "0.45")),
        yolo_bbox_padding_ratio=float(os.getenv("YOLO_BBOX_PADDING_RATIO", "0.00")),
        bbox_padding_ratio=float(os.getenv("BBOX_PADDING_RATIO", "0.08")),
        max_predictions=int(os.getenv("MAX_PREDICTIONS", "10")),
        request_timeout_seconds=int(os.getenv("REQUEST_TIMEOUT_SECONDS", "60")),
    )
