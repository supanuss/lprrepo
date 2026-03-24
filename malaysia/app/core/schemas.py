from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x: float
    y: float
    width: float
    height: float
    left: int
    top: int
    right: int
    bottom: int


class PlatePrediction(BaseModel):
    class_name: str = Field(alias="class")
    confidence: float
    bbox: BoundingBox
    plate_text: str
    crop_width: int
    crop_height: int

    model_config = {"populate_by_name": True}


class OCRResponse(BaseModel):
    status: Literal["ok"] = "ok"
    plate_text: str
    decoder: str
    image_width: int
    image_height: int
    elapsed_ms: int


class RecognizeResponse(BaseModel):
    status: Literal["ok"] = "ok"
    model_id: str
    image_width: int
    image_height: int
    detections: list[PlatePrediction]
    elapsed_ms: int


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    detector_configured: bool
    model_id: str
    ocr_loaded: bool
    ocr_weights_path: str
    ocr_device: str
    local_alpr_loaded: bool
    local_alpr_east_path: str
    local_alpr_crnn_path: str
    yolo_detector_loaded: bool
    yolo_detector_path: str


class LocalALPRCandidateResponse(BaseModel):
    text: str
    confidence: float


class LocalRecognizeResponse(BaseModel):
    status: Literal["ok"] = "ok"
    top_prediction: str
    candidates: list[LocalALPRCandidateResponse]
    crops: list[list[int]]
    used_full_image_fallback: bool
    multi_line: bool
    image_width: int
    image_height: int
    elapsed_ms: int
