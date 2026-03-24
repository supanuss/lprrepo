from __future__ import annotations

import time
from io import BytesIO

from PIL import Image

from ..core.config import Settings
from ..core.schemas import (
    BoundingBox,
    HealthResponse,
    LocalALPRCandidateResponse,
    LocalRecognizeResponse,
    OCRResponse,
    PlatePrediction,
    RecognizeResponse,
)
from .local_alpr import MalaysiaLocalALPR
from .local_yolo_detector import YOLODetection, LocalYOLOPlateDetector
from .ocr import MalaysiaPlateOCR
from .roboflow_detector import RoboflowDetection, RoboflowDetector


class MalaysiaPlatePipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.ocr = MalaysiaPlateOCR(settings)
        self.local_alpr = MalaysiaLocalALPR(settings)
        self.local_yolo_detector = LocalYOLOPlateDetector(settings)
        self.detector = RoboflowDetector(settings)

    def load(self) -> None:
        self.ocr.load()

    def health(self) -> HealthResponse:
        return HealthResponse(
            detector_configured=self.settings.detector_configured,
            model_id=self.settings.roboflow_model_id,
            ocr_loaded=self.ocr.loaded,
            ocr_weights_path=str(self.settings.ocr_weights_path),
            ocr_device=self.ocr.device,
            local_alpr_loaded=self.local_alpr.loaded,
            local_alpr_east_path=str(self.settings.local_alpr_east_path),
            local_alpr_crnn_path=str(self.settings.local_alpr_crnn_path),
            yolo_detector_loaded=self.local_yolo_detector.loaded,
            yolo_detector_path=str(self.settings.yolo_detector_path),
        )

    def ocr_only(self, image_bytes: bytes) -> OCRResponse:
        started = time.perf_counter()
        image = self._open_image(image_bytes)
        plate_text = self.ocr.predict(image)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return OCRResponse(
            plate_text=plate_text,
            decoder=self.settings.ocr_decoder,
            image_width=image.width,
            image_height=image.height,
            elapsed_ms=elapsed_ms,
        )

    def recognize_local_east(self, image_bytes: bytes) -> LocalRecognizeResponse:
        started = time.perf_counter()
        image = self._open_image(image_bytes)
        result = self.local_alpr.predict(image)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return LocalRecognizeResponse(
            top_prediction=result.top_prediction,
            candidates=[
                LocalALPRCandidateResponse(text=candidate.text, confidence=candidate.confidence)
                for candidate in result.candidates
            ],
            crops=[list(crop) for crop in result.crops],
            used_full_image_fallback=result.used_full_image_fallback,
            multi_line=result.multi_line,
            image_width=image.width,
            image_height=image.height,
            elapsed_ms=elapsed_ms,
        )

    def detect_and_read_local_yolo(self, image_bytes: bytes) -> RecognizeResponse:
        started = time.perf_counter()
        image = self._open_image(image_bytes)
        detections = self.local_yolo_detector.detect(image)

        results: list[PlatePrediction] = []
        for detection in detections:
            crop, bbox = self._crop_plate_from_xyxy(image, detection)
            plate_text = self.ocr.predict(crop)
            results.append(
                PlatePrediction(
                    **{
                        "class": detection.class_name,
                        "confidence": detection.confidence,
                        "bbox": bbox,
                        "plate_text": plate_text,
                        "crop_width": crop.width,
                        "crop_height": crop.height,
                    }
                )
            )

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return RecognizeResponse(
            model_id=str(self.settings.yolo_detector_path),
            image_width=image.width,
            image_height=image.height,
            detections=results,
            elapsed_ms=elapsed_ms,
        )

    def detect_and_read(self, image_bytes: bytes) -> RecognizeResponse:
        started = time.perf_counter()
        image = self._open_image(image_bytes)
        detector_response, detections = self.detector.detect(image_bytes)

        results: list[PlatePrediction] = []
        for detection in detections:
            crop, bbox = self._crop_plate(image, detection)
            plate_text = self.ocr.predict(crop)
            results.append(
                PlatePrediction(
                    **{
                        "class": detection.class_name,
                        "confidence": detection.confidence,
                        "bbox": bbox,
                        "plate_text": plate_text,
                        "crop_width": crop.width,
                        "crop_height": crop.height,
                    }
                )
            )

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        image_info = detector_response.get("image") or {}
        return RecognizeResponse(
            model_id=self.settings.roboflow_model_id,
            image_width=int(image_info.get("width", image.width)),
            image_height=int(image_info.get("height", image.height)),
            detections=results,
            elapsed_ms=elapsed_ms,
        )

    @staticmethod
    def _open_image(image_bytes: bytes) -> Image.Image:
        image = Image.open(BytesIO(image_bytes))
        return image.convert("RGB")

    def _crop_plate(self, image: Image.Image, detection: RoboflowDetection) -> tuple[Image.Image, BoundingBox]:
        horizontal_padding = detection.width * self.settings.bbox_padding_ratio
        vertical_padding = detection.height * self.settings.bbox_padding_ratio

        left = max(int(round(detection.x - (detection.width / 2) - horizontal_padding)), 0)
        top = max(int(round(detection.y - (detection.height / 2) - vertical_padding)), 0)
        right = min(int(round(detection.x + (detection.width / 2) + horizontal_padding)), image.width)
        bottom = min(int(round(detection.y + (detection.height / 2) + vertical_padding)), image.height)

        crop = image.crop((left, top, right, bottom))
        bbox = BoundingBox(
            x=detection.x,
            y=detection.y,
            width=detection.width,
            height=detection.height,
            left=left,
            top=top,
            right=right,
            bottom=bottom,
        )
        return crop, bbox

    def _crop_plate_from_xyxy(self, image: Image.Image, detection: YOLODetection) -> tuple[Image.Image, BoundingBox]:
        horizontal_padding = (detection.right - detection.left) * self.settings.yolo_bbox_padding_ratio
        vertical_padding = (detection.bottom - detection.top) * self.settings.yolo_bbox_padding_ratio

        left = max(int(round(detection.left - horizontal_padding)), 0)
        top = max(int(round(detection.top - vertical_padding)), 0)
        right = min(int(round(detection.right + horizontal_padding)), image.width)
        bottom = min(int(round(detection.bottom + vertical_padding)), image.height)

        crop = image.crop((left, top, right, bottom))
        bbox = BoundingBox(
            x=detection.x,
            y=detection.y,
            width=detection.width,
            height=detection.height,
            left=left,
            top=top,
            right=right,
            bottom=bottom,
        )
        return crop, bbox
