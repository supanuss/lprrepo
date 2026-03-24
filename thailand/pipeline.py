from __future__ import annotations

import base64
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from thailand.detector import LicensePlateDetector
from thailand.ocr import ThaiLicensePlateOCR


@dataclass
class ThailandPipelineSettings:
    detector_conf: float = 0.3
    class_id: int = 0
    vehicle_type: str | None = None


class ThailandPlatePipeline:
    def __init__(
        self,
        detector_model_path: str | Path,
        segment_model_path: str | Path,
        ocr_model_path: str | Path,
        province_model_path: str | Path,
    ) -> None:
        self.detector_model_path = str(detector_model_path)
        self.segment_model_path = str(segment_model_path)
        self.ocr_model_path = str(ocr_model_path)
        self.province_model_path = str(province_model_path)
        self.detector = LicensePlateDetector(self.detector_model_path)
        self.ocr = ThaiLicensePlateOCR(self.segment_model_path, self.ocr_model_path, self.province_model_path)

    def recognize(self, image_bytes: bytes, settings: ThailandPipelineSettings | None = None) -> dict[str, Any]:
        settings = settings or ThailandPipelineSettings()
        image = self._read_image(image_bytes)
        detection = self.detector.detect_license_plate(image, conf=settings.detector_conf)

        if detection is None:
            return {
                "count": 0,
                "image_size": {"width": int(image.shape[1]), "height": int(image.shape[0])},
                "plate": None,
            }

        ocr_result = self.ocr.process_plate(
            detection["crop"],
            class_id=settings.class_id,
            vehicle_type=settings.vehicle_type,
        )

        return {
            "count": 1,
            "image_size": {"width": int(image.shape[1]), "height": int(image.shape[0])},
            "plate": {
                "bbox": detection["bbox"],
                "detection_confidence": detection["confidence"],
                "crop_image_data_url": self._encode_cv2_image(detection["crop"]),
                "warped_image_data_url": self._encode_cv2_image(ocr_result["warped_plate"]),
                "segmented_preview_data_url": self._encode_cv2_image(ocr_result["segmented_preview"]),
                "ocr": self._normalize_ocr_result(ocr_result),
            },
        }

    def ocr_only(self, image_bytes: bytes, settings: ThailandPipelineSettings | None = None) -> dict[str, Any]:
        settings = settings or ThailandPipelineSettings()
        image = self._read_image(image_bytes)
        ocr_result = self.ocr.process_plate(
            image,
            class_id=settings.class_id,
            vehicle_type=settings.vehicle_type,
        )
        return {
            "count": 1 if ocr_result["text"] or ocr_result["province"] else 0,
            "image_size": {"width": int(image.shape[1]), "height": int(image.shape[0])},
            "plate": {
                "bbox": None,
                "detection_confidence": None,
                "crop_image_data_url": self._encode_cv2_image(image),
                "warped_image_data_url": self._encode_cv2_image(ocr_result["warped_plate"]),
                "segmented_preview_data_url": self._encode_cv2_image(ocr_result["segmented_preview"]),
                "ocr": self._normalize_ocr_result(ocr_result),
            },
        }

    @staticmethod
    def _normalize_ocr_result(result: dict[str, Any]) -> dict[str, Any]:
        return {
            "text": result["text"],
            "alphabet": result["alphabet"],
            "number": result["number"],
            "province": result["province"],
            "province_confidence": result["province_confidence"],
            "token_confidence": result["token_confidence"],
            "tokens": result["tokens"],
            "format_score": result["format_score"],
        }

    @staticmethod
    def _read_image(image_bytes: bytes) -> np.ndarray:
        array = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Unsupported image file.")
        return image

    @staticmethod
    def _encode_cv2_image(image: np.ndarray) -> str:
        if image is None or image.size == 0:
            return ""
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        buffer = BytesIO()
        Image.fromarray(rgb).save(buffer, format="JPEG", quality=92)
        return f"data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode('utf-8')}"
