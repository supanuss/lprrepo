from __future__ import annotations

import base64
import re
import time
from io import BytesIO
from pathlib import Path
from statistics import mean

from PIL import Image

from central_api.adapters.base import CountryAdapter
from central_api.schemas import CountryInfo, CountryRecognitionResult, PlateResult, UnifiedBoundingBox
from malaysia.app.core.config import get_settings
from malaysia.app.services.pipeline import MalaysiaPlatePipeline


MALAYSIA_PLATE_PATTERN = re.compile(r"^[A-Z]{1,4}\d{1,4}[A-Z]{0,3}$")


def _round_score(value: float) -> float:
    return round(float(value), 4)


def _clean_plate_text(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def _contains_lao(text: str) -> bool:
    return any("\u0e80" <= character <= "\u0eff" for character in text)


def _plate_plausibility(text: str) -> float:
    cleaned = _clean_plate_text(text)
    if not cleaned:
        return 0.0

    score = 0.0
    if 4 <= len(cleaned) <= 10:
        score += 1.0
    if any(character.isalpha() for character in cleaned):
        score += 1.0
    if any(character.isdigit() for character in cleaned):
        score += 1.0
    if cleaned == text.replace(" ", "").upper():
        score += 0.5
    if MALAYSIA_PLATE_PATTERN.fullmatch(cleaned):
        score += 2.5
    return score


class MalaysiaAdapter(CountryAdapter):
    code = "malaysia"
    name = "Malaysia"
    adapter_name = "malaysia-yolo-crnn"

    def __init__(self) -> None:
        self.settings = get_settings()
        self.base_dir = Path(__file__).resolve().parents[2] / "malaysia"
        self._pipeline: MalaysiaPlatePipeline | None = None

    @property
    def loaded(self) -> bool:
        return self._pipeline is not None

    def health(self) -> CountryInfo:
        return CountryInfo(
            code=self.code,
            name=self.name,
            capabilities=list(self.capabilities),
            loaded=self.loaded,
            models={
                "plate_detector": str(self.settings.yolo_detector_path),
                "ocr": str(self.settings.ocr_weights_path),
                "east_detector": str(self.settings.local_alpr_east_path),
                "east_crnn": str(self.settings.local_alpr_crnn_path),
            },
            metadata={
                "weights_exist": self.settings.yolo_detector_path.exists() and self.settings.ocr_weights_path.exists(),
                "roboflow_configured": self.settings.detector_configured,
            },
        )

    def recognize(
        self,
        image_bytes: bytes,
        *,
        include_debug: bool = False,
        options: dict[str, Any] | None = None,
    ) -> CountryRecognitionResult:
        started = time.perf_counter()
        pipeline = self._ensure_pipeline()
        image = pipeline._open_image(image_bytes)
        raw_result = pipeline.detect_and_read_local_yolo(image_bytes)
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        plates = [
            PlateResult(
                index=index,
                text=detection.plate_text,
                raw_text=detection.plate_text,
                confidence=_round_score(detection.confidence),
                bbox=UnifiedBoundingBox(
                    left=detection.bbox.left,
                    top=detection.bbox.top,
                    right=detection.bbox.right,
                    bottom=detection.bbox.bottom,
                    width=round(float(detection.bbox.width), 2),
                    height=round(float(detection.bbox.height), 2),
                ),
                metadata={
                    "class_name": detection.class_name,
                    "crop_width": detection.crop_width,
                    "crop_height": detection.crop_height,
                    "crop_image_data_url": self._crop_image_data_url(image, detection.bbox),
                },
            )
            for index, detection in enumerate(raw_result.detections, start=1)
        ]
        score, breakdown = self._score_recognize(plates)

        return CountryRecognitionResult(
            country=self.code,
            country_name=self.name,
            task="recognize",
            adapter=self.adapter_name,
            plate_count=len(plates),
            image_width=raw_result.image_width,
            image_height=raw_result.image_height,
            plates=plates,
            score=score,
            score_breakdown=breakdown,
            elapsed_ms=elapsed_ms,
            models={
                "plate_detector": self.settings.yolo_detector_path.name,
                "ocr": self.settings.ocr_weights_path.name,
            },
            metadata={
                "model_id": raw_result.model_id,
                "detector_type": "local_yolo",
            },
            raw=raw_result.model_dump(by_alias=True) if include_debug else None,
        )

    def ocr(
        self,
        image_bytes: bytes,
        *,
        include_debug: bool = False,
        options: dict[str, Any] | None = None,
    ) -> CountryRecognitionResult:
        started = time.perf_counter()
        pipeline = self._ensure_pipeline()
        raw_result = pipeline.ocr_only(image_bytes)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        text = raw_result.plate_text
        plate = PlateResult(
            index=1,
            text=text,
            raw_text=text,
            metadata={
                "decoder": raw_result.decoder,
            },
        )
        score, breakdown = self._score_ocr(text=text)

        return CountryRecognitionResult(
            country=self.code,
            country_name=self.name,
            task="ocr",
            adapter=self.adapter_name,
            plate_count=1 if text else 0,
            image_width=raw_result.image_width,
            image_height=raw_result.image_height,
            plates=[plate] if text else [],
            score=score,
            score_breakdown=breakdown,
            elapsed_ms=elapsed_ms,
            models={
                "ocr": self.settings.ocr_weights_path.name,
            },
            metadata={
                "decoder": raw_result.decoder,
            },
            raw=raw_result.model_dump() if include_debug else None,
        )

    def _ensure_pipeline(self) -> MalaysiaPlatePipeline:
        if self._pipeline is None:
            self._pipeline = MalaysiaPlatePipeline(self.settings)
            self._pipeline.load()
        return self._pipeline

    def _score_recognize(self, plates: list[PlateResult]) -> tuple[float, dict[str, float]]:
        texts = [plate.text for plate in plates if plate.text]
        confidences = [plate.confidence for plate in plates if plate.confidence is not None]
        plausibility = [_plate_plausibility(text) for text in texts]
        combined_text = " ".join(texts)

        breakdown = {
            "plate_count": round(min(len(plates), 3) * 1.2, 4),
            "text_bonus": 1.0 if texts else 0.0,
            "plausibility_bonus": _round_score(mean(plausibility) if plausibility else 0.0),
            "confidence_bonus": _round_score((mean(confidences) if confidences else 0.0) * 2.0),
            "script_penalty": -3.0 if _contains_lao(combined_text) else 0.0,
        }
        total = _round_score(sum(breakdown.values()))
        return total, breakdown

    def _score_ocr(self, *, text: str) -> tuple[float, dict[str, float]]:
        cleaned = _clean_plate_text(text)
        breakdown = {
            "text_bonus": 1.0 if cleaned else 0.0,
            "plausibility_bonus": _round_score(_plate_plausibility(text)),
            "script_penalty": -3.0 if _contains_lao(text) else 0.0,
        }
        total = _round_score(sum(breakdown.values()))
        return total, breakdown

    @staticmethod
    def _crop_image_data_url(image: Image.Image, bbox) -> str:
        crop = image.crop((bbox.left, bbox.top, bbox.right, bbox.bottom))
        buffer = BytesIO()
        crop.save(buffer, format="JPEG", quality=92)
        encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return f"data:image/jpeg;base64,{encoded}"
