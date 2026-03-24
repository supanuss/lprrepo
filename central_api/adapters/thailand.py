from __future__ import annotations

from pathlib import Path
from typing import Any

from central_api.adapters.base import CountryAdapter
from central_api.schemas import CountryInfo, CountryRecognitionResult, PlateResult, UnifiedBoundingBox
from thailand.pipeline import ThailandPipelineSettings, ThailandPlatePipeline


def _contains_thai(text: str) -> bool:
    return any("\u0e00" <= character <= "\u0e7f" for character in text)


def _round_score(value: float) -> float:
    return round(float(value), 4)


class ThailandAdapter(CountryAdapter):
    code = "thailand"
    name = "Thailand"
    adapter_name = "thailand-yolo-segment-ocr"

    def __init__(self) -> None:
        self.base_dir = Path(__file__).resolve().parents[2] / "thailand"
        self.detector_model_path = self.base_dir / "model" / "license_plate_11s_040925.pt"
        self.segment_model_path = self.base_dir / "model" / "licene_plate_segment_20250910_11l.pt"
        self.ocr_model_path = self.base_dir / "model" / "ocr2025-02-19-23-43-32_yolo11l.pt"
        self.province_model_path = self.base_dir / "model" / "province_24-09-2025.pt"
        self.settings = ThailandPipelineSettings(detector_conf=0.3, class_id=0, vehicle_type=None)
        self._pipeline: ThailandPlatePipeline | None = None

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
                "plate_detector": str(self.detector_model_path),
                "segment": str(self.segment_model_path),
                "ocr": str(self.ocr_model_path),
                "province": str(self.province_model_path),
            },
            metadata={
                "weights_exist": all(
                    path.exists()
                    for path in (
                        self.detector_model_path,
                        self.segment_model_path,
                        self.ocr_model_path,
                        self.province_model_path,
                    )
                ),
            },
        )

    def recognize(
        self,
        image_bytes: bytes,
        *,
        include_debug: bool = False,
        options: dict[str, Any] | None = None,
    ) -> CountryRecognitionResult:
        pipeline = self._ensure_pipeline()
        settings = self._resolve_settings(options)
        raw_result = pipeline.recognize(image_bytes=image_bytes, settings=settings)
        return self._build_result(
            raw_result=raw_result,
            task="recognize",
            include_debug=include_debug,
            settings=settings,
        )

    def ocr(
        self,
        image_bytes: bytes,
        *,
        include_debug: bool = False,
        options: dict[str, Any] | None = None,
    ) -> CountryRecognitionResult:
        pipeline = self._ensure_pipeline()
        settings = self._resolve_settings(options)
        raw_result = pipeline.ocr_only(image_bytes=image_bytes, settings=settings)
        return self._build_result(
            raw_result=raw_result,
            task="ocr",
            include_debug=include_debug,
            settings=settings,
        )

    def _ensure_pipeline(self) -> ThailandPlatePipeline:
        if self._pipeline is None:
            self._pipeline = ThailandPlatePipeline(
                detector_model_path=self.detector_model_path,
                segment_model_path=self.segment_model_path,
                ocr_model_path=self.ocr_model_path,
                province_model_path=self.province_model_path,
            )
        return self._pipeline

    def _resolve_settings(self, options: dict[str, Any] | None) -> ThailandPipelineSettings:
        class_id = self.settings.class_id
        vehicle_type = self.settings.vehicle_type
        if options:
            requested_class_id = options.get("class_id")
            if requested_class_id is not None:
                try:
                    class_id = 1 if int(requested_class_id) == 1 else 0
                except (TypeError, ValueError):
                    class_id = self.settings.class_id

            requested_vehicle_type = options.get("vehicle_type")
            if requested_vehicle_type:
                vehicle_type = str(requested_vehicle_type)

        return ThailandPipelineSettings(
            detector_conf=self.settings.detector_conf,
            class_id=class_id,
            vehicle_type=vehicle_type,
        )

    def _build_result(
        self,
        *,
        raw_result: dict[str, Any],
        task: str,
        include_debug: bool,
        settings: ThailandPipelineSettings,
    ) -> CountryRecognitionResult:
        plate = raw_result.get("plate")
        image_size = raw_result.get("image_size", {})

        if not plate:
            return CountryRecognitionResult(
                country=self.code,
                country_name=self.name,
                task=task,
                adapter=self.adapter_name,
                plate_count=0,
                image_width=image_size.get("width"),
                image_height=image_size.get("height"),
                plates=[],
                score=0.0,
                score_breakdown={},
                models={
                    "plate_detector": self.detector_model_path.name,
                    "segment": self.segment_model_path.name,
                    "ocr": self.ocr_model_path.name,
                    "province": self.province_model_path.name,
                },
                metadata={
                    "input_options": {
                        "class_id": settings.class_id,
                        "vehicle_type": settings.vehicle_type,
                    }
                },
                raw=raw_result if include_debug else None,
            )

        ocr = plate["ocr"]
        bbox = plate["bbox"]
        format_score = float((ocr.get("format_score") or {}).get("score") or 0.0)
        province = str(ocr.get("province") or "")
        text = str(ocr.get("text") or "")
        token_confidence = float(ocr.get("token_confidence") or 0.0)
        province_confidence = float(ocr.get("province_confidence") or 0.0)
        has_thai_text = _contains_thai(text)
        has_confident_province = bool(province and province_confidence >= 0.45)
        has_thai_signal = has_thai_text or has_confident_province

        breakdown = {
            "pattern_bonus": _round_score(format_score / (35.0 if has_thai_signal else 120.0)),
            "text_bonus": 1.0 if text and has_thai_signal else 0.2 if text else 0.0,
            "province_bonus": 2.0 if has_confident_province else 0.3 if province else 0.0,
            "thai_script_bonus": 3.0 if has_thai_text else 1.5 if has_confident_province else 0.0,
            "confidence_bonus": _round_score(token_confidence * (2.0 if has_thai_signal else 0.75)),
            "detection_bonus": _round_score(float(plate.get("detection_confidence") or 0.0) * (2.0 if has_thai_signal else 0.5))
            if task == "recognize"
            else 0.0,
            "mismatch_penalty": -2.5 if text and not has_thai_signal else 0.0,
        }
        score = _round_score(max(0.0, sum(breakdown.values())))

        plate_result = PlateResult(
            index=1,
            text=text,
            raw_text=text or None,
            confidence=_round_score(token_confidence),
            bbox=UnifiedBoundingBox(
                left=int(bbox["left"]),
                top=int(bbox["top"]),
                right=int(bbox["right"]),
                bottom=int(bbox["bottom"]),
                width=round(float(bbox["width"]), 2),
                height=round(float(bbox["height"]), 2),
            )
            if bbox
            else None,
            metadata={
                "province": {
                    "code": "",
                    "name": province,
                    "confidence": _round_score(province_confidence),
                },
                "alphabet": ocr.get("alphabet") or "",
                "number": ocr.get("number") or "",
                "crop_image_data_url": plate.get("crop_image_data_url") or "",
                "warped_image_data_url": plate.get("warped_image_data_url") or "",
                "segmented_preview_data_url": plate.get("segmented_preview_data_url") or "",
                "format_score": ocr.get("format_score") or {},
                "input_options": {
                    "class_id": settings.class_id,
                    "vehicle_type": settings.vehicle_type,
                },
            },
        )

        return CountryRecognitionResult(
            country=self.code,
            country_name=self.name,
            task=task,
            adapter=self.adapter_name,
            plate_count=1 if text or province else 0,
            image_width=image_size.get("width"),
            image_height=image_size.get("height"),
            plates=[plate_result] if text or province else [],
            score=score,
            score_breakdown=breakdown,
            models={
                "plate_detector": self.detector_model_path.name,
                "segment": self.segment_model_path.name,
                "ocr": self.ocr_model_path.name,
                "province": self.province_model_path.name,
            },
            metadata={
                "recognized_province": {
                    "code": "",
                    "name": province,
                    "confidence": _round_score(province_confidence),
                },
                "matched_pattern": (ocr.get("format_score") or {}).get("matched_pattern"),
                "has_thai_signal": has_thai_signal,
                "input_options": {
                    "class_id": settings.class_id,
                    "vehicle_type": settings.vehicle_type,
                },
            },
            raw=raw_result if include_debug else None,
        )
