from __future__ import annotations

import time
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from LAOS.app.detector import LicensePlatePipeline, PipelineSettings
from central_api.adapters.base import CountryAdapter
from central_api.schemas import CountryInfo, CountryRecognitionResult, PlateResult, UnifiedBoundingBox


def _contains_lao(text: str) -> bool:
    return any("\u0e80" <= character <= "\u0eff" for character in text)


def _round_score(value: float) -> float:
    return round(float(value), 4)


class LaosAdapter(CountryAdapter):
    code = "laos"
    name = "Lao PDR"
    adapter_name = "laos-yolo-ocr"

    def __init__(self) -> None:
        self.base_dir = Path(__file__).resolve().parents[2] / "LAOS"
        self.plate_model_path = self.base_dir / "model" / "bestlaos_lpr.pt"
        self.ocr_model_path = self.base_dir / "model" / "ocrloas.pt"
        self.settings = PipelineSettings(
            conf=0.25,
            iou=0.45,
            imgsz=960,
            ocr_conf=0.2,
            ocr_imgsz=320,
        )
        self._pipeline: LicensePlatePipeline | None = None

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
                "plate_detector": str(self.plate_model_path),
                "ocr": str(self.ocr_model_path),
            },
            metadata={
                "weights_exist": self.plate_model_path.exists() and self.ocr_model_path.exists(),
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
        raw_result = pipeline.detect(image_bytes=image_bytes, settings=self.settings)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        plates = [self._normalize_detected_plate(plate) for plate in raw_result["plates"]]
        score, breakdown = self._score_recognize(raw_result, plates)

        return CountryRecognitionResult(
            country=self.code,
            country_name=self.name,
            task="recognize",
            adapter=self.adapter_name,
            plate_count=len(plates),
            image_width=raw_result["image_size"]["width"],
            image_height=raw_result["image_size"]["height"],
            plates=plates,
            score=score,
            score_breakdown=breakdown,
            elapsed_ms=elapsed_ms,
            models={
                "plate_detector": raw_result["plate_model"],
                "ocr": raw_result["ocr_model"],
            },
            metadata={
                "recognized_provinces": raw_result["recognized_provinces"],
                "recognized_texts": raw_result["recognized_texts"],
            },
            raw=self._debug_detect_result(raw_result) if include_debug else None,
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
        image = pipeline._read_image(image_bytes)
        prepared_image = pipeline._prepare_ocr_crop(image, self.settings)

        with pipeline.ocr_lock:
            ocr_result = pipeline.ocr_model.predict(
                source=np.array(prepared_image),
                conf=self.settings.ocr_conf,
                imgsz=self.settings.ocr_imgsz,
                verbose=False,
            )[0]

        tokens = pipeline._build_ocr_tokens(ocr_result, self.settings.ocr_dedupe_iou)
        province = pipeline._extract_province(tokens)
        layout_lines = pipeline._build_ocr_lines(tokens, prepared_image.height)
        raw_lines = [pipeline._join_tokens(line["tokens"], label_key="label") for line in layout_lines if line["tokens"]]
        layout_text_lines = [
            pipeline._join_tokens(line["tokens"], label_key="mapped_label") for line in layout_lines if line["tokens"]
        ]
        plate_tokens = [token for token in tokens if not pipeline._is_province_token(token)]
        plate_lines = pipeline._build_ocr_lines(plate_tokens, prepared_image.height)
        plate_text_lines = [
            pipeline._join_plate_tokens(line["tokens"], label_key="mapped_label") for line in plate_lines if line["tokens"]
        ]
        raw_plate_lines = [
            pipeline._join_plate_tokens(line["tokens"], label_key="label") for line in plate_lines if line["tokens"]
        ]
        text = " | ".join(plate_text_lines).strip()
        raw_text = " | ".join(raw_plate_lines).strip()
        token_confidence = _round_score(mean(token["confidence"] for token in tokens)) if tokens else None
        plate = PlateResult(
            index=1,
            text=text,
            raw_text=raw_text or None,
            confidence=token_confidence,
            metadata={
                "province": province,
                "layout_text": " | ".join(layout_text_lines),
                "raw_layout_text": " | ".join(raw_lines),
            },
        )
        score, breakdown = self._score_ocr(tokens=tokens, text=text, province=province)
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        return CountryRecognitionResult(
            country=self.code,
            country_name=self.name,
            task="ocr",
            adapter=self.adapter_name,
            plate_count=1 if text or tokens else 0,
            image_width=image.width,
            image_height=image.height,
            plates=[plate] if text or tokens else [],
            score=score,
            score_breakdown=breakdown,
            elapsed_ms=elapsed_ms,
            models={
                "ocr": self.ocr_model_path.name,
            },
            metadata={
                "recognized_province": province,
            },
            raw={
                "token_count": len(tokens),
                "tokens": tokens,
                "layout_lines": layout_text_lines,
                "raw_lines": raw_lines,
            }
            if include_debug
            else None,
        )

    def _ensure_pipeline(self) -> LicensePlatePipeline:
        if self._pipeline is None:
            self._pipeline = LicensePlatePipeline(self.plate_model_path, self.ocr_model_path)
        return self._pipeline

    @staticmethod
    def _bbox_from_xyxy(bbox: dict[str, float]) -> UnifiedBoundingBox:
        return UnifiedBoundingBox(
            left=int(round(bbox["x1"])),
            top=int(round(bbox["y1"])),
            right=int(round(bbox["x2"])),
            bottom=int(round(bbox["y2"])),
            width=round(float(bbox["width"]), 2),
            height=round(float(bbox["height"]), 2),
        )

    def _normalize_detected_plate(self, plate: dict[str, Any]) -> PlateResult:
        detection = plate["detection"]
        ocr = plate["ocr"]
        tokens = ocr.get("tokens") or []
        token_confidence = mean(token["confidence"] for token in tokens) if tokens else None
        detection_confidence = detection.get("confidence")

        confidence_values = [value for value in (detection_confidence, token_confidence) if value is not None]
        plate_confidence = _round_score(mean(confidence_values)) if confidence_values else None

        text = ocr["text_single_line"] or ocr["layout_text_single_line"] or ocr["raw_text_single_line"]
        raw_text = ocr["plate_raw_text_single_line"] or ocr["raw_text_single_line"]

        return PlateResult(
            index=int(plate["index"]),
            text=text,
            raw_text=raw_text or None,
            confidence=plate_confidence,
            bbox=self._bbox_from_xyxy(detection["bbox"]),
            metadata={
                "province": ocr["province"],
                "layout_text": ocr["layout_text_single_line"],
                "raw_layout_text": ocr["raw_text_single_line"],
                "crop_image_data_url": f"data:image/jpeg;base64,{plate['crop_image_base64']}",
            },
        )

    def _score_recognize(
        self,
        raw_result: dict[str, Any],
        plates: list[PlateResult],
    ) -> tuple[float, dict[str, float]]:
        texts = [plate.text for plate in plates if plate.text]
        provinces = [
            province
            for province in raw_result.get("recognized_provinces", [])
            if isinstance(province, str) and province.strip()
        ]
        confidences = [plate.confidence for plate in plates if plate.confidence is not None]
        combined_text = " ".join(texts + provinces)

        breakdown = {
            "plate_count": round(min(len(plates), 3) * 1.2, 4),
            "text_bonus": 1.5 if texts else 0.0,
            "province_bonus": 3.0 if provinces else 0.0,
            "lao_script_bonus": 4.0 if _contains_lao(combined_text) else 0.0,
            "confidence_bonus": _round_score((mean(confidences) if confidences else 0.0) * 2.0),
        }
        total = _round_score(sum(breakdown.values()))
        return total, breakdown

    def _score_ocr(
        self,
        *,
        tokens: list[dict[str, Any]],
        text: str,
        province: dict[str, Any],
    ) -> tuple[float, dict[str, float]]:
        province_name = str(province.get("name") or "")
        combined_text = f"{text} {province_name}".strip()
        token_confidence = mean(token["confidence"] for token in tokens) if tokens else 0.0

        breakdown = {
            "token_bonus": round(min(len(tokens), 8) * 0.35, 4),
            "text_bonus": 1.25 if text else 0.0,
            "province_bonus": 3.0 if province_name else 0.0,
            "lao_script_bonus": 4.0 if _contains_lao(combined_text) else 0.0,
            "confidence_bonus": _round_score(token_confidence * 1.5),
        }
        total = _round_score(sum(breakdown.values()))
        return total, breakdown

    @staticmethod
    def _debug_detect_result(raw_result: dict[str, Any]) -> dict[str, Any]:
        return {
            "count": raw_result["count"],
            "ocr_count": raw_result["ocr_count"],
            "recognized_texts": raw_result["recognized_texts"],
            "recognized_provinces": raw_result["recognized_provinces"],
            "recognized_texts_raw": raw_result["recognized_texts_raw"],
            "detections": raw_result["detections"],
            "plates": [
                {
                    "index": plate["index"],
                    "detection": plate["detection"],
                    "crop_bbox": plate["crop_bbox"],
                    "crop_size": plate["crop_size"],
                    "ocr": {
                        "count": plate["ocr"]["count"],
                        "text": plate["ocr"]["text"],
                        "text_single_line": plate["ocr"]["text_single_line"],
                        "layout_text_single_line": plate["ocr"]["layout_text_single_line"],
                        "raw_text_single_line": plate["ocr"]["raw_text_single_line"],
                        "province": plate["ocr"]["province"],
                        "tokens": plate["ocr"]["tokens"],
                    },
                }
                for plate in raw_result["plates"]
            ],
        }
