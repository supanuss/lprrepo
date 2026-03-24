from __future__ import annotations

import base64
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO


OCR_LABEL_MAP = {
    "a": "ກ",
    "b": "ຂ",
    "c": "ຄ",
    "d": "ງ",
    "e": "ຈ",
    "f": "ສ",
    "g": "ຊ",
    "h": "ຍ",
    "i": "ດ",
    "j": "ຕ",
    "k": "ຖ",
    "l": "ທ",
    "m": "ນ",
    "n": "ບ",
    "o": "ປ",
    "p": "ຜ",
    "q": "ຝ",
    "r": "ພ",
    "s": "ຟ",
    "t": "ມ",
    "u": "ຢ",
    "v": "ຣ",
    "w": "ລ",
    "x": "ວ",
    "y": "ຫ",
    "z": "ອ",
    "aa": "ຮ",
    "PSL": "ຜົ້ງສາລີ",
    "LNT": "ຫຼວງນໍ້າທາ",
    "ODX": "ອຸດົມໄຊ",
    "BKE": "ບໍ່ແກ້ວ",
    "LPB": "ຫຼວງພະບາງ",
    "HPN": "ຫົວພັນ",
    "XAY": "ໄຊຍະບູລີ",
    "XKH": "ຊຽງຂວາງ",
    "VTE": "ວຽງຈັນ",
    "BKX": "ບໍລິຄຳໄຊ",
    "KMN": "ຄຳມ່ວນ",
    "SVK": "ສະຫວັນນະເຂດ",
    "XSB": "ໄຊສົມບູນ",
    "SLV": "ສາລະວັນ",
    "SKG": "ເຊກອງ",
    "CPS": "ຈຳປາສັກ",
    "ATT": "ອັດຕະປື",
}

PROVINCE_CODES = {
    code
    for code in OCR_LABEL_MAP
    if len(code) == 3 and code.isalpha() and code.upper() == code
}


@dataclass
class PipelineSettings:
    conf: float = 0.25
    iou: float = 0.45
    imgsz: int = 1280
    ocr_conf: float = 0.2
    ocr_imgsz: int = 320
    crop_pad_x_ratio: float = 0.18
    crop_pad_y_ratio: float = 0.35
    ocr_min_width: int = 800
    ocr_min_height: int = 280
    ocr_dedupe_iou: float = 0.55


class LicensePlatePipeline:
    def __init__(self, plate_model_path: str | Path, ocr_model_path: str | Path) -> None:
        self.plate_model_path = str(plate_model_path)
        self.ocr_model_path = str(ocr_model_path)
        self.plate_model = YOLO(self.plate_model_path)
        self.ocr_model = YOLO(self.ocr_model_path)
        self.plate_lock = Lock()
        self.ocr_lock = Lock()

    @property
    def plate_labels(self) -> dict[int, str]:
        return {int(key): value for key, value in self.plate_model.names.items()}

    @property
    def ocr_labels(self) -> dict[int, str]:
        return {int(key): value for key, value in self.ocr_model.names.items()}

    @property
    def ocr_display_labels(self) -> dict[int, str]:
        return {int(key): self._map_ocr_label(value) for key, value in self.ocr_model.names.items()}

    @property
    def ocr_label_map(self) -> dict[str, str]:
        return dict(OCR_LABEL_MAP)

    def detect(self, image_bytes: bytes, settings: PipelineSettings | None = None) -> dict[str, Any]:
        settings = settings or PipelineSettings()
        image = self._read_image(image_bytes)
        image_array = np.array(image)

        with self.plate_lock:
            results = self.plate_model.predict(
                source=image_array,
                conf=settings.conf,
                iou=settings.iou,
                imgsz=settings.imgsz,
                verbose=False,
            )

        result = results[0]
        detections = self._build_plate_detections(result)
        plates = [
            self._run_ocr_for_plate(index=index, image=image, detection=detection, settings=settings)
            for index, detection in enumerate(detections, start=1)
        ]

        annotated = result.plot(line_width=3)

        return {
            "plate_model": Path(self.plate_model_path).name,
            "ocr_model": Path(self.ocr_model_path).name,
            "count": len(detections),
            "ocr_count": sum(plate["ocr"]["count"] for plate in plates),
            "image_size": {"width": image.width, "height": image.height},
            "detections": detections,
            "plates": plates,
            "recognized_texts": [plate["ocr"]["text_single_line"] for plate in plates if plate["ocr"]["text_single_line"]],
            "recognized_provinces": [
                plate["ocr"]["province"]["name"]
                for plate in plates
                if plate["ocr"]["province"]["name"]
            ],
            "recognized_texts_raw": [
                plate["ocr"]["raw_text_single_line"] for plate in plates if plate["ocr"]["raw_text_single_line"]
            ],
            "annotated_image_base64": self._encode_cv2_image(annotated),
        }

    def _build_plate_detections(self, result: Any) -> list[dict[str, Any]]:
        detections = []

        if result.boxes is None:
            return detections

        xyxy = result.boxes.xyxy.cpu().tolist()
        confs = result.boxes.conf.cpu().tolist()
        class_ids = result.boxes.cls.cpu().tolist()

        for bbox, score, class_id in zip(xyxy, confs, class_ids):
            x1, y1, x2, y2 = bbox
            detections.append(
                {
                    "label": self.plate_labels.get(int(class_id), str(int(class_id))),
                    "class_id": int(class_id),
                    "confidence": round(float(score), 4),
                    "bbox": self._bbox_dict(x1, y1, x2, y2),
                }
            )

        return sorted(detections, key=lambda item: (item["bbox"]["y1"], item["bbox"]["x1"]))

    def _run_ocr_for_plate(
        self,
        *,
        index: int,
        image: Image.Image,
        detection: dict[str, Any],
        settings: PipelineSettings,
    ) -> dict[str, Any]:
        bbox = detection["bbox"]
        crop_bbox = self._expand_box(
            bbox["x1"],
            bbox["y1"],
            bbox["x2"],
            bbox["y2"],
            image.width,
            image.height,
            settings.crop_pad_x_ratio,
            settings.crop_pad_y_ratio,
        )
        crop = image.crop((crop_bbox["x1"], crop_bbox["y1"], crop_bbox["x2"], crop_bbox["y2"]))
        prepared_crop = self._prepare_ocr_crop(crop, settings)

        with self.ocr_lock:
            ocr_result = self.ocr_model.predict(
                source=np.array(prepared_crop),
                conf=settings.ocr_conf,
                imgsz=settings.ocr_imgsz,
                verbose=False,
            )[0]

        ocr_tokens = self._build_ocr_tokens(ocr_result, settings.ocr_dedupe_iou)
        province = self._extract_province(ocr_tokens)
        layout_lines = self._build_ocr_lines(ocr_tokens, prepared_crop.height)
        raw_text_lines = [self._join_tokens(line["tokens"], label_key="label") for line in layout_lines if line["tokens"]]
        layout_text_lines = [self._join_tokens(line["tokens"], label_key="mapped_label") for line in layout_lines if line["tokens"]]

        plate_tokens = [token for token in ocr_tokens if not self._is_province_token(token)]
        plate_lines = self._build_ocr_lines(plate_tokens, prepared_crop.height)
        text_lines = [self._join_plate_tokens(line["tokens"], label_key="mapped_label") for line in plate_lines if line["tokens"]]
        raw_plate_lines = [self._join_plate_tokens(line["tokens"], label_key="label") for line in plate_lines if line["tokens"]]
        raw_recognized_text = "\n".join(raw_text_lines)
        recognized_text = "\n".join(text_lines)
        layout_text = "\n".join(layout_text_lines)

        return {
            "index": index,
            "detection": detection,
            "crop_bbox": crop_bbox,
            "crop_size": {"width": crop.width, "height": crop.height},
            "crop_image_base64": self._encode_pil_image(crop),
            "ocr_annotated_image_base64": self._encode_cv2_image(ocr_result.plot(line_width=2)),
            "ocr": {
                "count": len(ocr_tokens),
                "text": recognized_text,
                "text_single_line": " | ".join(text_lines),
                "lines": text_lines,
                "plate_raw_text": "\n".join(raw_plate_lines),
                "plate_raw_text_single_line": " | ".join(raw_plate_lines),
                "plate_raw_lines": raw_plate_lines,
                "layout_text": layout_text,
                "layout_text_single_line": " | ".join(layout_text_lines),
                "layout_lines": layout_text_lines,
                "province": province,
                "raw_text": raw_recognized_text,
                "raw_text_single_line": " | ".join(raw_text_lines),
                "raw_lines": raw_text_lines,
                "tokens": ocr_tokens,
            },
        }

    def _build_ocr_tokens(self, result: Any, dedupe_iou: float) -> list[dict[str, Any]]:
        if result.boxes is None:
            return []

        raw_tokens = []
        xyxy = result.boxes.xyxy.cpu().tolist()
        confs = result.boxes.conf.cpu().tolist()
        class_ids = result.boxes.cls.cpu().tolist()

        for bbox, score, class_id in zip(xyxy, confs, class_ids):
            x1, y1, x2, y2 = bbox
            raw_label = self.ocr_labels.get(int(class_id), str(int(class_id)))
            raw_tokens.append(
                {
                    "label": raw_label,
                    "mapped_label": self._map_ocr_label(raw_label),
                    "class_id": int(class_id),
                    "confidence": round(float(score), 4),
                    "bbox": self._bbox_dict(x1, y1, x2, y2),
                    "center_x": round(float((x1 + x2) / 2), 2),
                    "center_y": round(float((y1 + y2) / 2), 2),
                    "height": round(float(y2 - y1), 2),
                }
            )

        deduped_tokens = []
        for token in sorted(raw_tokens, key=lambda item: item["confidence"], reverse=True):
            if any(self._iou(token["bbox"], kept["bbox"]) >= dedupe_iou for kept in deduped_tokens):
                continue
            deduped_tokens.append(token)

        return sorted(deduped_tokens, key=lambda item: (item["center_y"], item["center_x"]))

    def _build_ocr_lines(self, tokens: list[dict[str, Any]], crop_height: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []

        for token in tokens:
            matched_row = None
            for row in rows:
                tolerance = max(row["avg_height"] * 0.6, crop_height * 0.12)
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

        normalized_rows = []
        for row_index, row in enumerate(sorted(rows, key=lambda item: item["center_y"])):
            sorted_tokens = sorted(row["tokens"], key=lambda item: item["center_x"])
            normalized_rows.append(
                {
                    "row_index": row_index,
                    "tokens": [
                        {
                            **token,
                            "row_index": row_index,
                        }
                        for token in sorted_tokens
                    ],
                }
            )

        return normalized_rows

    @staticmethod
    def _join_tokens(tokens: list[dict[str, Any]], label_key: str = "label") -> str:
        text = ""
        previous = None

        for token in tokens:
            label = str(token.get(label_key) or token["label"])
            if not text:
                text = label
            elif len(label) == 1 and previous is not None and len(previous) == 1:
                text += label
            else:
                text += f" {label}"
            previous = label

        return text

    @staticmethod
    def _join_plate_tokens(tokens: list[dict[str, Any]], label_key: str = "label") -> str:
        text = ""
        previous_label = None

        for token in tokens:
            label = str(token.get(label_key) or token["label"])
            is_digit = label.isdigit()
            previous_is_digit = previous_label.isdigit() if previous_label else None

            if not text:
                text = label
            elif previous_is_digit != is_digit:
                text += f" {label}"
            elif not is_digit and previous_label is not None and len(label) == 1 and len(previous_label) == 1:
                text += label
            elif is_digit:
                text += label
            else:
                text += f" {label}"

            previous_label = label

        return text

    @staticmethod
    def _prepare_ocr_crop(crop: Image.Image, settings: PipelineSettings) -> Image.Image:
        scale = max(
            1.0,
            settings.ocr_min_width / max(crop.width, 1),
            settings.ocr_min_height / max(crop.height, 1),
        )
        scale = min(scale, 4.0)

        if scale > 1:
            resized = crop.resize(
                (int(round(crop.width * scale)), int(round(crop.height * scale))),
                Image.Resampling.LANCZOS,
            )
        else:
            resized = crop.copy()

        return ImageOps.autocontrast(resized)

    @staticmethod
    def _bbox_dict(x1: float, y1: float, x2: float, y2: float) -> dict[str, float]:
        return {
            "x1": round(float(x1), 2),
            "y1": round(float(y1), 2),
            "x2": round(float(x2), 2),
            "y2": round(float(y2), 2),
            "width": round(float(x2 - x1), 2),
            "height": round(float(y2 - y1), 2),
        }

    @staticmethod
    def _expand_box(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        image_width: int,
        image_height: int,
        pad_x_ratio: float,
        pad_y_ratio: float,
    ) -> dict[str, int]:
        width = x2 - x1
        height = y2 - y1
        pad_x = width * pad_x_ratio
        pad_y = height * pad_y_ratio

        return {
            "x1": max(0, int(round(x1 - pad_x))),
            "y1": max(0, int(round(y1 - pad_y))),
            "x2": min(image_width, int(round(x2 + pad_x))),
            "y2": min(image_height, int(round(y2 + pad_y))),
        }

    @staticmethod
    def _iou(box_a: dict[str, float], box_b: dict[str, float]) -> float:
        left = max(box_a["x1"], box_b["x1"])
        top = max(box_a["y1"], box_b["y1"])
        right = min(box_a["x2"], box_b["x2"])
        bottom = min(box_a["y2"], box_b["y2"])

        inter_width = max(0.0, right - left)
        inter_height = max(0.0, bottom - top)
        intersection = inter_width * inter_height

        area_a = max(0.0, box_a["width"]) * max(0.0, box_a["height"])
        area_b = max(0.0, box_b["width"]) * max(0.0, box_b["height"])
        denominator = area_a + area_b - intersection
        if denominator <= 0:
            return 0.0
        return intersection / denominator

    @staticmethod
    def _encode_pil_image(image: Image.Image) -> str:
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=92)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    @staticmethod
    def _encode_cv2_image(image: np.ndarray) -> str:
        buffer = BytesIO()
        Image.fromarray(image).save(buffer, format="JPEG", quality=92)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    @staticmethod
    def _read_image(image_bytes: bytes) -> Image.Image:
        try:
            return ImageOps.exif_transpose(Image.open(BytesIO(image_bytes))).convert("RGB")
        except UnidentifiedImageError as exc:
            raise ValueError("Unsupported image file.") from exc

    @staticmethod
    def _map_ocr_label(label: str) -> str:
        return OCR_LABEL_MAP.get(label, label)

    @staticmethod
    def _is_province_token(token: dict[str, Any]) -> bool:
        label = str(token["label"])
        return label in PROVINCE_CODES

    def _extract_province(self, tokens: list[dict[str, Any]]) -> dict[str, Any]:
        province_tokens = [token for token in tokens if self._is_province_token(token)]
        if not province_tokens:
            return {"code": "", "name": "", "confidence": 0.0}

        best_token = max(province_tokens, key=lambda item: item["confidence"])
        return {
            "code": str(best_token["label"]),
            "name": str(best_token["mapped_label"]),
            "confidence": round(float(best_token["confidence"]), 4),
        }
