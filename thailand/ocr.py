from __future__ import annotations

import re
from statistics import mean
from typing import Any

import numpy as np
from ultralytics import YOLO

from thailand.perspective_segment import PerspectiveSegmenter
from thailand.scorer import ThaiPlateScorer


class ThaiLicensePlateOCR:
    def __init__(self, segment_model_path: str, ocr_model_path: str, province_model_path: str) -> None:
        self.segmenter = PerspectiveSegmenter(segment_model_path)
        self.yolo_ocr_model = YOLO(ocr_model_path)
        self.yolo_province_model = YOLO(province_model_path)
        self._scorer = ThaiPlateScorer()

    @staticmethod
    def split_license_plate(license_plate: str) -> tuple[str | None, str | None]:
        match = re.match(r"([^\d]+)(\d+)|(\d*)(\D+)(\d+)|(\d{2})(\d{4})|(\d{3})(\d{4})", license_plate)
        if match:
            if match.group(1) and match.group(2):
                return match.group(1), match.group(2)
            if match.group(3) and match.group(4) and match.group(5):
                return match.group(3) + match.group(4), match.group(5)
            if match.group(6) and match.group(7):
                return match.group(6), match.group(7)
            if match.group(8) and match.group(9):
                return match.group(8), match.group(9)
        return None, None

    @staticmethod
    def _extract_tokens(result) -> list[dict[str, Any]]:
        if result.boxes is None:
            return []

        tokens = []
        xyxy = result.boxes.xyxy.cpu().tolist()
        confs = result.boxes.conf.cpu().tolist()
        class_ids = result.boxes.cls.cpu().tolist()
        names = result.names

        for box, confidence, class_id in zip(xyxy, confs, class_ids):
            label = names.get(int(class_id), str(int(class_id)))
            tokens.append(
                {
                    "label": str(label),
                    "confidence": float(confidence),
                    "x1": float(box[0]),
                    "y1": float(box[1]),
                    "x2": float(box[2]),
                    "y2": float(box[3]),
                }
            )
        return tokens

    @staticmethod
    def _process_multiline_detections(tokens: list[dict[str, Any]], image_height: int) -> tuple[str, str | None, str | None]:
        lines: list[dict[str, Any]] = []
        threshold_y = 0.2 * image_height

        for index, token in enumerate(tokens):
            center_y = (token["y1"] + token["y2"]) / 2
            found_line = False
            for line in lines:
                if abs(center_y - line["cy"]) < threshold_y:
                    line["indices"].append(index)
                    all_centers = [
                        (tokens[item]["y1"] + tokens[item]["y2"]) / 2
                        for item in line["indices"]
                    ]
                    line["cy"] = float(mean(all_centers))
                    found_line = True
                    break
            if not found_line:
                lines.append({"cy": center_y, "indices": [index]})

        lines.sort(key=lambda line: line["cy"])
        for line in lines:
            line["indices"].sort(key=lambda item: tokens[item]["x1"])

        all_lines_text: list[str] = []
        for line in lines:
            line_text = ""
            previous_x = -100.0
            previous_conf = 0.0
            for index in line["indices"]:
                token = tokens[index]
                if abs(token["x1"] - previous_x) < 5:
                    if token["confidence"] > previous_conf:
                        line_text = line_text[:-1] + token["label"]
                else:
                    line_text += token["label"]
                previous_x = token["x1"]
                previous_conf = token["confidence"]
            all_lines_text.append(line_text)

        if len(all_lines_text) == 2:
            alphabet, number = all_lines_text
            name = "".join(all_lines_text)
        elif len(all_lines_text) == 1:
            only_line = all_lines_text[0]
            if only_line.isdigit():
                alphabet, number, name = "", only_line, only_line
            else:
                alphabet, number, name = only_line, "", only_line
        elif len(all_lines_text) > 2:
            max_indices = sorted(range(len(all_lines_text)), key=lambda item: len(all_lines_text[item]), reverse=True)[:2]
            max_indices.sort()
            alphabet, number = [all_lines_text[item] for item in max_indices]
            name = "".join(all_lines_text)
        else:
            name, alphabet, number = "", None, None

        return name, alphabet, number

    def _process_single_line_detections(self, tokens: list[dict[str, Any]]) -> tuple[str, str | None, str | None]:
        sorted_tokens = sorted(tokens, key=lambda item: item["x1"])
        text = ""
        previous_x = -100.0
        previous_conf = 0.0

        for token in sorted_tokens:
            if abs(token["x1"] - previous_x) < 5:
                if token["confidence"] > previous_conf:
                    text = text[:-1] + token["label"]
            else:
                text += token["label"]
            previous_x = token["x1"]
            previous_conf = token["confidence"]

        alphabet, number = self.split_license_plate(text)
        return text, alphabet, number

    def process_plate(self, image: np.ndarray, class_id: int = 0, vehicle_type: str | None = None) -> dict[str, Any]:
        height = image.shape[0]
        warped_plate, segmented_preview = self.segmenter.process_image(image)

        ocr_result = self.yolo_ocr_model(warped_plate, verbose=False)[0]
        province_result = self.yolo_province_model(warped_plate, conf=0.1, verbose=False)[0]

        tokens = self._extract_tokens(ocr_result)
        province_tokens = self._extract_tokens(province_result)

        if province_tokens:
            best_province = max(province_tokens, key=lambda item: item["confidence"])
            province = best_province["label"]
            province_confidence = round(float(best_province["confidence"]), 4)
        else:
            province = ""
            province_confidence = 0.0

        if class_id == 1:
            full_text, alphabet, number = self._process_multiline_detections(tokens, height)
        else:
            full_text, alphabet, number = self._process_single_line_detections(tokens)

        token_confidence = round(mean(token["confidence"] for token in tokens), 4) if tokens else 0.0
        format_score = self._scorer.score(
            raw_text=full_text,
            province=province or None,
            vehicle_type=vehicle_type,
        )

        return {
            "text": full_text,
            "alphabet": alphabet or "",
            "number": number or "",
            "province": province,
            "province_confidence": province_confidence,
            "tokens": tokens,
            "token_confidence": token_confidence,
            "format_score": format_score,
            "warped_plate": warped_plate,
            "segmented_preview": segmented_preview,
        }
