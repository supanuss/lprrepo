from __future__ import annotations

import string
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from imutils.object_detection import non_max_suppression
from PIL import Image

try:
    from malaysia.vendor.crnn_alpr.model.crnn_model import CRNN
    from malaysia.vendor.crnn_alpr.model.utils import StrLabelConverter, max_idx, pred_conf
except ImportError:
    from vendor.crnn_alpr.model.crnn_model import CRNN
    from vendor.crnn_alpr.model.utils import StrLabelConverter, max_idx, pred_conf


ALPHABET = string.ascii_uppercase + string.digits


@dataclass
class LocalALPRCandidate:
    text: str
    confidence: float


@dataclass
class LocalALPRResult:
    top_prediction: str
    candidates: list[LocalALPRCandidate]
    crops: list[tuple[int, int, int, int]]
    used_full_image_fallback: bool
    multi_line: bool


def _safe_torch_load(path: str | Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def _decode_predictions(network: torch.nn.Module, image: Image.Image, transformer, device: torch.device, top_k: int):
    transformed = transformer(image.copy()).to(device)
    transformed = transformed.view(1, *transformed.size())

    with torch.inference_mode():
        predictions = network(transformed).detach().cpu().numpy().squeeze().transpose()

    ranked = pred_conf(predictions, num_top_results=top_k)
    converter = StrLabelConverter(ALPHABET)

    output = []
    for sequence, confidence in ranked:
        sequence_tensor = torch.IntTensor(sequence)
        sequence_size = torch.IntTensor([sequence_tensor.size(0)])
        text = converter.decode(sequence_tensor, sequence_size, raw=False).upper()
        output.append(LocalALPRCandidate(text=text, confidence=float(confidence)))
    return output


class EASTCRNN:
    def __init__(self) -> None:
        self.image_height = 32
        self.input_channels = 1
        self.num_classes = len(ALPHABET) + 1
        self.transformer = transforms.Compose(
            [
                transforms.Grayscale(),
                transforms.Resize((32, 100)),
                transforms.ToTensor(),
            ]
        )
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.layer_names = ["feature_fusion/Conv_7/Sigmoid", "feature_fusion/concat_3"]
        self.min_confidence = 0.95
        self.detector_width = 320
        self.detector_height = 160
        self.num_top_results = 5
        self.crop_ratio_threshold = 0.2
        self.intersection_ratio_threshold = 0.4
        self.extra_crop = 0.255
        self.east = None
        self.crnn = None

    def load(self, east_path: str | Path, crnn_path: str | Path) -> None:
        self.east = cv2.dnn.readNet(str(east_path))
        self.crnn = CRNN(self.image_height, self.input_channels, self.num_classes, hidden_size=256).to(self.device)
        state_dict = _safe_torch_load(crnn_path, self.device)
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        if any(key.startswith("module.") for key in state_dict.keys()):
            state_dict = {key.replace("module.", "", 1): value for key, value in state_dict.items()}
        self.crnn.load_state_dict(state_dict)
        self.crnn.eval()

    def predict_image(self, image: Image.Image) -> LocalALPRResult:
        if self.east is None or self.crnn is None:
            raise RuntimeError("Local ALPR model is not loaded")

        rgb = image.convert("RGB")
        bgr = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
        original_height, original_width = bgr.shape[:2]

        resized = cv2.resize(bgr, (self.detector_width, self.detector_height))
        ratio_width = original_width / float(self.detector_width)
        ratio_height = original_height / float(self.detector_height)

        blob = cv2.dnn.blobFromImage(
            resized,
            1.0,
            (self.detector_width, self.detector_height),
            (123.68, 116.78, 103.94),
            swapRB=True,
            crop=False,
        )

        self.east.setInput(blob)
        scores, geometry = self.east.forward(self.layer_names)
        boxes = self._decode_east(scores, geometry)
        crop_boxes = self._prepare_crop_boxes(boxes, ratio_width, ratio_height, original_width, original_height)

        grayscale = rgb.convert("L")
        multi_line = len(crop_boxes) == 2
        used_full_image_fallback = len(crop_boxes) != 2

        if multi_line:
            prediction_groups = []
            for crop_box in crop_boxes:
                crop = grayscale.crop(crop_box)
                prediction_groups.append(_decode_predictions(self.crnn, crop, self.transformer, self.device, self.num_top_results))

            top_prediction_1 = prediction_groups[0][0].text if prediction_groups[0] else ""
            top_prediction_2 = prediction_groups[1][0].text if prediction_groups[1] else ""
            alpha_ratio_1 = sum(char.isalpha() for char in top_prediction_1) / len(top_prediction_1) if top_prediction_1 else 0
            alpha_ratio_2 = sum(char.isalpha() for char in top_prediction_2) / len(top_prediction_2) if top_prediction_2 else 0
            if alpha_ratio_1 < alpha_ratio_2:
                prediction_groups[0], prediction_groups[1] = prediction_groups[1], prediction_groups[0]

            alpha_conf = np.asarray([candidate.confidence for candidate in prediction_groups[0]], dtype=float).reshape(-1, 1)
            numeric_conf = np.asarray([candidate.confidence for candidate in prediction_groups[1]], dtype=float).reshape(1, -1)
            cross_table = np.matmul(alpha_conf, numeric_conf)

            combined_candidates: list[LocalALPRCandidate] = []
            for _ in range(self.num_top_results):
                coordinates = max_idx(cross_table)
                if not coordinates:
                    break
                row, column = coordinates[0]
                combined_candidates.append(
                    LocalALPRCandidate(
                        text=prediction_groups[0][row].text + prediction_groups[1][column].text,
                        confidence=float(cross_table[row, column]),
                    )
                )
                cross_table[row, column] = -np.inf

            top_prediction = combined_candidates[0].text if combined_candidates else ""
            return LocalALPRResult(
                top_prediction=top_prediction,
                candidates=combined_candidates,
                crops=list(crop_boxes),
                used_full_image_fallback=False,
                multi_line=True,
            )

        candidates = _decode_predictions(self.crnn, grayscale, self.transformer, self.device, self.num_top_results)
        top_prediction = candidates[0].text if candidates else ""
        return LocalALPRResult(
            top_prediction=top_prediction,
            candidates=candidates,
            crops=list(crop_boxes),
            used_full_image_fallback=True,
            multi_line=False,
        )

    def _decode_east(self, scores: np.ndarray, geometry: np.ndarray):
        num_rows, num_cols = scores.shape[2:4]
        rectangles = []
        confidences = []

        for row in range(num_rows):
            scores_row = scores[0, 0, row]
            x_data_0 = geometry[0, 0, row]
            x_data_1 = geometry[0, 1, row]
            x_data_2 = geometry[0, 2, row]
            x_data_3 = geometry[0, 3, row]
            angles = geometry[0, 4, row]

            for col in range(num_cols):
                if scores_row[col] < self.min_confidence:
                    continue

                offset_x, offset_y = col * 4.0, row * 4.0
                angle = angles[col]
                cos = np.cos(angle)
                sin = np.sin(angle)
                height = x_data_0[col] + x_data_2[col]
                width = x_data_1[col] + x_data_3[col]

                end_x = int(offset_x + (cos * x_data_1[col]) + (sin * x_data_2[col]))
                end_y = int(offset_y - (sin * x_data_1[col]) + (cos * x_data_2[col]))
                start_x = int(end_x - width)
                start_y = int(end_y - height)

                rectangles.append((start_x, start_y, end_x, end_y))
                confidences.append(float(scores_row[col]))

        if not rectangles:
            return []
        return non_max_suppression(np.array(rectangles), probs=confidences)

    def _prepare_crop_boxes(self, boxes, ratio_width: float, ratio_height: float, image_width: int, image_height: int):
        crop_info = []
        for start_x, start_y, end_x, end_y in boxes:
            start_x = int(start_x * ratio_width)
            start_y = int(start_y * ratio_height)
            end_x = int(end_x * ratio_width)
            end_y = int(end_y * ratio_height)

            noise_x = (end_x - start_x) * self.extra_crop
            noise_y = (end_y - start_y) * self.extra_crop
            crop_box = (
                max(int(start_x - noise_x), 0),
                max(int(start_y - noise_y), 0),
                min(int(end_x + noise_x), image_width),
                min(int(end_y + noise_y), image_height),
            )
            crop_size = max(crop_box[2] - crop_box[0], 0) * max(crop_box[3] - crop_box[1], 0)
            crop_info.append({"crop_size": crop_size, "crop_coord": crop_box})

        if not crop_info:
            return []

        max_crop_size = max(item["crop_size"] for item in crop_info)
        filtered = [
            item for item in crop_info if max_crop_size and (item["crop_size"] / max_crop_size) > self.crop_ratio_threshold
        ]

        if len(filtered) == 2:
            box_1 = filtered[0]["crop_coord"]
            box_2 = filtered[1]["crop_coord"]
            x_intersection = np.intersect1d(np.arange(box_1[0], box_1[2]), np.arange(box_2[0], box_2[2]))
            y_intersection = np.intersect1d(np.arange(box_1[1], box_1[3]), np.arange(box_2[1], box_2[3]))
            if len(x_intersection) >= 2 and len(y_intersection) >= 2:
                area_intersection = np.diff(x_intersection[[0, -1]]) * np.diff(y_intersection[[0, -1]])
                area_1 = filtered[0]["crop_size"]
                area_2 = filtered[1]["crop_size"]
                ratio_1 = float(area_intersection / area_1) if area_1 else 0.0
                ratio_2 = float(area_intersection / area_2) if area_2 else 0.0
                if ratio_1 > self.intersection_ratio_threshold:
                    filtered = [filtered[1]]
                elif ratio_2 > self.intersection_ratio_threshold:
                    filtered = [filtered[0]]

        return [item["crop_coord"] for item in filtered]
