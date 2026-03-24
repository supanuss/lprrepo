from __future__ import annotations

import base64
from dataclasses import dataclass

import requests

from ..core.config import Settings


class DetectorNotConfiguredError(RuntimeError):
    pass


class DetectorRequestError(RuntimeError):
    pass


@dataclass(frozen=True)
class RoboflowDetection:
    class_name: str
    confidence: float
    x: float
    y: float
    width: float
    height: float
    raw: dict


class RoboflowDetector:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.session = requests.Session()

    def detect(self, image_bytes: bytes) -> tuple[dict, list[RoboflowDetection]]:
        if not self.settings.detector_configured:
            raise DetectorNotConfiguredError("ROBOFLOW_API_KEY is required for detector inference")

        payload = base64.b64encode(image_bytes).decode("ascii")
        url = f"{self.settings.roboflow_base_url}/{self.settings.roboflow_model_id}"
        params = {
            "api_key": self.settings.roboflow_api_key,
            "confidence": self.settings.roboflow_confidence,
            "overlap": self.settings.roboflow_overlap,
            "format": "json",
        }

        response = self.session.post(
            url,
            params=params,
            data=payload,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=self.settings.request_timeout_seconds,
        )

        if not response.ok:
            message = response.text
            try:
                message = response.json()
            except ValueError:
                pass
            raise DetectorRequestError(f"Roboflow request failed with status {response.status_code}: {message}")

        data = response.json()
        predictions = []
        for item in data.get("predictions", [])[: self.settings.max_predictions]:
            predictions.append(
                RoboflowDetection(
                    class_name=item.get("class", "plate"),
                    confidence=float(item.get("confidence", 0.0)),
                    x=float(item["x"]),
                    y=float(item["y"]),
                    width=float(item["width"]),
                    height=float(item["height"]),
                    raw=item,
                )
            )

        return data, predictions
