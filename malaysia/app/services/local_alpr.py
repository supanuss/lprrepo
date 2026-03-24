from __future__ import annotations

from PIL import Image

from ..core.config import Settings

try:
    from malaysia.vendor.crnn_alpr.model.lpr_model import EASTCRNN, LocalALPRResult
except ImportError:
    from vendor.crnn_alpr.model.lpr_model import EASTCRNN, LocalALPRResult


class LocalALPRWeightsMissingError(RuntimeError):
    pass


class MalaysiaLocalALPR:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = EASTCRNN()
        self.loaded = False

    def _validate_weights(self) -> None:
        missing = []
        if not self.settings.local_alpr_east_path.exists():
            missing.append(str(self.settings.local_alpr_east_path))
        if not self.settings.local_alpr_crnn_path.exists():
            missing.append(str(self.settings.local_alpr_crnn_path))
        if missing:
            raise LocalALPRWeightsMissingError(f"Missing local ALPR weights: {', '.join(missing)}")

    def load(self) -> None:
        if self.loaded:
            return
        self._validate_weights()
        self.model.load(
            east_path=self.settings.local_alpr_east_path,
            crnn_path=self.settings.local_alpr_crnn_path,
        )
        self.loaded = True

    def predict(self, image: Image.Image) -> LocalALPRResult:
        if not self.loaded:
            self.load()
        return self.model.predict_image(image)
