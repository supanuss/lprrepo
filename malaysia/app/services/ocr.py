from __future__ import annotations

from PIL import Image

from ..core.config import Settings

try:
    from malaysia.vendor.crnn_ocr.model.alpr import AutoLPR
except ImportError:
    from vendor.crnn_ocr.model.alpr import AutoLPR


class MalaysiaPlateOCR:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = AutoLPR(decoder=settings.ocr_decoder, normalise=settings.ocr_normalise)
        self.loaded = False

    @property
    def device(self) -> str:
        return str(self.model.device)

    def load(self) -> None:
        if self.loaded:
            return
        self.model.load(self.settings.ocr_weights_path)
        self.loaded = True

    def predict(self, image: Image.Image) -> str:
        if not self.loaded:
            self.load()
        return self.model.predict_image(image)
