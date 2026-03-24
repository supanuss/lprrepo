from __future__ import annotations

import pickle
import string
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from scipy.special import softmax

try:
    from malaysia.vendor.crnn_ocr.model.crnn import CRNN
    from malaysia.vendor.crnn_ocr.utils import ctc_beam_search, ctc_best_path
except ImportError:
    from vendor.crnn_ocr.model.crnn import CRNN
    from vendor.crnn_ocr.utils import ctc_beam_search, ctc_best_path


ALPHABET = string.ascii_uppercase + string.digits


class AutoLPR:
    def __init__(
        self,
        decoder: str = "bestPath",
        normalise: bool = True,
        prior_path: str | Path | None = None,
    ) -> None:
        self.image_height = 32
        self.input_channels = 1
        self.num_classes = len(ALPHABET) + 1
        self.decoder = decoder
        self.normalise = normalise
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.transformer = transforms.Compose(
            [
                transforms.Grayscale(),
                transforms.Resize(self.image_height),
                transforms.ToTensor(),
            ]
        )

        base_dir = Path(__file__).resolve().parents[1]
        resolved_prior_path = Path(prior_path) if prior_path else base_dir / "model" / "weights" / "prior.pkl"
        with resolved_prior_path.open("rb") as handle:
            self.prior = np.asarray(pickle.load(handle))

        self.crnn: CRNN | None = None

    def load(self, weights_path: str | Path) -> None:
        self.crnn = CRNN(self.image_height, self.input_channels, self.num_classes, hidden_size=256).to(self.device)
        try:
            state_dict = torch.load(weights_path, map_location=self.device, weights_only=True)
        except TypeError:
            state_dict = torch.load(weights_path, map_location=self.device)
        self.crnn.load_state_dict(state_dict)
        self.crnn.eval()

    def _decode(self, probabilities: np.ndarray) -> str:
        if self.decoder == "bestPath":
            return ctc_best_path(probabilities, ALPHABET)
        if self.decoder == "beamSearch":
            return ctc_beam_search(probabilities, ALPHABET)
        raise ValueError("decoder must be either 'bestPath' or 'beamSearch'")

    def predict_image(self, image: Image.Image) -> str:
        if self.crnn is None:
            raise RuntimeError("OCR model is not loaded")

        transformed = self.transformer(image.copy()).to(self.device)
        transformed = transformed.view(1, *transformed.size())

        with torch.inference_mode():
            predictions = self.crnn(transformed).detach().cpu().numpy().squeeze()

        predictions = np.hstack([predictions[:, 1:], predictions[:, [0]]])
        probabilities = softmax(predictions, axis=1)

        if self.normalise:
            probabilities = np.divide(probabilities, self.prior, out=np.zeros_like(probabilities), where=self.prior != 0)

        return self._decode(probabilities)

    def predict_path(self, image_path: str | Path) -> str:
        image = Image.open(image_path)
        return self.predict_image(image)
