from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from central_api.schemas import CountryInfo, CountryRecognitionResult


class CountryAdapter(ABC):
    code: str
    name: str
    adapter_name: str
    capabilities: tuple[str, ...] = ("recognize", "ocr")

    @property
    @abstractmethod
    def loaded(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def health(self) -> CountryInfo:
        raise NotImplementedError

    @abstractmethod
    def recognize(
        self,
        image_bytes: bytes,
        *,
        include_debug: bool = False,
        options: dict[str, Any] | None = None,
    ) -> CountryRecognitionResult:
        raise NotImplementedError

    @abstractmethod
    def ocr(
        self,
        image_bytes: bytes,
        *,
        include_debug: bool = False,
        options: dict[str, Any] | None = None,
    ) -> CountryRecognitionResult:
        raise NotImplementedError
