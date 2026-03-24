from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class CountryInfo(BaseModel):
    code: str
    name: str
    capabilities: list[str]
    enabled: bool = True
    loaded: bool = False
    models: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CountriesResponse(BaseModel):
    status: Literal["ok"] = "ok"
    countries: list[CountryInfo]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    countries: list[CountryInfo]


class UnifiedBoundingBox(BaseModel):
    left: int
    top: int
    right: int
    bottom: int
    width: float
    height: float


class PlateResult(BaseModel):
    index: int
    text: str
    raw_text: Optional[str] = None
    confidence: Optional[float] = None
    bbox: Optional[UnifiedBoundingBox] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CountryRecognitionResult(BaseModel):
    status: Literal["ok", "error"] = "ok"
    country: str
    country_name: str
    task: Literal["recognize", "ocr"]
    adapter: str
    plate_count: int = 0
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    plates: list[PlateResult] = Field(default_factory=list)
    score: float = 0.0
    score_breakdown: dict[str, float] = Field(default_factory=dict)
    elapsed_ms: Optional[int] = None
    models: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    raw: Optional[dict[str, Any]] = None


class UnifiedTaskResponse(BaseModel):
    status: Literal["ok"] = "ok"
    task: Literal["recognize", "ocr"]
    selection_mode: Literal["country", "auto"]
    requested_country: str
    resolved_country: str
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    best_result: CountryRecognitionResult
    candidates: list[CountryRecognitionResult]
