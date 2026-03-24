from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from central_api.registry import get_registry
from central_api.schemas import CountriesResponse, HealthResponse, UnifiedTaskResponse


STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Unified Multi-Country License Plate OCR API",
    version="1.0.0",
    description=(
        "Single API for multi-country license plate detection and OCR. "
        "Supports explicit country routing and auto-detection."
    ),
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _validate_upload(file: UploadFile, payload: bytes) -> None:
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image uploads are supported.")


def _run_task(
    task: str,
    country: str,
    image_bytes: bytes,
    include_debug: bool,
    options: dict[str, object] | None = None,
) -> UnifiedTaskResponse:
    registry = get_registry()

    try:
        requested_country = registry.normalize_country(country)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    adapters = registry.list() if requested_country == "auto" else [registry.get(requested_country)]
    results = []

    for adapter in adapters:
        try:
            result = (
                adapter.recognize(image_bytes, include_debug=include_debug, options=options)
                if task == "recognize"
                else adapter.ocr(
                    image_bytes,
                    include_debug=include_debug,
                    options=options,
                )
            )
        except Exception as exc:
            if requested_country != "auto":
                raise HTTPException(status_code=500, detail=f"{adapter.code} {task} failed: {exc}") from exc

            result = adapter.health()
            results.append(
                {
                    "status": "error",
                    "country": adapter.code,
                    "country_name": adapter.name,
                    "task": task,
                    "adapter": adapter.adapter_name,
                    "plate_count": 0,
                    "image_width": None,
                    "image_height": None,
                    "plates": [],
                    "score": 0.0,
                    "score_breakdown": {},
                    "elapsed_ms": None,
                    "models": result.models,
                    "metadata": {},
                    "error": str(exc),
                    "raw": None,
                }
            )
            continue

        results.append(result)

    successful = [result for result in results if getattr(result, "status", None) == "ok" and result.score >= 0]
    if not successful:
        raise HTTPException(status_code=500, detail=f"No country adapter succeeded for task '{task}'.")

    def result_rank(item):
        confidence_tiebreaker = max((plate.confidence or 0.0) for plate in item.plates) if item.plates else 0.0
        if item.score <= 0:
            return (item.score, 0, 0.0)
        return (item.score, item.plate_count, confidence_tiebreaker)

    best_result = sorted(successful, key=result_rank, reverse=True)[0]

    normalized_results = [
        result if hasattr(result, "model_dump") else result
        for result in sorted(
            results,
            key=lambda item: item["score"] if isinstance(item, dict) else item.score,
            reverse=True,
        )
    ]

    return UnifiedTaskResponse(
        task=task,
        selection_mode="auto" if requested_country == "auto" else "country",
        requested_country=requested_country,
        resolved_country=best_result.country,
        image_width=best_result.image_width,
        image_height=best_result.image_height,
        best_result=best_result,
        candidates=normalized_results,
    )


@app.get("/", response_model=CountriesResponse)
def root() -> CountriesResponse:
    registry = get_registry()
    return CountriesResponse(countries=[adapter.health() for adapter in registry.list()])


@app.get("/ui")
def ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "ui.html")


@app.get("/healthz", response_model=HealthResponse)
def healthz() -> HealthResponse:
    registry = get_registry()
    return HealthResponse(countries=[adapter.health() for adapter in registry.list()])


@app.get("/v1/countries", response_model=CountriesResponse)
def list_countries() -> CountriesResponse:
    registry = get_registry()
    return CountriesResponse(countries=[adapter.health() for adapter in registry.list()])


@app.post("/v1/plates/recognize", response_model=UnifiedTaskResponse)
async def recognize_plate(
    file: UploadFile = File(...),
    country: str = Query(default="auto", description="Country code or alias: auto, laos, malaysia, thailand"),
    class_id: int = Query(
        default=0,
        ge=0,
        le=1,
        description="Thailand OCR layout: 0=single-line/car, 1=multi-line/motorcycle-style",
    ),
    include_debug: bool = Query(default=False, description="Include normalized debug payloads per adapter."),
) -> UnifiedTaskResponse:
    payload = await file.read()
    _validate_upload(file, payload)
    return _run_task("recognize", country, payload, include_debug, options={"class_id": class_id})


@app.post("/v1/plates/ocr", response_model=UnifiedTaskResponse)
async def ocr_plate(
    file: UploadFile = File(...),
    country: str = Query(default="auto", description="Country code or alias: auto, laos, malaysia, thailand"),
    class_id: int = Query(
        default=0,
        ge=0,
        le=1,
        description="Thailand OCR layout: 0=single-line/car, 1=multi-line/motorcycle-style",
    ),
    include_debug: bool = Query(default=False, description="Include normalized debug payloads per adapter."),
) -> UnifiedTaskResponse:
    payload = await file.read()
    _validate_upload(file, payload)
    return _run_task("ocr", country, payload, include_debug, options={"class_id": class_id})
