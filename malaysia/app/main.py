from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .core.config import get_settings
from .core.schemas import HealthResponse, LocalRecognizeResponse, OCRResponse, RecognizeResponse
from .services.local_alpr import LocalALPRWeightsMissingError
from .services.local_yolo_detector import LocalYOLOWeightsMissingError
from .services.pipeline import MalaysiaPlatePipeline
from .services.roboflow_detector import DetectorNotConfiguredError, DetectorRequestError


settings = get_settings()
pipeline = MalaysiaPlatePipeline(settings)
STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    pipeline.load()
    yield


app = FastAPI(
    title="Malaysia Plate Detect + OCR API",
    version="0.1.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _validate_upload(file: UploadFile, payload: bytes) -> None:
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image uploads are supported")


@app.get("/", response_model=HealthResponse)
def root() -> HealthResponse:
    return pipeline.health()


@app.get("/healthz", response_model=HealthResponse)
def healthz() -> HealthResponse:
    return pipeline.health()


@app.get("/ui")
def ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "ui.html")


@app.post("/v1/plates/ocr", response_model=OCRResponse)
async def ocr_only(file: UploadFile = File(...)) -> OCRResponse:
    payload = await file.read()
    _validate_upload(file, payload)
    try:
        return pipeline.ocr_only(payload)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/plates/recognize", response_model=RecognizeResponse)
async def detect_and_read(file: UploadFile = File(...)) -> RecognizeResponse:
    payload = await file.read()
    _validate_upload(file, payload)
    try:
        return pipeline.detect_and_read(payload)
    except DetectorNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except DetectorRequestError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/plates/recognize-local", response_model=RecognizeResponse)
async def recognize_local(file: UploadFile = File(...)) -> RecognizeResponse:
    payload = await file.read()
    _validate_upload(file, payload)
    try:
        return pipeline.detect_and_read_local_yolo(payload)
    except LocalYOLOWeightsMissingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/plates/recognize-east-local", response_model=LocalRecognizeResponse)
async def recognize_east_local(file: UploadFile = File(...)) -> LocalRecognizeResponse:
    payload = await file.read()
    _validate_upload(file, payload)
    try:
        return pipeline.recognize_local_east(payload)
    except LocalALPRWeightsMissingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
