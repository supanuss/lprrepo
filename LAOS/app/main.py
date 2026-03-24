from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .detector import LicensePlatePipeline, PipelineSettings


BASE_DIR = Path(__file__).resolve().parent.parent
PLATE_MODEL_PATH = BASE_DIR / "model" / "bestlaos_lpr.pt"
OCR_MODEL_PATH = BASE_DIR / "model" / "ocrloas.pt"
PLATE_FIXED_CONF = 0.25
PLATE_FIXED_IOU = 0.45
PLATE_FIXED_IMGSZ = 960
OCR_FIXED_CONF = 0.2
OCR_FIXED_IMGSZ = 320

app = FastAPI(
    title="LAOS License Plate OCR",
    version="1.0.0",
    description="FastAPI service for detecting license plates and running OCR with YOLO models.",
)
app.mount("/static", StaticFiles(directory=BASE_DIR / "app" / "static"), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "app" / "templates"))
pipeline = LicensePlatePipeline(PLATE_MODEL_PATH, OCR_MODEL_PATH)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "plate_model_name": PLATE_MODEL_PATH.name,
            "ocr_model_name": OCR_MODEL_PATH.name,
            "labels": list(pipeline.plate_labels.values()),
            "plate_fixed_conf": PLATE_FIXED_CONF,
            "plate_fixed_iou": PLATE_FIXED_IOU,
            "plate_fixed_imgsz": PLATE_FIXED_IMGSZ,
            "ocr_fixed_conf": OCR_FIXED_CONF,
            "ocr_fixed_imgsz": OCR_FIXED_IMGSZ,
        },
    )


@app.get("/api/health")
async def health() -> dict[str, object]:
    return {
        "status": "ok",
        "plate_model": PLATE_MODEL_PATH.name,
        "ocr_model": OCR_MODEL_PATH.name,
        "labels": pipeline.plate_labels,
        "ocr_labels": pipeline.ocr_labels,
        "ocr_display_labels": pipeline.ocr_display_labels,
        "ocr_label_map": pipeline.ocr_label_map,
        "plate_settings": {"conf": PLATE_FIXED_CONF, "iou": PLATE_FIXED_IOU, "imgsz": PLATE_FIXED_IMGSZ},
        "ocr_settings": {"conf": OCR_FIXED_CONF, "imgsz": OCR_FIXED_IMGSZ},
    }


@app.post("/api/detect")
async def detect_license_plate(file: UploadFile = File(...)) -> dict[str, object]:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        settings = PipelineSettings(
            conf=PLATE_FIXED_CONF,
            iou=PLATE_FIXED_IOU,
            imgsz=PLATE_FIXED_IMGSZ,
            ocr_conf=OCR_FIXED_CONF,
            ocr_imgsz=OCR_FIXED_IMGSZ,
        )
        result = pipeline.detect(image_bytes=image_bytes, settings=settings)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Detection failed: {exc}") from exc

    return {
        "filename": file.filename,
        "settings": {
            "conf": PLATE_FIXED_CONF,
            "iou": PLATE_FIXED_IOU,
            "imgsz": PLATE_FIXED_IMGSZ,
            "ocr_conf": OCR_FIXED_CONF,
            "ocr_imgsz": OCR_FIXED_IMGSZ,
        },
        **result,
    }
