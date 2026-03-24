# Malaysia Plate Detect + OCR API

FastAPI service for Malaysian license plate recognition using:

- Roboflow detector model: `malaysia-car-plate-number/3`
- CRNN OCR repo: `kfengtee/crnn-license-plate-OCR`

The API flow is:

1. upload an image
2. send the whole image to Roboflow detection
3. crop each detected plate
4. run CRNN OCR on each crop
5. return a single JSON response

## Endpoints

- `GET /healthz`
- `POST /v1/plates/ocr`
- `POST /v1/plates/recognize`
- `POST /v1/plates/recognize-local`
- `POST /v1/plates/recognize-east-local`

`/v1/plates/ocr` is useful for local OCR smoke tests even before a Roboflow API key is configured.

## Quick Start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

If you want the fully local EAST + CRNN endpoint, fetch the local ALPR weights once:

```bash
.venv/bin/gdown --folder 'https://drive.google.com/drive/folders/1vvRPgYCTC-mP3WnuzWCM066ycjjmillI?usp=sharing' \
  -O vendor/crnn_alpr/model/trained_model_weights
```

Set `ROBOFLOW_API_KEY` in `.env` only if you want the Roboflow-backed endpoint, then run:

```bash
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## Example Requests

OCR only on a pre-cropped plate:

```bash
curl -X POST \
  -F "file=@/absolute/path/to/plate-crop.jpg" \
  http://127.0.0.1:8000/v1/plates/ocr
```

Full detect + OCR:

```bash
curl -X POST \
  -F "file=@/absolute/path/to/car-image.jpg" \
  http://127.0.0.1:8000/v1/plates/recognize
```

Full local detect + OCR using `model/best.pt` + CRNN:

```bash
curl -X POST \
  -F "file=@/absolute/path/to/car-image.jpg" \
  http://127.0.0.1:8000/v1/plates/recognize-local
```

Legacy local ALPR using EAST + CRNN:

```bash
curl -X POST \
  -F "file=@/absolute/path/to/car-image.jpg" \
  http://127.0.0.1:8000/v1/plates/recognize-east-local
```

## Notes

- OCR weights are expected at `vendor/crnn_ocr/model/weights/best-fyp-improved.pth`
- Detector inference requires `ROBOFLOW_API_KEY`
- Roboflow confidence and overlap thresholds are still passed in the original `0-100` API format
- YOLO local detector weights are expected at `model/best.pt`
- YOLO crop padding is controlled by `YOLO_BBOX_PADDING_RATIO` and now defaults to `0.50`
- Local ALPR weights are expected at `vendor/crnn_alpr/model/trained_model_weights/`
