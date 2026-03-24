# LAOS License Plate Detector + OCR

FastAPI + UI สำหรับตรวจจับป้ายทะเบียนจากโมเดล `model/bestlaos_lpr.pt`
แล้ว crop ป้ายไป OCR ต่อด้วย `model/lao_ocr.pt`

## วิธีรัน

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

จากนั้นเปิด `http://127.0.0.1:8000`

## API

- `GET /` หน้าเว็บอัปโหลดรูป
- `GET /api/health` เช็กสถานะ plate model และ OCR model
- `POST /api/detect` ส่งไฟล์ภาพแบบ `multipart/form-data`

ตัวอย่าง:

```bash
curl -X POST "http://127.0.0.1:8000/api/detect" \
  -F "file=@/path/to/image.jpg" \
  -F "conf=0.25" \
  -F "iou=0.45" \
  -F "imgsz=1280" \
  -F "ocr_conf=0.05"
```
