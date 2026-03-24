# Unified Multi-Country License Plate OCR API

API กลางสำหรับ OCR/LPR หลายประเทศ โดยตอนนี้รองรับ:

- `laos`
- `malaysia`
- `thailand`
- `auto` สำหรับให้ระบบลองทุกประเทศแล้วเลือกผลที่น่าเชื่อถือที่สุด

แนวคิดหลักคือแยกแต่ละประเทศเป็น `adapter` ทำให้เพิ่มประเทศใหม่ในอนาคตได้ง่าย:

1. เพิ่มไฟล์ adapter ใหม่ใน `central_api/adapters/`
2. normalize output ให้อยู่รูปแบบเดียวกัน
3. ลงทะเบียน adapter ใน `central_api/registry.py`

## Endpoints

- `GET /healthz`
- `GET /v1/countries`
- `POST /v1/plates/recognize?country=auto` สำหรับรูปเต็มที่ต้อง detect ป้ายก่อน
- `POST /v1/plates/ocr?country=auto` สำหรับรูปป้ายที่ crop มาแล้ว

## การรัน

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn central_api.main:app --host 0.0.0.0 --port 8000 --reload
```

เปิด docs ได้ที่:

```text
http://127.0.0.1:8000/docs
```

## ตัวอย่างเรียกใช้งาน

ตรวจจับ + OCR โดยให้ระบบเดาประเทศเอง:

```bash
curl -X POST "http://127.0.0.1:8000/v1/plates/recognize?country=auto" \
  -F "file=@/absolute/path/to/car-image.jpg"
```

ส่งรูปป้ายที่ crop มาแล้ว และบังคับใช้โมเดลลาว:

```bash
curl -X POST "http://127.0.0.1:8000/v1/plates/ocr?country=laos" \
  -F "file=@/absolute/path/to/plate-crop.jpg"
```

ส่งรูปป้ายที่ crop มาแล้ว และให้ระบบเลือกประเทศ:

```bash
curl -X POST "http://127.0.0.1:8000/v1/plates/ocr?country=auto" \
  -F "file=@/absolute/path/to/plate-crop.jpg"
```

## Response หลัก

ทุก endpoint หลักจะคืนค่าในรูปแบบเดียวกัน:

- `requested_country`: ประเทศที่ caller ขอ (`auto`, `laos`, `malaysia`, `thailand`)
- `resolved_country`: ประเทศที่ API เลือกใช้จริง
- `best_result`: ผลลัพธ์ที่ชนะ
- `candidates`: ผลของทุกประเทศที่ถูกลอง พร้อม score

ถ้าใช้ `country=auto` ระบบจะวิ่งทุก adapter แล้วจัดอันดับจาก score ที่คำนวณจาก detection, OCR text, confidence และ country-specific hints เช่น province/script/pattern ของแต่ละประเทศ
