FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install --upgrade pip && python -m pip install -r requirements.txt

COPY central_api ./central_api
COPY LAOS ./LAOS
COPY malaysia ./malaysia
COPY thailand ./thailand
COPY README.md ./README.md

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "central_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
