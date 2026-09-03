FROM python:3.11-slim

WORKDIR /app

# system deps for scipy/nibabel wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY data/fixture/ data/fixture/
COPY pyproject.toml .

ENV PYTHONPATH=/app/src
ENV MEDSCANQC_DATA_DIR=/app/data/fixture
ENV MEDSCANQC_CHECKPOINT=/app/checkpoints/unet3d.pt

EXPOSE 8000

CMD ["uvicorn", "medscanqc.api:app", "--host", "0.0.0.0", "--port", "8000"]
