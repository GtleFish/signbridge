FROM python:3.11-slim-trixie

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 SIGNBRIDGE_HOST=0.0.0.0
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0t64 libportaudio2 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY models/release/ models/release/
RUN python -c "from src.data.video_to_dataset import ensure_model; ensure_model()"

EXPOSE 5000
CMD ["python", "-m", "src.web.app"]
