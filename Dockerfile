FROM python:3.11-slim-trixie

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 SIGNBRIDGE_HOST=0.0.0.0
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0t64 libportaudio2 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
RUN python -m pip install --no-cache-dir gunicorn==27.0.1

COPY src/ src/
COPY models/release/ models/release/
RUN python -m src.web.browser_assets

EXPOSE 5000
CMD ["python", "-m", "src.web.app"]
