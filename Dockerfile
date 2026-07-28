# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base

# Runtime OS deps for opencv (headless build still needs libgl/glib on some slim images)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first for better layer caching
COPY pyproject.toml requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY configs/ configs/
COPY app/ app/
RUN pip install --no-cache-dir --no-deps -e .

# Run as a non-root user
RUN useradd --create-home --uid 1000 appuser
USER appuser

EXPOSE 7860

RUN pip install --no-cache-dir --user gradio==5.4.0
ENV PATH="/home/appuser/.local/bin:${PATH}"

CMD ["python", "app/gradio_app.py"]
