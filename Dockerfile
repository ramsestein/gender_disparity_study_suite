FROM python:3.11-slim

WORKDIR /app

# Instalar FFmpeg
RUN apt-get update && apt-get install -y ffmpeg && rm -rf /var/lib/apt/lists/*

# Instalar dependencias Python
COPY pyproject.toml .
RUN pip install --no-cache-dir -e .

# Copiar codigo
COPY gender_disparity/ ./gender_disparity/

# Exponer puerto
EXPOSE 8000

CMD ["uvicorn", "gender_disparity.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
