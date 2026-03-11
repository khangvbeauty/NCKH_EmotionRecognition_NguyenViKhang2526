FROM python:3.10-slim

# Chỉ cài libsndfile1 - đủ để xử lý WAV/audio
# Bỏ ffmpeg (835MB!) và git (không cần runtime)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Cài Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app
COPY . .

# HuggingFace yêu cầu port 7860
EXPOSE 7860

# Non-root user (HF security requirement)
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

CMD ["python", "hybrid_server.py"]