# PhinIsan-Recognizer Dockerfile
# Thai Traditional Isan Phin Music Pattern Recognition

FROM python:3.10-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV DEBIAN_FRONTEND=noninteractive

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    # Audio processing dependencies
    ffmpeg \
    libsndfile1 \
    libasound2-dev \
    portaudio19-dev \
    # Build tools
    build-essential \
    cmake \
    pkg-config \
    # Additional utilities
    curl \
    wget \
    git \
    # Clean up
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p dataset models logs exports audio_samples

# Set permissions
RUN chmod +x *.py

# Create non-root user
RUN groupadd -r appuser && useradd -r -g appuser appuser && \
    chown -R appuser:appuser /app
USER appuser

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import tensorflow as tf; print('TensorFlow version:', tf.__version__)" || exit 1

# Expose port for web interface
EXPOSE 7860

# Default command
CMD ["python", "app.py"]

# Alternative commands for different purposes
# Training: docker run --rm -v $(pwd)/dataset:/app/dataset phinisan-recognizer python 02_train_cnn.py
# Evaluation: docker run --rm -v $(pwd)/models:/app/models phinisan-recognizer python 04_evaluate.py
# Dataset download: docker run --rm -v $(pwd)/dataset:/app/dataset phinisan-recognizer python 01_download_dataset.py