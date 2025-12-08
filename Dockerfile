# Dockerfile for StudyTime Prediction Service
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install PyTorch (CPU) first to avoid slow source builds, then other deps
RUN pip install --no-cache-dir torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Copy configuration file
COPY config.yml .

# Copy application code
COPY src/ ./src/
COPY app.py .

# Create necessary directories
RUN mkdir -p models data

# Expose port (default, can be overridden via config.yml or env)
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Run the application
# Note: Host and port are read from config.yml or can be overridden via environment variables
CMD ["python", "app.py"]
