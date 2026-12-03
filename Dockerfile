FROM python:3.12-slim

WORKDIR /app

# Install system dependencies (curl for healthcheck, ecCodes/HDF5/GLib for GRIB2/HDF5/OpenCV)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libeccodes0 \
    libhdf5-310 \
    libhdf5-hl-310 \
    libglib2.0-0t64 \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Ensure data directory exists
RUN mkdir -p /app/data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD curl -fsS http://localhost:8000/api/v1/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers", "--forwarded-allow-ips", "*"]
