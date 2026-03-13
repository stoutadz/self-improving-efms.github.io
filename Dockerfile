FROM python:3.10-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV MPLBACKEND=agg

# Install system dependencies for OpenGL rendering and other utilities
RUN apt-get update && apt-get install -y \
    libgl1-mesa-dev \
    libgl1-mesa-glx \
    libosmesa6-dev \
    libglew-dev \
    mesa-utils \
    patchelf \
    gcc \
    git \
    ffmpeg \
    libsm6 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# Copy uv from official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

# Set working directory
WORKDIR /app

# Copy project files
COPY pyproject.toml README.md ./
COPY pointmass_timer/ ./pointmass_timer/

# Install dependencies and project
RUN uv pip install --system torch --index-url https://download.pytorch.org/whl/cpu && \
    uv pip install --system -e .

# Create directory for checkpoints
RUN mkdir -p checkpoints

# Expose port for Jupyter (optional)
EXPOSE 8888

# Default command - you can override this
CMD ["uv", "run", "python", "-m", "pointmass_timer.main", "--mode", "all", "--config", "pointmass_timer/config/default.yaml"]