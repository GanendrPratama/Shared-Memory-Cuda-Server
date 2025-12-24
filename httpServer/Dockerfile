# CUDA-enabled base image
FROM nvidia/cuda:11.8.0-devel-ubuntu22.04

# Install build dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    curl \
    python3 \
    python3-pip \
    python3-numpy \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies for testing
RUN pip3 install requests numpy scipy

# Set working directory
WORKDIR /app

# Copy source code
COPY . .

# Build the project
RUN mkdir -p build && cd build && \
    cmake .. && \
    make -j$(nproc)

# Expose HTTP port
EXPOSE 8000

# Default command: show usage
CMD ["bash", "-c", "echo 'Start server: ./build/server' && echo 'Start workers: ./build/worker <id>' && bash"]
