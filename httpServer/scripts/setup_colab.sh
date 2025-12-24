#!/bin/bash
# ============================================================================
# Kolosal HTTP Server - Google Colab Setup Script
# ============================================================================
# This script builds and runs the CUDA HTTP server on Google Colab.
# 
# Usage:
#   1. Upload your httpServer folder to Colab
#   2. Run: chmod +x setup_colab.sh && ./setup_colab.sh
# ============================================================================

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}╔════════════════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║       Kolosal HTTP Server - Colab Setup Script              ║${NC}"
echo -e "${BLUE}╚════════════════════════════════════════════════════════════╝${NC}"
echo ""

# ============================================================================
# Step 1: Check GPU
# ============================================================================
echo -e "${YELLOW}[1/6] Checking GPU availability...${NC}"

if command -v nvidia-smi &> /dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
    if [ -n "$GPU_NAME" ]; then
        echo -e "${GREEN}  ✓ GPU found: $GPU_NAME${NC}"
    else
        echo -e "${RED}  ✗ No GPU detected. Make sure you're using a GPU runtime!${NC}"
        exit 1
    fi
else
    echo -e "${RED}  ✗ nvidia-smi not found. Is CUDA installed?${NC}"
    exit 1
fi

# Check CUDA compiler
if command -v nvcc &> /dev/null; then
    CUDA_VERSION=$(nvcc --version | grep release | awk '{print $6}' | cut -d',' -f1)
    echo -e "${GREEN}  ✓ CUDA version: $CUDA_VERSION${NC}"
else
    echo -e "${RED}  ✗ nvcc not found. CUDA toolkit not installed!${NC}"
    exit 1
fi

# ============================================================================
# Step 2: Install dependencies
# ============================================================================
echo ""
echo -e "${YELLOW}[2/6] Installing dependencies...${NC}"

apt-get update -qq
apt-get install -y -qq cmake build-essential > /dev/null 2>&1
pip install -q pyngrok requests numpy

echo -e "${GREEN}  ✓ Dependencies installed${NC}"

# ============================================================================
# Step 3: Build the project
# ============================================================================
echo ""
echo -e "${YELLOW}[3/6] Building project (this may take 5-10 minutes)...${NC}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p build
cd build

# Configure
echo "  Configuring..."
cmake .. -DCMAKE_BUILD_TYPE=Release > cmake_output.txt 2>&1

if grep -q "CUDA Support: TRUE" cmake_output.txt; then
    echo -e "${GREEN}  ✓ CMake configured with CUDA support${NC}"
else
    echo -e "${YELLOW}  ⚠ CMake configured without CUDA (check cmake_output.txt)${NC}"
fi

# Build
echo "  Building..."
make -j$(nproc) > build_output.txt 2>&1

if [ -f "server" ] && [ -f "worker" ]; then
    echo -e "${GREEN}  ✓ Build successful!${NC}"
    echo "    - server:   $(ls -lh server | awk '{print $5}')"
    echo "    - worker:   $(ls -lh worker | awk '{print $5}')"
    echo "    - test_ipc: $(ls -lh test_ipc | awk '{print $5}')"
else
    echo -e "${RED}  ✗ Build failed! Check build_output.txt for details${NC}"
    tail -20 build_output.txt
    exit 1
fi

# ============================================================================
# Step 4: Clean up old shared memory
# ============================================================================
echo ""
echo -e "${YELLOW}[4/6] Cleaning up old shared memory...${NC}"

rm -f /dev/shm/cuda_worker_* 2>/dev/null || true
echo -e "${GREEN}  ✓ Shared memory cleaned${NC}"

# ============================================================================
# Step 5: Start server and workers
# ============================================================================
echo ""
echo -e "${YELLOW}[5/6] Starting server and workers...${NC}"

# Start server
./server > server.log 2>&1 &
SERVER_PID=$!
sleep 2

if ps -p $SERVER_PID > /dev/null; then
    echo -e "${GREEN}  ✓ Server started (PID: $SERVER_PID)${NC}"
else
    echo -e "${RED}  ✗ Server failed to start!${NC}"
    cat server.log
    exit 1
fi

# Start workers
NUM_WORKERS=4
WORKER_PIDS=()

for i in $(seq 0 $((NUM_WORKERS-1))); do
    ./worker $i > worker_$i.log 2>&1 &
    WORKER_PIDS+=($!)
    echo "    Worker $i started (PID: ${WORKER_PIDS[$i]})"
done

sleep 2
echo -e "${GREEN}  ✓ $NUM_WORKERS workers started${NC}"

# ============================================================================
# Step 6: Test endpoints
# ============================================================================
echo ""
echo -e "${YELLOW}[6/6] Testing endpoints...${NC}"

# Health check
if curl -s http://localhost:8000/health | grep -q "OK"; then
    echo -e "${GREEN}  ✓ Health check: OK${NC}"
else
    echo -e "${RED}  ✗ Health check failed${NC}"
fi

# Metrics
METRICS=$(curl -s http://localhost:8000/metrics 2>/dev/null)
if [ -n "$METRICS" ]; then
    echo -e "${GREEN}  ✓ Metrics endpoint working${NC}"
else
    echo -e "${RED}  ✗ Metrics endpoint failed${NC}"
fi

# ============================================================================
# Summary
# ============================================================================
echo ""
echo -e "${BLUE}╔════════════════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║                    SETUP COMPLETE!                          ║${NC}"
echo -e "${BLUE}╚════════════════════════════════════════════════════════════╝${NC}"
echo ""
echo "Server running on: http://localhost:8000"
echo ""
echo "PIDs:"
echo "  Server: $SERVER_PID"
echo "  Workers: ${WORKER_PIDS[*]}"
echo ""
echo "Logs:"
echo "  Server:  $SCRIPT_DIR/build/server.log"
echo "  Workers: $SCRIPT_DIR/build/worker_*.log"
echo ""
echo -e "${YELLOW}To expose via ngrok, run in Python:${NC}"
echo "  from pyngrok import ngrok"
echo "  ngrok.set_auth_token('YOUR_TOKEN')"
echo "  url = ngrok.connect(8000)"
echo "  print(url)"
echo ""
echo -e "${YELLOW}To stop everything:${NC}"
echo "  kill $SERVER_PID ${WORKER_PIDS[*]}"
echo ""
