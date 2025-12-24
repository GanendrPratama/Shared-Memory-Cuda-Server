#!/bin/bash
# Startup script for shared memory worker system

NUM_WORKERS=${1:-4}
BUILD_DIR="$(dirname "$0")/../build"

# Cleanup any existing processes and shared memory
echo "Cleaning up previous instances..."
pkill -f "./server" 2>/dev/null
pkill -f "./worker" 2>/dev/null
rm -f /dev/shm/cuda_worker_shm 2>/dev/null
sleep 1

# Start server in background
echo "Starting server..."
"$BUILD_DIR/server" &
SERVER_PID=$!
sleep 1

# Check if server started
if ! kill -0 $SERVER_PID 2>/dev/null; then
    echo "ERROR: Server failed to start"
    exit 1
fi

echo "Server started (PID: $SERVER_PID)"

# Start workers
echo "Starting $NUM_WORKERS workers..."
for i in $(seq 0 $((NUM_WORKERS-1))); do
    "$BUILD_DIR/worker" $i &
    echo "  Worker $i started"
done

sleep 1
echo ""
echo "System ready!"
echo "  Server: http://localhost:8000"
echo "  Workers: $NUM_WORKERS"
echo ""
echo "Test with:"
echo "  curl -X POST http://localhost:8000/process -H 'Content-Type: application/json' -d '{\"message\": \"hello\"}'"
echo ""
echo "Press Ctrl+C to stop all processes"

# Wait for interrupt
trap "echo 'Shutting down...'; pkill -f './server'; pkill -f './worker'; rm -f /dev/shm/cuda_worker_shm; exit 0" SIGINT SIGTERM

wait
