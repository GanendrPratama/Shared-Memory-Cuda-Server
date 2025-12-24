#!/bin/bash
# Cleanup script for shared memory worker system

echo "Cleaning up shared memory worker system..."

# Kill any running server and worker processes
pkill -f "./server" 2>/dev/null
pkill -f "./worker" 2>/dev/null

# Wait for processes to exit
sleep 1

# Remove shared memory
rm -f /dev/shm/cuda_worker_shm 2>/dev/null

# Remove semaphores (if any)
rm -f /dev/shm/sem.cuda_worker_* 2>/dev/null

echo "Cleanup complete."

# Verify
remaining=$(ls /dev/shm/ 2>/dev/null | grep cuda || echo "none")
echo "Remaining cuda files: $remaining"
