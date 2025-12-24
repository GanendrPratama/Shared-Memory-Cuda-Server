# Shared Memory Worker System with HTTP API and CUDA Audio Processing

A high-performance server application using Oat++ HTTP framework with worker processes communicating via POSIX shared memory. Workers implement CUDA-based mel spectrogram computation for Whisper model preprocessing.

## Features

- **HTTP API** with Oat++ framework
- **Shared Memory IPC** using POSIX `shm_open` + `mmap`
- **CUDA Mel Spectrogram** processing with cuFFT
- **Bidirectional Streaming** for audio processing
- **Multi-worker** support with round-robin dispatching

## Prerequisites

- **C++17** compatible compiler (GCC 9+ or Clang 10+)
- **CMake 3.18+**
- **CUDA Toolkit 11.0+** with GPU (Compute Capability ≥ 7.5)
- **Linux** (Ubuntu 20.04/22.04 recommended)

## Build Instructions

```bash
# Clone and navigate to project
cd httpServer

# Create build directory
mkdir -p build && cd build

# Configure with CMake
cmake ..

# Build (may take a while due to Oat++ fetch)
make -j$(nproc)
```

The build produces:
- `server` - HTTP server executable
- `worker` - Worker process executable
- `test_ipc` - IPC unit tests

## Running the Server

### 1. Start the Server

```bash
cd build
./server
```

The server starts on `http://0.0.0.0:8000` and creates shared memory region.

### 2. Start Worker Processes

In separate terminals (or background):

```bash
# Start 4 workers (recommended)
./worker 0 &
./worker 1 &
./worker 2 &
./worker 3 &
```

Each worker needs a unique ID (0 to 15).

### 3. Verify Health

```bash
curl http://localhost:8000/health
# Response: OK

curl http://localhost:8000/metrics
# Response: {"total_requests":0,"active_workers":4,...}
```

## API Endpoints

### POST /process - Text Processing

```bash
curl -X POST http://localhost:8000/process \
  -H "Content-Type: application/json" \
  -d '{"message": "hello world"}'

# Response: {"result": "DLROW OLLEH", "processing_time_ns": 12345}
```

### POST /audio/stream - Audio Mel Spectrogram

```bash
# Generate test audio
python3 scripts/generate_test_audio.py -o test.raw -d 1.0

# Process audio
curl -X POST http://localhost:8000/audio/stream \
  -H "Content-Type: application/octet-stream" \
  --data-binary @test.raw

# Response: {"num_frames":98,"num_mels":80,"mel_features":[...],"gpu_time_ns":...}
```

### GET /metrics - Performance Metrics

```bash
curl http://localhost:8000/metrics
```

### GET /health - Health Check

```bash
curl http://localhost:8000/health
```

## CUDA Kernel Optimization

The mel spectrogram CUDA implementation uses a **fused kernel** approach that combines power spectrum computation with mel filterbank application in a single GPU pass. This minimizes global memory bandwidth requirements by:

1. Computing FFT power spectrum directly into shared memory
2. Applying mel filterbanks using warp-level parallel reductions
3. Performing log-scaling in-register before writing output

The implementation uses cuFFT for the STFT computation with batched transforms to process multiple frames concurrently. Pinned host memory enables async DMA transfers overlapped with computation.

## Benchmarking

```bash
# Quick benchmark
./scripts/benchmark.sh quick

# Full benchmark with validation
./scripts/benchmark.sh full

# Python test client
python3 scripts/perf_test.py --url http://localhost:8000 --mode both --requests 1000 --validate
```

## Performance Targets

| Metric | Target | Component |
|--------|--------|-----------|
| Text p50 latency | <5ms | POST /process |
| Text p95 latency | <15ms | POST /process |
| Text throughput | >10,000 rps | 4 workers |
| Audio RTF | >10x | CUDA processing |
| First-chunk latency | <50ms | POST /audio/stream |
| GPU utilization | >70% | Sustained load |

## Project Structure

```
httpServer/
├── CMakeLists.txt
├── README.md
├── DESIGN.md
├── Dockerfile
├── src/
│   ├── App.cpp              # Server entry point
│   ├── AppComponent.hpp     # Oat++ components
│   ├── controller/
│   │   └── ProcessController.hpp  # API endpoints
│   ├── dto/
│   │   └── MessageDto.hpp   # Data transfer objects
│   ├── dispatcher/
│   │   ├── dispatcher.hpp   # Task dispatching
│   │   └── dispatcher.cpp
│   ├── ipc/
│   │   ├── shared_memory.hpp  # IPC structures
│   │   └── shared_memory.cpp
│   ├── cuda/
│   │   ├── cuda_stream_manager.cuh
│   │   ├── mel_spectrogram.cu  # CUDA kernels
│   │   ├── audio_processor.hpp
│   │   └── audio_processor.cpp
│   └── worker/
│       └── worker.cpp       # Worker process
├── test/
│   └── test_ipc.cpp         # IPC unit tests
└── scripts/
    ├── perf_test.py         # Performance test client
    ├── generate_test_audio.py
    └── benchmark.sh
```

## Troubleshooting

### "No active workers"
Workers haven't connected yet. Start worker processes and verify they report "ready".

### CUDA out of memory
Reduce batch size or number of concurrent workers sharing the GPU.

### Shared memory permission denied
Run `sudo rm /dev/shm/cuda_worker_*` to clean stale shared memory.

### Build fails with cuFFT not found
Ensure CUDA toolkit is installed: `nvcc --version`

## License

MIT License
