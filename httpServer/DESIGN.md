# Design Document: Shared Memory Worker System

## Overview

This document describes the architecture and design decisions for the shared memory worker system with CUDA audio processing.

## Shared Memory Communication Structure

The system uses POSIX shared memory (`shm_open` + `mmap`) to create a shared region accessible by both the server and worker processes. The memory layout consists of:

### Ring Buffer for Requests
A lock-free single-producer-multiple-consumer ring buffer with 256 slots handles incoming requests. The server acts as producer, enqueuing requests by advancing the atomic `head` pointer. Workers compete to claim slots by atomically setting the `assigned_worker` field from -1 to their worker ID. The `tail` pointer advances when any worker successfully claims and processes a request.

### Per-Worker Response Slots
Each worker has a dedicated response slot (16 total maximum). This eliminates contention when workers write results - each worker writes only to its own slot. The server polls these slots for completed responses, matching them to pending requests by `task_id`.

### Memory Layout
```
SharedMem (total ~40MB):
├── head (8 bytes, atomic)
├── tail (8 bytes, atomic)
├── requests[256] (ring buffer, ~12MB)
│   └── ReqSlot: task_id, type, data, timestamp
├── responses[16] (per-worker, ~2MB)
│   └── RespSlot: task_id, type, result, timings
├── worker_active[16] (worker status flags)
├── worker_busy[16] (worker busy flags)
├── stream_state[16] (streaming context)
└── perf_counters (metrics)
```

## Synchronization Strategy

The system uses a **polling-based** approach with atomics rather than semaphores for the critical path:

1. **Request Enqueue**: Server uses atomic `head` increment with `memory_order_release` to make the new request visible.

2. **Request Dequeue**: Workers use `compare_exchange_strong` on the `assigned_worker` field to atomically claim exactly one task. Only the winning worker processes that request.

3. **Response Handoff**: Workers set `response.ready` to true with `memory_order_release`. Server polls this flag with `memory_order_acquire`.

4. **Worker Lifecycle**: Workers set `worker_active` on startup and clear it on shutdown. The dispatcher uses this to track available workers.

This lock-free design achieves sub-millisecond IPC overhead because there are no blocking system calls in the happy path.

## Bidirectional Audio Streaming Implementation

### Input Stream (Audio Chunks → CUDA)
Audio arrives in chunks via HTTP POST. Each chunk is placed in the shared memory request queue with metadata (sample rate, num_samples). Workers maintain per-stream state to handle overlapping windows:

- The first chunk of a stream (chunk_index=0) is processed directly
- Subsequent chunks prepend the overlap buffer (N_FFT - HOP_LENGTH samples from previous chunk)
- This ensures continuous mel spectrogram frames across chunk boundaries

### Output Stream (Mel Features → Client)
The response slot contains computed mel features. For streaming responses:
- Workers set `is_streaming=true` to indicate more data may follow
- The dispatcher tracks `sequence_num` to reconstruct frame order
- Partial results are sent as they become available using HTTP chunked transfer encoding

### Buffering Strategy
Double-buffering on the GPU side:
- Buffer A receives new audio while Buffer B is being processed
- CUDA streams enable overlapped H2D transfer, computation, and D2H transfer
- Pinned host memory (`cudaMallocHost`) enables async DMA

## GPU Memory Management Across Workers

### Single-GPU Shared Access
All workers share the same GPU with the following strategy:

1. **Per-Worker CUDA Context**: Each worker process creates its own CUDA context during initialization. CUDA's primary context sharing allows concurrent access.

2. **Thread-Safe Wrapper**: The `AudioProcessor` class uses a mutex to serialize GPU access within a single worker. This prevents race conditions on shared GPU buffers.

3. **Pre-allocated Buffers**: On initialization, each worker allocates:
   - Pinned host memory for async transfers (~160KB per worker)
   - Device audio buffer (~640KB)
   - cuFFT workspace (plan-dependent)
   - Mel output buffer (~3.2MB)

4. **Memory Reuse**: Buffers are reused across requests - no allocation on the hot path.

### Multi-GPU Extension (Bonus)
For multi-GPU systems, workers can be assigned to specific GPUs:
```cpp
cudaSetDevice(worker_id % num_gpus);
```
The dispatcher would route audio requests preferentially to workers on less-loaded GPUs.

## Performance Optimizations

### CUDA Kernel Fusion
The mel spectrogram computation fuses power spectrum and mel filterbank application:
1. FFT output → shared memory (avoid global write)
2. Apply mel filters using warp-level reductions
3. Log-scale and write final output

This reduces global memory traffic by ~50% versus separate kernels.

### Latency Minimization
- First-chunk-to-first-output is prioritized over throughput
- Small batch sizes (1-4 frames) for streaming scenarios
- Async memory copies overlap with computation
- Kernel launch overhead is amortized with CUDA graphs (optional)

### Throughput Optimization
- Batched cuFFT plans process multiple frames per launch
- Worker pool scales with CPU cores
- Ring buffer size (256) prevents queue starvation
