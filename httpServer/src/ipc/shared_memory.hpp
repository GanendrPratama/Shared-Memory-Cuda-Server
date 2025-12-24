#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <semaphore.h>
#include <string>

namespace ipc {

// Constants for shared memory layout
constexpr size_t RING_CAPACITY = 256;
constexpr size_t TEXT_CHUNK_SIZE = 4096;
constexpr size_t AUDIO_CHUNK_SIZE = 16384; // ~1 sec at 16kHz (16-bit samples)
constexpr size_t MEL_BINS = 80;
constexpr size_t MAX_MEL_FRAMES = 100;
constexpr size_t MAX_WORKERS = 16;
constexpr const char *SHM_NAME = "/cuda_worker_shm";
constexpr const char *SEM_REQUEST_NAME = "/cuda_worker_sem_req";
constexpr const char *SEM_RESPONSE_PREFIX = "/cuda_worker_sem_resp_";

// Task types
enum class TaskType : uint32_t { TEXT_PROCESS = 0, AUDIO_PROCESS = 1 };

// Request slot structure
struct alignas(64) ReqSlot {
  uint64_t task_id;
  TaskType type;
  uint32_t len;
  uint64_t enqueue_timestamp_ns;
  int32_t assigned_worker; // -1 if unassigned
  std::atomic<bool> ready;

  union {
    char text_data[TEXT_CHUNK_SIZE];
    struct {
      uint32_t sample_rate;
      uint32_t num_samples;
      int16_t audio_data[AUDIO_CHUNK_SIZE];
    } audio;
  };

  // Copy data fields (excluding atomic ready flag)
  void copyDataFrom(const ReqSlot &other) {
    task_id = other.task_id;
    type = other.type;
    len = other.len;
    enqueue_timestamp_ns = other.enqueue_timestamp_ns;
    assigned_worker = other.assigned_worker;
    // Don't copy ready flag - it's managed separately
    if (type == TaskType::TEXT_PROCESS) {
      std::memcpy(text_data, other.text_data, len);
    } else {
      audio.sample_rate = other.audio.sample_rate;
      audio.num_samples = other.audio.num_samples;
      std::memcpy(audio.audio_data, other.audio.audio_data,
                  other.audio.num_samples * sizeof(int16_t));
    }
  }
};

// Response slot structure
struct alignas(64) RespSlot {
  uint64_t task_id;
  TaskType type;
  uint32_t len;
  bool is_streaming;
  uint64_t processing_time_ns;
  uint64_t gpu_time_ns;
  std::atomic<bool> ready;

  union {
    char text_result[TEXT_CHUNK_SIZE];
    float mel_features[MEL_BINS * MAX_MEL_FRAMES];
  };

  // Copy data fields (excluding atomic ready flag)
  void copyDataFrom(const RespSlot &other) {
    task_id = other.task_id;
    type = other.type;
    len = other.len;
    is_streaming = other.is_streaming;
    processing_time_ns = other.processing_time_ns;
    gpu_time_ns = other.gpu_time_ns;
    // Don't copy ready flag - it's managed separately
    if (type == TaskType::TEXT_PROCESS) {
      std::memcpy(text_result, other.text_result, len);
    } else {
      std::memcpy(mel_features, other.mel_features, len * sizeof(float));
    }
  }
};

// Stream state for bidirectional audio
struct StreamState {
  std::atomic<bool> active;
  uint32_t sequence_num;
  uint32_t total_samples_processed;
};

// Performance counters
struct PerfCounters {
  std::atomic<uint64_t> total_requests;
  std::atomic<uint64_t> total_audio_samples;
  std::atomic<uint64_t> total_gpu_time_ns;
  std::atomic<uint64_t> queue_full_count;
};

// Main shared memory structure
struct SharedMem {
  // Ring buffer indices
  std::atomic<size_t> head;
  std::atomic<size_t> tail;

  // Request ring buffer
  ReqSlot requests[RING_CAPACITY];

  // Per-worker response slots
  RespSlot responses[MAX_WORKERS];

  // Worker status
  std::atomic<bool> worker_active[MAX_WORKERS];
  std::atomic<bool> worker_busy[MAX_WORKERS];

  // Streaming state per worker
  StreamState stream_state[MAX_WORKERS];

  // Performance metrics
  PerfCounters perf_counters;

  // Shutdown flag
  std::atomic<bool> shutdown_requested;

  // Initialize the shared memory structure
  void init() {
    head.store(0);
    tail.store(0);
    shutdown_requested.store(false);

    for (size_t i = 0; i < RING_CAPACITY; ++i) {
      requests[i].ready.store(false);
      requests[i].assigned_worker = -1;
    }

    for (size_t i = 0; i < MAX_WORKERS; ++i) {
      responses[i].ready.store(false);
      worker_active[i].store(false);
      worker_busy[i].store(false);
      stream_state[i].active.store(false);
      stream_state[i].sequence_num = 0;
      stream_state[i].total_samples_processed = 0;
    }

    perf_counters.total_requests.store(0);
    perf_counters.total_audio_samples.store(0);
    perf_counters.total_gpu_time_ns.store(0);
    perf_counters.queue_full_count.store(0);
  }
};

// Shared memory manager class
class SharedMemoryManager {
public:
  SharedMemoryManager() = default;
  ~SharedMemoryManager();

  // Create shared memory (server side)
  bool create();

  // Open existing shared memory (worker side)
  bool open();

  // Close and optionally unlink
  void close(bool unlink = false);

  // Get pointer to shared memory
  SharedMem *get() { return shm_ptr_; }
  const SharedMem *get() const { return shm_ptr_; }

  // Enqueue a text request
  bool enqueueTextRequest(uint64_t task_id, const char *text, size_t len);

  // Enqueue an audio request
  bool enqueueAudioRequest(uint64_t task_id, const int16_t *audio,
                           uint32_t num_samples, uint32_t sample_rate);

  // Dequeue a request (for workers)
  bool dequeueRequest(int worker_id, ReqSlot &out_request);

  // Submit a response (for workers)
  void submitResponse(int worker_id, const RespSlot &response);

  // Wait for response (for server)
  bool waitForResponse(int worker_id, RespSlot &out_response,
                       uint32_t timeout_ms = 5000);

private:
  int shm_fd_ = -1;
  SharedMem *shm_ptr_ = nullptr;
  bool is_creator_ = false;
};

// Semaphore wrapper for IPC synchronization
class IPCSemaphore {
public:
  IPCSemaphore() = default;
  ~IPCSemaphore();

  bool create(const char *name, unsigned int initial_value = 0);
  bool open(const char *name);
  void close(bool unlink = false);

  bool wait(uint32_t timeout_ms = 0); // 0 = infinite
  bool post();

private:
  sem_t *sem_ = SEM_FAILED;
  std::string name_;
  bool is_creator_ = false;
};

// Get current timestamp in nanoseconds
inline uint64_t getNanoseconds() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + ts.tv_nsec;
}

} // namespace ipc
