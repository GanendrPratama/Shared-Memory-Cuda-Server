#include "shared_memory.hpp"

#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ipc {

// ============================================================================
// SharedMemoryManager Implementation
// ============================================================================

SharedMemoryManager::~SharedMemoryManager() { close(false); }

bool SharedMemoryManager::create() {
  // Remove any existing shared memory
  shm_unlink(SHM_NAME);

  // Create new shared memory
  shm_fd_ = shm_open(SHM_NAME, O_CREAT | O_RDWR | O_EXCL, 0666);
  if (shm_fd_ == -1) {
    std::cerr << "Failed to create shared memory: " << strerror(errno)
              << std::endl;
    return false;
  }

  // Set size
  if (ftruncate(shm_fd_, sizeof(SharedMem)) == -1) {
    std::cerr << "Failed to set shared memory size: " << strerror(errno)
              << std::endl;
    ::close(shm_fd_);
    shm_unlink(SHM_NAME);
    return false;
  }

  // Map into address space
  void *ptr = mmap(nullptr, sizeof(SharedMem), PROT_READ | PROT_WRITE,
                   MAP_SHARED, shm_fd_, 0);
  if (ptr == MAP_FAILED) {
    std::cerr << "Failed to map shared memory: " << strerror(errno)
              << std::endl;
    ::close(shm_fd_);
    shm_unlink(SHM_NAME);
    return false;
  }

  shm_ptr_ = static_cast<SharedMem *>(ptr);
  shm_ptr_->init();
  is_creator_ = true;

  std::cout << "Created shared memory: " << SHM_NAME
            << " (size: " << sizeof(SharedMem) << " bytes)" << std::endl;
  return true;
}

bool SharedMemoryManager::open() {
  shm_fd_ = shm_open(SHM_NAME, O_RDWR, 0666);
  if (shm_fd_ == -1) {
    std::cerr << "Failed to open shared memory: " << strerror(errno)
              << std::endl;
    return false;
  }

  void *ptr = mmap(nullptr, sizeof(SharedMem), PROT_READ | PROT_WRITE,
                   MAP_SHARED, shm_fd_, 0);
  if (ptr == MAP_FAILED) {
    std::cerr << "Failed to map shared memory: " << strerror(errno)
              << std::endl;
    ::close(shm_fd_);
    return false;
  }

  shm_ptr_ = static_cast<SharedMem *>(ptr);
  is_creator_ = false;

  return true;
}

void SharedMemoryManager::close(bool unlink) {
  if (shm_ptr_ && shm_ptr_ != MAP_FAILED) {
    munmap(shm_ptr_, sizeof(SharedMem));
    shm_ptr_ = nullptr;
  }

  if (shm_fd_ != -1) {
    ::close(shm_fd_);
    shm_fd_ = -1;
  }

  if (unlink || is_creator_) {
    shm_unlink(SHM_NAME);
  }
}

bool SharedMemoryManager::enqueueTextRequest(uint64_t task_id, const char *text,
                                             size_t len) {
  if (!shm_ptr_)
    return false;

  size_t head = shm_ptr_->head.load(std::memory_order_relaxed);
  size_t tail = shm_ptr_->tail.load(std::memory_order_acquire);

  // Check if queue is full
  size_t next_head = (head + 1) % RING_CAPACITY;
  if (next_head == tail) {
    shm_ptr_->perf_counters.queue_full_count.fetch_add(
        1, std::memory_order_relaxed);
    return false;
  }

  // Fill the request slot
  ReqSlot &slot = shm_ptr_->requests[head];
  slot.task_id = task_id;
  slot.type = TaskType::TEXT_PROCESS;
  slot.len = std::min(len, TEXT_CHUNK_SIZE - 1);
  slot.enqueue_timestamp_ns = getNanoseconds();
  slot.assigned_worker = -1;

  std::memcpy(slot.text_data, text, slot.len);
  slot.text_data[slot.len] = '\0';

  // Make the slot ready and advance head
  slot.ready.store(true, std::memory_order_release);
  shm_ptr_->head.store(next_head, std::memory_order_release);

  shm_ptr_->perf_counters.total_requests.fetch_add(1,
                                                   std::memory_order_relaxed);

  return true;
}

bool SharedMemoryManager::enqueueAudioRequest(uint64_t task_id,
                                              const int16_t *audio,
                                              uint32_t num_samples,
                                              uint32_t sample_rate) {
  if (!shm_ptr_)
    return false;

  size_t head = shm_ptr_->head.load(std::memory_order_relaxed);
  size_t tail = shm_ptr_->tail.load(std::memory_order_acquire);

  size_t next_head = (head + 1) % RING_CAPACITY;
  if (next_head == tail) {
    shm_ptr_->perf_counters.queue_full_count.fetch_add(
        1, std::memory_order_relaxed);
    return false;
  }

  ReqSlot &slot = shm_ptr_->requests[head];
  slot.task_id = task_id;
  slot.type = TaskType::AUDIO_PROCESS;
  slot.len = num_samples * sizeof(int16_t);
  slot.enqueue_timestamp_ns = getNanoseconds();
  slot.assigned_worker = -1;

  slot.audio.sample_rate = sample_rate;
  slot.audio.num_samples =
      std::min(num_samples, static_cast<uint32_t>(AUDIO_CHUNK_SIZE));
  std::memcpy(slot.audio.audio_data, audio,
              slot.audio.num_samples * sizeof(int16_t));

  slot.ready.store(true, std::memory_order_release);
  shm_ptr_->head.store(next_head, std::memory_order_release);

  shm_ptr_->perf_counters.total_requests.fetch_add(1,
                                                   std::memory_order_relaxed);
  shm_ptr_->perf_counters.total_audio_samples.fetch_add(
      num_samples, std::memory_order_relaxed);

  return true;
}

bool SharedMemoryManager::dequeueRequest(int worker_id, ReqSlot &out_request) {
  if (!shm_ptr_ || worker_id < 0 ||
      worker_id >= static_cast<int>(MAX_WORKERS)) {
    return false;
  }

  size_t tail = shm_ptr_->tail.load(std::memory_order_relaxed);
  size_t head = shm_ptr_->head.load(std::memory_order_acquire);

  // Queue is empty
  if (tail == head)
    return false;

  ReqSlot &slot = shm_ptr_->requests[tail];

  // Check if ready and unassigned
  if (!slot.ready.load(std::memory_order_acquire))
    return false;

  // Try to claim this slot
  int expected = -1;
  if (!std::atomic_compare_exchange_strong(
          reinterpret_cast<std::atomic<int32_t> *>(&slot.assigned_worker),
          &expected, worker_id)) {
    return false; // Another worker claimed it
  }

  // Copy the request
  out_request.copyDataFrom(slot);

  // Clear the slot and advance tail
  slot.ready.store(false, std::memory_order_release);
  shm_ptr_->tail.store((tail + 1) % RING_CAPACITY, std::memory_order_release);

  return true;
}

void SharedMemoryManager::submitResponse(int worker_id,
                                         const RespSlot &response) {
  if (!shm_ptr_ || worker_id < 0 ||
      worker_id >= static_cast<int>(MAX_WORKERS)) {
    return;
  }

  RespSlot &slot = shm_ptr_->responses[worker_id];
  slot.task_id = response.task_id;
  slot.type = response.type;
  slot.len = response.len;
  slot.is_streaming = response.is_streaming;
  slot.processing_time_ns = response.processing_time_ns;
  slot.gpu_time_ns = response.gpu_time_ns;

  if (response.type == TaskType::TEXT_PROCESS) {
    std::memcpy(slot.text_result, response.text_result, response.len);
  } else {
    std::memcpy(slot.mel_features, response.mel_features,
                response.len * sizeof(float));
  }

  slot.ready.store(true, std::memory_order_release);

  if (response.gpu_time_ns > 0) {
    shm_ptr_->perf_counters.total_gpu_time_ns.fetch_add(
        response.gpu_time_ns, std::memory_order_relaxed);
  }
}

bool SharedMemoryManager::waitForResponse(int worker_id, RespSlot &out_response,
                                          uint32_t timeout_ms) {
  if (!shm_ptr_ || worker_id < 0 ||
      worker_id >= static_cast<int>(MAX_WORKERS)) {
    return false;
  }

  auto start = getNanoseconds();
  uint64_t timeout_ns = static_cast<uint64_t>(timeout_ms) * 1000000ULL;

  RespSlot &slot = shm_ptr_->responses[worker_id];

  while (!slot.ready.load(std::memory_order_acquire)) {
    if (timeout_ms > 0 && (getNanoseconds() - start) >= timeout_ns) {
      return false;
    }
    // Small yield to avoid busy spinning
    usleep(10);
  }

  // Copy response
  out_response.copyDataFrom(slot);
  slot.ready.store(false, std::memory_order_release);

  return true;
}

// ============================================================================
// IPCSemaphore Implementation
// ============================================================================

IPCSemaphore::~IPCSemaphore() { close(false); }

bool IPCSemaphore::create(const char *name, unsigned int initial_value) {
  name_ = name;

  // Remove any existing semaphore
  sem_unlink(name);

  sem_ = sem_open(name, O_CREAT | O_EXCL, 0666, initial_value);
  if (sem_ == SEM_FAILED) {
    std::cerr << "Failed to create semaphore " << name << ": "
              << strerror(errno) << std::endl;
    return false;
  }

  is_creator_ = true;
  return true;
}

bool IPCSemaphore::open(const char *name) {
  name_ = name;

  sem_ = sem_open(name, 0);
  if (sem_ == SEM_FAILED) {
    std::cerr << "Failed to open semaphore " << name << ": " << strerror(errno)
              << std::endl;
    return false;
  }

  is_creator_ = false;
  return true;
}

void IPCSemaphore::close(bool unlink) {
  if (sem_ != SEM_FAILED) {
    sem_close(sem_);
    sem_ = SEM_FAILED;
  }

  if (unlink || is_creator_) {
    sem_unlink(name_.c_str());
  }
}

bool IPCSemaphore::wait(uint32_t timeout_ms) {
  if (sem_ == SEM_FAILED)
    return false;

  if (timeout_ms == 0) {
    return sem_wait(sem_) == 0;
  }

  struct timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  ts.tv_sec += timeout_ms / 1000;
  ts.tv_nsec += (timeout_ms % 1000) * 1000000L;
  if (ts.tv_nsec >= 1000000000L) {
    ts.tv_sec++;
    ts.tv_nsec -= 1000000000L;
  }

  return sem_timedwait(sem_, &ts) == 0;
}

bool IPCSemaphore::post() {
  if (sem_ == SEM_FAILED)
    return false;
  return sem_post(sem_) == 0;
}

} // namespace ipc
