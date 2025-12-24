#pragma once

#include "../ipc/shared_memory.hpp"
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace dispatcher {

// Task assignment callback type
using TaskCompleteCallback = std::function<void(const ipc::RespSlot &)>;

// Dispatcher manages task distribution to workers
class Dispatcher {
public:
  Dispatcher();
  ~Dispatcher();

  // Initialize with shared memory
  bool initialize(ipc::SharedMemoryManager *shm_manager);

  // Shutdown dispatcher
  void shutdown();

  // Submit a text processing task
  // Returns task_id, or 0 on failure
  uint64_t submitTextTask(const std::string &message,
                          TaskCompleteCallback callback);

  // Submit an audio processing task
  uint64_t submitAudioTask(const int16_t *audio, uint32_t num_samples,
                           uint32_t sample_rate, TaskCompleteCallback callback);

  // Wait for a specific task to complete
  bool waitForTask(uint64_t task_id, ipc::RespSlot &response,
                   uint32_t timeout_ms = 5000);

  // Get number of active workers
  int getActiveWorkerCount() const;

  // Get performance stats
  uint64_t getTotalRequests() const;
  uint64_t getQueueFullCount() const;

private:
  ipc::SharedMemoryManager *shm_manager_ = nullptr;

  // Task tracking
  std::atomic<uint64_t> next_task_id_{1};

  struct PendingTask {
    uint64_t task_id;
    int assigned_worker;
    TaskCompleteCallback callback;
  };

  std::mutex pending_mutex_;
  std::vector<PendingTask> pending_tasks_;

  // Response polling thread
  std::thread response_thread_;
  std::atomic<bool> running_{false};

  // Round-robin worker assignment
  std::atomic<int> next_worker_{0};

  // Find an available worker using round-robin
  int findAvailableWorker();

  // Response polling loop
  void responsePollingLoop();
};

// Worker process manager (for spawning workers from server)
class WorkerManager {
public:
  WorkerManager();
  ~WorkerManager();

  // Start worker processes
  bool startWorkers(int num_workers);

  // Stop all workers
  void stopWorkers();

  // Check if workers are running
  bool workersRunning() const;

  // Get worker PIDs
  const std::vector<pid_t> &getWorkerPids() const { return worker_pids_; }

private:
  std::vector<pid_t> worker_pids_;
  bool workers_started_ = false;
};

} // namespace dispatcher
