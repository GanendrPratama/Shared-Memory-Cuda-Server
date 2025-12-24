#include "dispatcher.hpp"
#include <algorithm>
#include <iostream>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

namespace dispatcher {

// ============================================================================
// Dispatcher Implementation
// ============================================================================

Dispatcher::Dispatcher() {}

Dispatcher::~Dispatcher() { shutdown(); }

bool Dispatcher::initialize(ipc::SharedMemoryManager *shm_manager) {
  if (!shm_manager || !shm_manager->get()) {
    std::cerr << "Invalid shared memory manager" << std::endl;
    return false;
  }

  shm_manager_ = shm_manager;
  running_ = true;

  // Start response polling thread
  response_thread_ = std::thread(&Dispatcher::responsePollingLoop, this);

  std::cout << "Dispatcher initialized" << std::endl;
  return true;
}

void Dispatcher::shutdown() {
  running_ = false;

  if (response_thread_.joinable()) {
    response_thread_.join();
  }

  std::cout << "Dispatcher shutdown complete" << std::endl;
}

uint64_t Dispatcher::submitTextTask(const std::string &message,
                                    TaskCompleteCallback callback) {
  if (!shm_manager_)
    return 0;

  uint64_t task_id = next_task_id_.fetch_add(1);

  // Find an available worker
  int worker = findAvailableWorker();
  if (worker < 0) {
    std::cerr << "No available workers" << std::endl;
    return 0;
  }

  // Enqueue the request
  if (!shm_manager_->enqueueTextRequest(task_id, message.c_str(),
                                        message.size())) {
    std::cerr << "Failed to enqueue text request" << std::endl;
    return 0;
  }

  // Track pending task
  {
    std::lock_guard<std::mutex> lock(pending_mutex_);
    pending_tasks_.push_back({task_id, worker, callback});
  }

  return task_id;
}

uint64_t Dispatcher::submitAudioTask(const int16_t *audio, uint32_t num_samples,
                                     uint32_t sample_rate,
                                     TaskCompleteCallback callback) {
  if (!shm_manager_)
    return 0;

  uint64_t task_id = next_task_id_.fetch_add(1);

  int worker = findAvailableWorker();
  if (worker < 0) {
    std::cerr << "No available workers for audio task" << std::endl;
    return 0;
  }

  if (!shm_manager_->enqueueAudioRequest(task_id, audio, num_samples,
                                         sample_rate)) {
    std::cerr << "Failed to enqueue audio request" << std::endl;
    return 0;
  }

  {
    std::lock_guard<std::mutex> lock(pending_mutex_);
    pending_tasks_.push_back({task_id, worker, callback});
  }

  return task_id;
}

bool Dispatcher::waitForTask(uint64_t task_id, ipc::RespSlot &response,
                             uint32_t timeout_ms) {
  auto start = ipc::getNanoseconds();
  uint64_t timeout_ns = static_cast<uint64_t>(timeout_ms) * 1000000ULL;

  while (running_) {
    // Check if task is still pending
    {
      std::lock_guard<std::mutex> lock(pending_mutex_);
      auto it = std::find_if(
          pending_tasks_.begin(), pending_tasks_.end(),
          [task_id](const PendingTask &t) { return t.task_id == task_id; });

      if (it == pending_tasks_.end()) {
        // Task completed, check response slots
        auto *shm = shm_manager_->get();
        for (int i = 0; i < static_cast<int>(ipc::MAX_WORKERS); ++i) {
          if (shm->responses[i].task_id == task_id &&
              shm->responses[i].ready.load(std::memory_order_acquire)) {
            response.copyDataFrom(shm->responses[i]);
            shm->responses[i].ready.store(false, std::memory_order_release);
            return true;
          }
        }
      }
    }

    if (ipc::getNanoseconds() - start >= timeout_ns) {
      return false;
    }

    usleep(100); // Small sleep to avoid busy waiting
  }

  return false;
}

int Dispatcher::findAvailableWorker() {
  auto *shm = shm_manager_->get();
  int num_active = 0;

  // Count active workers
  for (int i = 0; i < static_cast<int>(ipc::MAX_WORKERS); ++i) {
    if (shm->worker_active[i].load(std::memory_order_acquire)) {
      num_active++;
    }
  }

  if (num_active == 0)
    return -1;

  // Round-robin across active workers
  for (int attempt = 0; attempt < static_cast<int>(ipc::MAX_WORKERS);
       ++attempt) {
    int worker = next_worker_.fetch_add(1) % ipc::MAX_WORKERS;

    if (shm->worker_active[worker].load(std::memory_order_acquire) &&
        !shm->worker_busy[worker].load(std::memory_order_acquire)) {
      shm->worker_busy[worker].store(true, std::memory_order_release);
      return worker;
    }
  }

  // All workers busy, return first active one (will queue)
  for (int i = 0; i < static_cast<int>(ipc::MAX_WORKERS); ++i) {
    if (shm->worker_active[i].load(std::memory_order_acquire)) {
      return i;
    }
  }

  return -1;
}

void Dispatcher::responsePollingLoop() {
  while (running_) {
    auto *shm = shm_manager_->get();
    if (!shm) {
      usleep(1000);
      continue;
    }

    // Check all worker response slots
    for (int i = 0; i < static_cast<int>(ipc::MAX_WORKERS); ++i) {
      if (shm->responses[i].ready.load(std::memory_order_acquire)) {
        ipc::RespSlot response{};
        response.copyDataFrom(shm->responses[i]);

        // Find and remove pending task
        TaskCompleteCallback callback;
        {
          std::lock_guard<std::mutex> lock(pending_mutex_);
          auto it = std::find_if(pending_tasks_.begin(), pending_tasks_.end(),
                                 [&response](const PendingTask &t) {
                                   return t.task_id == response.task_id;
                                 });

          if (it != pending_tasks_.end()) {
            callback = it->callback;
            pending_tasks_.erase(it);
          }
        }

        // Mark worker as not busy
        shm->worker_busy[i].store(false, std::memory_order_release);

        // Invoke callback
        if (callback) {
          callback(response);
        }

        shm->responses[i].ready.store(false, std::memory_order_release);
      }
    }

    usleep(100); // Poll every 100us
  }
}

int Dispatcher::getActiveWorkerCount() const {
  if (!shm_manager_)
    return 0;

  auto *shm = shm_manager_->get();
  int count = 0;
  for (int i = 0; i < static_cast<int>(ipc::MAX_WORKERS); ++i) {
    if (shm->worker_active[i].load(std::memory_order_acquire)) {
      count++;
    }
  }
  return count;
}

uint64_t Dispatcher::getTotalRequests() const {
  if (!shm_manager_)
    return 0;
  return shm_manager_->get()->perf_counters.total_requests.load(
      std::memory_order_relaxed);
}

uint64_t Dispatcher::getQueueFullCount() const {
  if (!shm_manager_)
    return 0;
  return shm_manager_->get()->perf_counters.queue_full_count.load(
      std::memory_order_relaxed);
}

// ============================================================================
// WorkerManager Implementation
// ============================================================================

WorkerManager::WorkerManager() {}

WorkerManager::~WorkerManager() { stopWorkers(); }

bool WorkerManager::startWorkers(int num_workers) {
  if (workers_started_) {
    std::cerr << "Workers already started" << std::endl;
    return false;
  }

  std::cout << "Starting " << num_workers << " worker processes..."
            << std::endl;

  for (int i = 0; i < num_workers; ++i) {
    pid_t pid = fork();

    if (pid == 0) {
      // Child process - exec the worker
      char worker_id_str[16];
      snprintf(worker_id_str, sizeof(worker_id_str), "%d", i);

      execl("./worker", "worker", worker_id_str, nullptr);

      // If exec fails
      std::cerr << "Failed to exec worker " << i << std::endl;
      _exit(1);
    } else if (pid > 0) {
      // Parent process
      worker_pids_.push_back(pid);
      std::cout << "Started worker " << i << " with PID " << pid << std::endl;
    } else {
      std::cerr << "Failed to fork worker " << i << std::endl;
      stopWorkers();
      return false;
    }
  }

  workers_started_ = true;
  return true;
}

void WorkerManager::stopWorkers() {
  if (!workers_started_)
    return;

  std::cout << "Stopping workers..." << std::endl;

  // Send SIGTERM to all workers
  for (pid_t pid : worker_pids_) {
    kill(pid, SIGTERM);
  }

  // Wait for workers to exit
  for (pid_t pid : worker_pids_) {
    int status;
    waitpid(pid, &status, 0);
    std::cout << "Worker PID " << pid << " exited" << std::endl;
  }

  worker_pids_.clear();
  workers_started_ = false;
}

bool WorkerManager::workersRunning() const {
  if (!workers_started_)
    return false;

  for (pid_t pid : worker_pids_) {
    int status;
    if (waitpid(pid, &status, WNOHANG) != 0) {
      return false; // At least one worker has exited
    }
  }
  return true;
}

} // namespace dispatcher
