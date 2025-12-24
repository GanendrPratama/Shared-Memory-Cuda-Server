#include "../cuda/audio_processor.hpp"
#include "../ipc/shared_memory.hpp"
#include <algorithm>
#include <cctype>
#include <csignal>
#include <iostream>
#include <unistd.h>

// Global flag for graceful shutdown
static volatile sig_atomic_t g_shutdown = 0;

void signalHandler(int signum) {
  (void)signum;
  g_shutdown = 1;
}

// Text processing: reverse and uppercase
std::string processText(const std::string &input) {
  std::string result = input;
  std::reverse(result.begin(), result.end());
  std::transform(result.begin(), result.end(), result.begin(),
                 [](unsigned char c) { return std::toupper(c); });
  return result;
}

int main(int argc, char *argv[]) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0] << " <worker_id>" << std::endl;
    return 1;
  }

  int worker_id = std::atoi(argv[1]);
  if (worker_id < 0 || worker_id >= static_cast<int>(ipc::MAX_WORKERS)) {
    std::cerr << "Invalid worker ID: " << worker_id << std::endl;
    return 1;
  }

  std::cout << "Worker " << worker_id << " starting..." << std::endl;

  // Setup signal handlers
  signal(SIGTERM, signalHandler);
  signal(SIGINT, signalHandler);

  // Open shared memory
  ipc::SharedMemoryManager shm_manager;
  if (!shm_manager.open()) {
    std::cerr << "Worker " << worker_id << ": Failed to open shared memory"
              << std::endl;
    return 1;
  }

  auto *shm = shm_manager.get();

  // Initialize CUDA audio processor
  cuda::AudioProcessor &audio_processor = cuda::getGlobalAudioProcessor();
  if (!audio_processor.initialize()) {
    std::cerr << "Worker " << worker_id
              << ": Failed to initialize CUDA audio processor" << std::endl;
    // Continue without audio support
  }

  // Mark worker as active
  shm->worker_active[worker_id].store(true, std::memory_order_release);
  shm->worker_busy[worker_id].store(false, std::memory_order_release);

  std::cout << "Worker " << worker_id << " ready" << std::endl;

  // Main work loop
  while (!g_shutdown &&
         !shm->shutdown_requested.load(std::memory_order_acquire)) {
    ipc::ReqSlot request;

    // Try to dequeue a request
    if (!shm_manager.dequeueRequest(worker_id, request)) {
      usleep(100); // Small sleep if no work
      continue;
    }

    auto start_time = ipc::getNanoseconds();

    // Mark as busy
    shm->worker_busy[worker_id].store(true, std::memory_order_release);

    ipc::RespSlot response{};
    response.task_id = request.task_id;
    response.type = request.type;

    if (request.type == ipc::TaskType::TEXT_PROCESS) {
      // Text processing
      std::string input(request.text_data, request.len);
      std::string result = processText(input);

      response.len = std::min(result.size(), ipc::TEXT_CHUNK_SIZE - 1);
      std::memcpy(response.text_result, result.c_str(), response.len);
      response.text_result[response.len] = '\0';
      response.gpu_time_ns = 0;

    } else if (request.type == ipc::TaskType::AUDIO_PROCESS) {
      // Audio processing (CUDA mel spectrogram)
      if (audio_processor.isInitialized()) {
        uint64_t gpu_time_ns = 0;

        int num_frames = audio_processor.processAudio(
            request.audio.audio_data, request.audio.num_samples,
            response.mel_features, &gpu_time_ns);

        if (num_frames > 0) {
          response.len = num_frames * ipc::MEL_BINS;
          response.gpu_time_ns = gpu_time_ns;
        } else {
          response.len = 0;
        }
      } else {
        std::cerr << "Worker " << worker_id << ": Audio processor not available"
                  << std::endl;
        response.len = 0;
      }
    }

    response.processing_time_ns = ipc::getNanoseconds() - start_time;
    response.is_streaming = false;

    // Submit response
    shm_manager.submitResponse(worker_id, response);

    // Mark as not busy
    shm->worker_busy[worker_id].store(false, std::memory_order_release);
  }

  // Cleanup
  std::cout << "Worker " << worker_id << " shutting down..." << std::endl;

  shm->worker_active[worker_id].store(false, std::memory_order_release);
  audio_processor.shutdown();
  shm_manager.close(false);

  std::cout << "Worker " << worker_id << " exited" << std::endl;
  return 0;
}
