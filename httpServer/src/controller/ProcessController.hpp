#pragma once

#include "oatpp/macro/codegen.hpp"
#include "oatpp/macro/component.hpp"
#include "oatpp/web/server/api/ApiController.hpp"

#include "../dispatcher/dispatcher.hpp"
#include "../dto/MessageDto.hpp"
#include "../ipc/shared_memory.hpp"

#include <condition_variable>
#include <mutex>

#include OATPP_CODEGEN_BEGIN(ApiController)

namespace controller {

class ProcessController : public oatpp::web::server::api::ApiController {
public:
  ProcessController(ipc::SharedMemoryManager *shm_manager,
                    dispatcher::Dispatcher *dispatcher,
                    const std::shared_ptr<ObjectMapper> &objectMapper)
      : oatpp::web::server::api::ApiController(objectMapper),
        shm_manager_(shm_manager), dispatcher_(dispatcher) {}

  static std::shared_ptr<ProcessController>
  createShared(ipc::SharedMemoryManager *shm_manager,
               dispatcher::Dispatcher *dispatcher,
               OATPP_COMPONENT(std::shared_ptr<ObjectMapper>, objectMapper)) {
    return std::make_shared<ProcessController>(shm_manager, dispatcher,
                                               objectMapper);
  }

  // POST /process - Text processing endpoint
  ENDPOINT("POST", "/process", processText,
           BODY_DTO(Object<dto::ProcessRequest>, request)) {
    if (!request->message) {
      auto error = dto::ErrorResponse::createShared();
      error->error = "Missing 'message' field";
      error->code = 400;
      return createDtoResponse(Status::CODE_400, error);
    }

    std::string message = request->message->c_str();

    // Mutex and condition variable for synchronous wait
    std::mutex mtx;
    std::condition_variable cv;
    bool completed = false;
    ipc::RespSlot response_slot;

    // Submit task with callback
    uint64_t task_id =
        dispatcher_->submitTextTask(message, [&](const ipc::RespSlot &resp) {
          std::lock_guard<std::mutex> lock(mtx);
          response_slot.copyDataFrom(resp);
          completed = true;
          cv.notify_one();
        });

    if (task_id == 0) {
      auto error = dto::ErrorResponse::createShared();
      error->error = "Failed to submit task - no workers available";
      error->code = 503;
      return createDtoResponse(Status::CODE_503, error);
    }

    // Wait for completion
    std::unique_lock<std::mutex> lock(mtx);
    if (!cv.wait_for(lock, std::chrono::milliseconds(5000),
                     [&] { return completed; })) {
      auto error = dto::ErrorResponse::createShared();
      error->error = "Task timeout";
      error->code = 504;
      return createDtoResponse(Status::CODE_504, error);
    }

    // Build response
    auto response = dto::ProcessResponse::createShared();
    response->result =
        std::string(response_slot.text_result, response_slot.len);
    response->processing_time_ns = response_slot.processing_time_ns;

    return createDtoResponse(Status::CODE_200, response);
  }

  // POST /audio/stream - Audio processing endpoint
  ENDPOINT("POST", "/audio/stream", processAudio,
           BODY_STRING(String, audioData)) {
    if (!audioData || audioData->size() == 0) {
      auto error = dto::ErrorResponse::createShared();
      error->error = "Missing audio data";
      error->code = 400;
      return createDtoResponse(Status::CODE_400, error);
    }

    // Parse audio data (expecting raw PCM 16-bit samples)
    const int16_t *audio_samples =
        reinterpret_cast<const int16_t *>(audioData->c_str());
    uint32_t num_samples = audioData->size() / sizeof(int16_t);

    if (num_samples > ipc::AUDIO_CHUNK_SIZE) {
      num_samples = ipc::AUDIO_CHUNK_SIZE;
    }

    std::mutex mtx;
    std::condition_variable cv;
    bool completed = false;
    ipc::RespSlot response_slot;

    uint64_t task_id = dispatcher_->submitAudioTask(
        audio_samples, num_samples, 16000, [&](const ipc::RespSlot &resp) {
          std::lock_guard<std::mutex> lock(mtx);
          response_slot.copyDataFrom(resp);
          completed = true;
          cv.notify_one();
        });

    if (task_id == 0) {
      auto error = dto::ErrorResponse::createShared();
      error->error = "Failed to submit audio task";
      error->code = 503;
      return createDtoResponse(Status::CODE_503, error);
    }

    std::unique_lock<std::mutex> lock(mtx);
    if (!cv.wait_for(lock, std::chrono::milliseconds(10000),
                     [&] { return completed; })) {
      auto error = dto::ErrorResponse::createShared();
      error->error = "Audio task timeout";
      error->code = 504;
      return createDtoResponse(Status::CODE_504, error);
    }

    // Build response
    auto response = dto::AudioResponse::createShared();
    int num_frames = response_slot.len / ipc::MEL_BINS;
    response->num_frames = num_frames;
    response->num_mels = ipc::MEL_BINS;
    response->gpu_time_ns = response_slot.gpu_time_ns;
    response->processing_time_ns = response_slot.processing_time_ns;

    // Copy mel features to response
    auto mel_vector = oatpp::Vector<oatpp::Float32>::createShared();
    for (uint32_t i = 0; i < response_slot.len; ++i) {
      mel_vector->push_back(response_slot.mel_features[i]);
    }
    response->mel_features = mel_vector;

    return createDtoResponse(Status::CODE_200, response);
  }

  // GET /metrics - Performance metrics endpoint
  ENDPOINT("GET", "/metrics", getMetrics) {
    auto response = dto::MetricsResponse::createShared();

    auto *shm = shm_manager_->get();
    if (shm) {
      response->total_requests = shm->perf_counters.total_requests.load();
      response->total_audio_samples =
          shm->perf_counters.total_audio_samples.load();
      response->total_gpu_time_ns = shm->perf_counters.total_gpu_time_ns.load();
      response->queue_full_count = shm->perf_counters.queue_full_count.load();
      response->active_workers = dispatcher_->getActiveWorkerCount();
    }

    return createDtoResponse(Status::CODE_200, response);
  }

  // GET /health - Health check endpoint
  ENDPOINT("GET", "/health", healthCheck) {
    if (dispatcher_->getActiveWorkerCount() == 0) {
      auto error = dto::ErrorResponse::createShared();
      error->error = "No active workers";
      error->code = 503;
      return createDtoResponse(Status::CODE_503, error);
    }

    return createResponse(Status::CODE_200, "OK");
  }

private:
  ipc::SharedMemoryManager *shm_manager_;
  dispatcher::Dispatcher *dispatcher_;
};

} // namespace controller

#include OATPP_CODEGEN_END(ApiController)
