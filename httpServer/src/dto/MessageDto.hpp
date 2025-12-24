#pragma once

#include "oatpp/Types.hpp"
#include "oatpp/macro/codegen.hpp"

#include OATPP_CODEGEN_BEGIN(DTO)

namespace dto {

// Request DTO for text processing
class ProcessRequest : public oatpp::DTO {
  DTO_INIT(ProcessRequest, DTO)

  DTO_FIELD(String, message);
};

// Response DTO for text processing
class ProcessResponse : public oatpp::DTO {
  DTO_INIT(ProcessResponse, DTO)

  DTO_FIELD(String, result);
  DTO_FIELD(Int64, processing_time_ns, "processing_time_ns");
};

// Response DTO for audio processing
class AudioResponse : public oatpp::DTO {
  DTO_INIT(AudioResponse, DTO)

  DTO_FIELD(Int32, num_frames, "num_frames");
  DTO_FIELD(Int32, num_mels, "num_mels");
  DTO_FIELD(Vector<Float32>, mel_features, "mel_features");
  DTO_FIELD(Int64, gpu_time_ns, "gpu_time_ns");
  DTO_FIELD(Int64, processing_time_ns, "processing_time_ns");
};

// Error response DTO
class ErrorResponse : public oatpp::DTO {
  DTO_INIT(ErrorResponse, DTO)

  DTO_FIELD(String, error);
  DTO_FIELD(Int32, code);
};

// Performance metrics DTO
class MetricsResponse : public oatpp::DTO {
  DTO_INIT(MetricsResponse, DTO)

  DTO_FIELD(Int64, total_requests, "total_requests");
  DTO_FIELD(Int64, total_audio_samples, "total_audio_samples");
  DTO_FIELD(Int64, total_gpu_time_ns, "total_gpu_time_ns");
  DTO_FIELD(Int64, queue_full_count, "queue_full_count");
  DTO_FIELD(Int32, active_workers, "active_workers");
};

} // namespace dto

#include OATPP_CODEGEN_END(DTO)
