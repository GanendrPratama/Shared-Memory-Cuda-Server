#pragma once

#include <cuda_runtime.h>
#include <cufft.h>

namespace cuda {

// Whisper-compatible mel spectrogram parameters
constexpr int SAMPLE_RATE = 16000;
constexpr int N_FFT = 400;      // 25ms window at 16kHz
constexpr int HOP_LENGTH = 160; // 10ms hop at 16kHz
constexpr int N_MELS = 80;
constexpr int FREQ_MIN = 0;
constexpr int FREQ_MAX = 8000;

// CUDA error checking macro
#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = call;                                                    \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,         \
              cudaGetErrorString(err));                                        \
      return false;                                                            \
    }                                                                          \
  } while (0)

#define CUFFT_CHECK(call)                                                      \
  do {                                                                         \
    cufftResult err = call;                                                    \
    if (err != CUFFT_SUCCESS) {                                                \
      fprintf(stderr, "cuFFT error at %s:%d: %d\n", __FILE__, __LINE__, err);  \
      return false;                                                            \
    }                                                                          \
  } while (0)

// CUDA stream manager for concurrent processing
class CUDAStreamManager {
public:
  static constexpr int NUM_STREAMS = 4;

  CUDAStreamManager();
  ~CUDAStreamManager();

  bool initialize();
  void cleanup();

  cudaStream_t getStream(int index);
  cudaEvent_t getStartEvent(int index);
  cudaEvent_t getEndEvent(int index);

  // Get elapsed time between events in milliseconds
  float getElapsedTime(int index);

private:
  cudaStream_t streams_[NUM_STREAMS];
  cudaEvent_t start_events_[NUM_STREAMS];
  cudaEvent_t end_events_[NUM_STREAMS];
  bool initialized_ = false;
};

// Mel filterbank (pre-computed on host, transferred to GPU)
class MelFilterbank {
public:
  MelFilterbank();
  ~MelFilterbank();

  bool initialize();
  void cleanup();

  float *getDeviceFilters() { return d_filters_; }
  int getNumBins() const { return N_MELS; }
  int getNumFFTBins() const { return N_FFT / 2 + 1; }

private:
  float *h_filters_ = nullptr;
  float *d_filters_ = nullptr;

  // Convert frequency to mel scale
  static float hzToMel(float hz);
  static float melToHz(float mel);
};

// Main mel spectrogram computation class
class MelSpectrogramProcessor {
public:
  MelSpectrogramProcessor();
  ~MelSpectrogramProcessor();

  bool initialize(int max_samples = 160000); // 10 seconds max
  void cleanup();

  // Process audio and compute mel spectrogram
  // Returns number of mel frames computed
  int process(const int16_t *audio, int num_samples, float *mel_output,
              cudaStream_t stream = nullptr);

  // Streaming interface: process a chunk with overlap handling
  int processChunk(const int16_t *audio, int num_samples, float *mel_output,
                   int chunk_index, cudaStream_t stream = nullptr);

  // Get GPU timing from last operation (in nanoseconds)
  uint64_t getLastGpuTimeNs() const { return last_gpu_time_ns_; }

private:
  // Pinned host memory for async transfers
  float *h_audio_pinned_ = nullptr;

  // Device buffers
  float *d_audio_ = nullptr;          // Input audio (float converted)
  cufftComplex *d_fft_ = nullptr;     // FFT output
  float *d_power_spectrum_ = nullptr; // Power spectrum
  float *d_mel_output_ = nullptr;     // Mel spectrogram output
  float *d_window_ = nullptr;         // Hann window

  // cuFFT plan
  cufftHandle fft_plan_;

  // Mel filterbank
  MelFilterbank filterbank_;

  // CUDA stream manager
  CUDAStreamManager stream_manager_;

  // Maximum number of samples this processor can handle
  int max_samples_ = 0;
  int max_frames_ = 0;

  // Timing
  uint64_t last_gpu_time_ns_ = 0;

  // State for streaming
  float overlap_buffer_[N_FFT];
  int overlap_samples_ = 0;

  bool initialized_ = false;
};

} // namespace cuda
