#pragma once

#include "cuda_stream_manager.cuh"
#include <memory>
#include <mutex>

namespace cuda {

// C++ wrapper for CUDA mel spectrogram processing
// Provides thread-safe access to GPU resources
class AudioProcessor {
public:
  AudioProcessor();
  ~AudioProcessor();

  // Initialize the processor (must be called before use)
  bool initialize();

  // Shutdown and cleanup GPU resources
  void shutdown();

  // Process audio and return mel spectrogram
  // Thread-safe: multiple threads can call this concurrently
  // Returns number of mel frames computed, or -1 on error
  int processAudio(const int16_t *audio, int num_samples, float *mel_output,
                   uint64_t *gpu_time_ns = nullptr);

  // Streaming interface for incremental processing
  int processAudioChunk(const int16_t *audio, int num_samples,
                        float *mel_output, int chunk_index,
                        uint64_t *gpu_time_ns = nullptr);

  // Check if initialized
  bool isInitialized() const { return initialized_; }

  // Get number of mel bins (always 80 for Whisper)
  static constexpr int getNumMelBins() { return N_MELS; }

  // Calculate expected number of frames for given samples
  static int calculateNumFrames(int num_samples);

private:
  std::unique_ptr<MelSpectrogramProcessor> processor_;
  std::mutex mutex_; // Protects GPU access
  bool initialized_ = false;
};

// Global audio processor singleton (for worker processes)
AudioProcessor &getGlobalAudioProcessor();

} // namespace cuda
