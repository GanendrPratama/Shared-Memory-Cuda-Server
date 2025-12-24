#include "audio_processor.hpp"
#include <iostream>

namespace cuda {

AudioProcessor::AudioProcessor() {}

AudioProcessor::~AudioProcessor() { shutdown(); }

bool AudioProcessor::initialize() {
  std::lock_guard<std::mutex> lock(mutex_);

  if (initialized_)
    return true;

  processor_ = std::make_unique<MelSpectrogramProcessor>();
  if (!processor_->initialize()) {
    std::cerr << "Failed to initialize MelSpectrogramProcessor" << std::endl;
    processor_.reset();
    return false;
  }

  initialized_ = true;
  std::cout << "AudioProcessor initialized" << std::endl;
  return true;
}

void AudioProcessor::shutdown() {
  std::lock_guard<std::mutex> lock(mutex_);

  if (!initialized_)
    return;

  if (processor_) {
    processor_->cleanup();
    processor_.reset();
  }

  initialized_ = false;
  std::cout << "AudioProcessor shutdown complete" << std::endl;
}

int AudioProcessor::processAudio(const int16_t *audio, int num_samples,
                                 float *mel_output, uint64_t *gpu_time_ns) {
  std::lock_guard<std::mutex> lock(mutex_);

  if (!initialized_ || !processor_) {
    std::cerr << "AudioProcessor not initialized" << std::endl;
    return -1;
  }

  int num_frames = processor_->process(audio, num_samples, mel_output);

  if (gpu_time_ns) {
    *gpu_time_ns = processor_->getLastGpuTimeNs();
  }

  return num_frames;
}

int AudioProcessor::processAudioChunk(const int16_t *audio, int num_samples,
                                      float *mel_output, int chunk_index,
                                      uint64_t *gpu_time_ns) {
  std::lock_guard<std::mutex> lock(mutex_);

  if (!initialized_ || !processor_) {
    std::cerr << "AudioProcessor not initialized" << std::endl;
    return -1;
  }

  int num_frames =
      processor_->processChunk(audio, num_samples, mel_output, chunk_index);

  if (gpu_time_ns) {
    *gpu_time_ns = processor_->getLastGpuTimeNs();
  }

  return num_frames;
}

int AudioProcessor::calculateNumFrames(int num_samples) {
  if (num_samples < N_FFT)
    return 0;
  return (num_samples - N_FFT) / HOP_LENGTH + 1;
}

// Global singleton
AudioProcessor &getGlobalAudioProcessor() {
  static AudioProcessor instance;
  return instance;
}

} // namespace cuda
