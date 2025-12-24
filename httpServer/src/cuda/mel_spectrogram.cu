#include "cuda_stream_manager.cuh"
#include <cmath>
#include <cstring>
#include <iostream>

namespace cuda {

// ============================================================================
// CUDA Kernels
// ============================================================================

// Convert int16 audio to float and apply Hann window
__global__ void convertAndWindowKernel(const float *input, float *output,
                                       const float *window, int num_frames,
                                       int frame_length, int hop_length,
                                       int total_samples) {
  int frame_idx = blockIdx.x;
  int sample_idx = threadIdx.x;

  if (frame_idx >= num_frames || sample_idx >= frame_length)
    return;

  int input_idx = frame_idx * hop_length + sample_idx;
  int output_idx = frame_idx * frame_length + sample_idx;

  if (input_idx < total_samples) {
    output[output_idx] = input[input_idx] * window[sample_idx];
  } else {
    output[output_idx] = 0.0f; // Zero-pad
  }
}

// Compute power spectrum from complex FFT output
__global__ void powerSpectrumKernel(const cufftComplex *fft_output,
                                    float *power_spectrum, int num_frames,
                                    int fft_bins) {
  int frame_idx = blockIdx.x;
  int bin_idx = threadIdx.x;

  if (frame_idx >= num_frames || bin_idx >= fft_bins)
    return;

  int idx = frame_idx * fft_bins + bin_idx;
  cufftComplex val = fft_output[idx];
  power_spectrum[idx] = val.x * val.x + val.y * val.y;
}

// Apply mel filterbank with log scaling
__global__ void melFilterbankKernel(const float *power_spectrum,
                                    const float *mel_filters, float *mel_output,
                                    int num_frames, int fft_bins,
                                    int num_mels) {
  int frame_idx = blockIdx.x;
  int mel_idx = threadIdx.x;

  if (frame_idx >= num_frames || mel_idx >= num_mels)
    return;

  // Apply mel filter
  float sum = 0.0f;
  for (int k = 0; k < fft_bins; ++k) {
    sum += power_spectrum[frame_idx * fft_bins + k] *
           mel_filters[mel_idx * fft_bins + k];
  }

  // Log scaling (add small epsilon to avoid log(0))
  mel_output[frame_idx * num_mels + mel_idx] = logf(fmaxf(sum, 1e-10f));
}

// Fused kernel: power spectrum + mel filterbank in one pass
// More efficient as it avoids extra global memory writes
__global__ void fusedMelKernel(const cufftComplex *fft_output,
                               const float *mel_filters, float *mel_output,
                               int num_frames, int fft_bins, int num_mels) {
  extern __shared__ float shared_power[];

  int frame_idx = blockIdx.x;
  int mel_idx = threadIdx.x;

  if (frame_idx >= num_frames)
    return;

  // Load power spectrum into shared memory (cooperatively)
  for (int k = mel_idx; k < fft_bins; k += blockDim.x) {
    cufftComplex val = fft_output[frame_idx * fft_bins + k];
    shared_power[k] = val.x * val.x + val.y * val.y;
  }
  __syncthreads();

  if (mel_idx >= num_mels)
    return;

  // Apply mel filter
  float sum = 0.0f;
  for (int k = 0; k < fft_bins; ++k) {
    sum += shared_power[k] * mel_filters[mel_idx * fft_bins + k];
  }

  // Log scaling
  mel_output[frame_idx * num_mels + mel_idx] = logf(fmaxf(sum, 1e-10f));
}

// ============================================================================
// CUDAStreamManager Implementation
// ============================================================================

CUDAStreamManager::CUDAStreamManager() {
  std::memset(streams_, 0, sizeof(streams_));
  std::memset(start_events_, 0, sizeof(start_events_));
  std::memset(end_events_, 0, sizeof(end_events_));
}

CUDAStreamManager::~CUDAStreamManager() { cleanup(); }

bool CUDAStreamManager::initialize() {
  if (initialized_)
    return true;

  for (int i = 0; i < NUM_STREAMS; ++i) {
    CUDA_CHECK(cudaStreamCreate(&streams_[i]));
    CUDA_CHECK(cudaEventCreate(&start_events_[i]));
    CUDA_CHECK(cudaEventCreate(&end_events_[i]));
  }

  initialized_ = true;
  return true;
}

void CUDAStreamManager::cleanup() {
  if (!initialized_)
    return;

  for (int i = 0; i < NUM_STREAMS; ++i) {
    if (streams_[i])
      cudaStreamDestroy(streams_[i]);
    if (start_events_[i])
      cudaEventDestroy(start_events_[i]);
    if (end_events_[i])
      cudaEventDestroy(end_events_[i]);
  }

  initialized_ = false;
}

cudaStream_t CUDAStreamManager::getStream(int index) {
  return streams_[index % NUM_STREAMS];
}

cudaEvent_t CUDAStreamManager::getStartEvent(int index) {
  return start_events_[index % NUM_STREAMS];
}

cudaEvent_t CUDAStreamManager::getEndEvent(int index) {
  return end_events_[index % NUM_STREAMS];
}

float CUDAStreamManager::getElapsedTime(int index) {
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start_events_[index % NUM_STREAMS],
                       end_events_[index % NUM_STREAMS]);
  return ms;
}

// ============================================================================
// MelFilterbank Implementation
// ============================================================================

MelFilterbank::MelFilterbank() {}

MelFilterbank::~MelFilterbank() { cleanup(); }

float MelFilterbank::hzToMel(float hz) {
  return 2595.0f * log10f(1.0f + hz / 700.0f);
}

float MelFilterbank::melToHz(float mel) {
  return 700.0f * (powf(10.0f, mel / 2595.0f) - 1.0f);
}

bool MelFilterbank::initialize() {
  int num_fft_bins = N_FFT / 2 + 1;
  size_t filter_size = N_MELS * num_fft_bins * sizeof(float);

  // Allocate host memory
  h_filters_ = new float[N_MELS * num_fft_bins];
  std::memset(h_filters_, 0, filter_size);

  // Compute mel filter center frequencies
  float mel_min = hzToMel(static_cast<float>(FREQ_MIN));
  float mel_max = hzToMel(static_cast<float>(FREQ_MAX));

  std::vector<float> mel_points(N_MELS + 2);
  for (int i = 0; i < N_MELS + 2; ++i) {
    float mel = mel_min + (mel_max - mel_min) * i / (N_MELS + 1);
    mel_points[i] = melToHz(mel);
  }

  // Convert to FFT bin indices
  std::vector<int> fft_bins(N_MELS + 2);
  for (int i = 0; i < N_MELS + 2; ++i) {
    fft_bins[i] =
        static_cast<int>(floorf((N_FFT + 1) * mel_points[i] / SAMPLE_RATE));
  }

  // Create triangular filters
  for (int m = 0; m < N_MELS; ++m) {
    int left = fft_bins[m];
    int center = fft_bins[m + 1];
    int right = fft_bins[m + 2];

    // Rising edge
    for (int k = left; k < center && k < num_fft_bins; ++k) {
      if (center != left) {
        h_filters_[m * num_fft_bins + k] =
            static_cast<float>(k - left) / (center - left);
      }
    }

    // Falling edge
    for (int k = center; k < right && k < num_fft_bins; ++k) {
      if (right != center) {
        h_filters_[m * num_fft_bins + k] =
            static_cast<float>(right - k) / (right - center);
      }
    }
  }

  // Allocate device memory and copy
  CUDA_CHECK(cudaMalloc(&d_filters_, filter_size));
  CUDA_CHECK(
      cudaMemcpy(d_filters_, h_filters_, filter_size, cudaMemcpyHostToDevice));

  return true;
}

void MelFilterbank::cleanup() {
  if (h_filters_) {
    delete[] h_filters_;
    h_filters_ = nullptr;
  }
  if (d_filters_) {
    cudaFree(d_filters_);
    d_filters_ = nullptr;
  }
}

// ============================================================================
// MelSpectrogramProcessor Implementation
// ============================================================================

MelSpectrogramProcessor::MelSpectrogramProcessor() {
  std::memset(overlap_buffer_, 0, sizeof(overlap_buffer_));
}

MelSpectrogramProcessor::~MelSpectrogramProcessor() { cleanup(); }

bool MelSpectrogramProcessor::initialize(int max_samples) {
  if (initialized_)
    return true;

  max_samples_ = max_samples;
  max_frames_ = (max_samples - N_FFT) / HOP_LENGTH + 1;

  int num_fft_bins = N_FFT / 2 + 1;

  // Initialize stream manager
  if (!stream_manager_.initialize())
    return false;

  // Initialize mel filterbank
  if (!filterbank_.initialize())
    return false;

  // Allocate pinned host memory for async transfers
  CUDA_CHECK(cudaMallocHost(&h_audio_pinned_, max_samples * sizeof(float)));

  // Allocate device buffers
  CUDA_CHECK(cudaMalloc(&d_audio_, max_samples * sizeof(float)));
  CUDA_CHECK(
      cudaMalloc(&d_fft_, max_frames_ * num_fft_bins * sizeof(cufftComplex)));
  CUDA_CHECK(cudaMalloc(&d_power_spectrum_,
                        max_frames_ * num_fft_bins * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_mel_output_, max_frames_ * N_MELS * sizeof(float)));

  // Create Hann window on device
  float *h_window = new float[N_FFT];
  for (int i = 0; i < N_FFT; ++i) {
    h_window[i] = 0.5f * (1.0f - cosf(2.0f * M_PI * i / (N_FFT - 1)));
  }
  CUDA_CHECK(cudaMalloc(&d_window_, N_FFT * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_window_, h_window, N_FFT * sizeof(float),
                        cudaMemcpyHostToDevice));
  delete[] h_window;

  // Create cuFFT plan for batched FFT
  int n[1] = {N_FFT};
  CUFFT_CHECK(cufftPlanMany(&fft_plan_, 1, n, nullptr, 1, N_FFT, nullptr, 1,
                            num_fft_bins, CUFFT_R2C, max_frames_));

  initialized_ = true;
  std::cout << "MelSpectrogramProcessor initialized (max " << max_samples
            << " samples, " << max_frames_ << " frames)" << std::endl;
  return true;
}

void MelSpectrogramProcessor::cleanup() {
  if (!initialized_)
    return;

  cufftDestroy(fft_plan_);

  if (h_audio_pinned_)
    cudaFreeHost(h_audio_pinned_);
  if (d_audio_)
    cudaFree(d_audio_);
  if (d_fft_)
    cudaFree(d_fft_);
  if (d_power_spectrum_)
    cudaFree(d_power_spectrum_);
  if (d_mel_output_)
    cudaFree(d_mel_output_);
  if (d_window_)
    cudaFree(d_window_);

  filterbank_.cleanup();
  stream_manager_.cleanup();

  initialized_ = false;
}

int MelSpectrogramProcessor::process(const int16_t *audio, int num_samples,
                                     float *mel_output, cudaStream_t stream) {
  if (!initialized_ || num_samples > max_samples_) {
    std::cerr << "MelSpectrogramProcessor not initialized or samples exceed max"
              << std::endl;
    return 0;
  }

  if (stream == nullptr) {
    stream = stream_manager_.getStream(0);
  }

  int num_frames = (num_samples - N_FFT) / HOP_LENGTH + 1;
  if (num_frames <= 0)
    return 0;

  int num_fft_bins = N_FFT / 2 + 1;

  // Record start time
  cudaEvent_t start, end;
  cudaEventCreate(&start);
  cudaEventCreate(&end);
  cudaEventRecord(start, stream);

  // Convert int16 to float on CPU and copy to pinned memory
  for (int i = 0; i < num_samples; ++i) {
    h_audio_pinned_[i] = audio[i] / 32768.0f;
  }

  // Async copy to device
  cudaMemcpyAsync(d_audio_, h_audio_pinned_, num_samples * sizeof(float),
                  cudaMemcpyHostToDevice, stream);

  // Allocate temporary buffer for windowed frames
  float *d_windowed;
  cudaMalloc(&d_windowed, num_frames * N_FFT * sizeof(float));

  // Apply windowing
  convertAndWindowKernel<<<num_frames, N_FFT, 0, stream>>>(
      d_audio_, d_windowed, d_window_, num_frames, N_FFT, HOP_LENGTH,
      num_samples);

  // Set stream for cuFFT
  cufftSetStream(fft_plan_, stream);

  // Execute FFT
  cufftExecR2C(fft_plan_, d_windowed, d_fft_);

  // Fused mel spectrogram computation
  int shared_mem_size = num_fft_bins * sizeof(float);
  fusedMelKernel<<<num_frames, N_MELS, shared_mem_size, stream>>>(
      d_fft_, filterbank_.getDeviceFilters(), d_mel_output_, num_frames,
      num_fft_bins, N_MELS);

  // Copy result back to host
  cudaMemcpyAsync(mel_output, d_mel_output_,
                  num_frames * N_MELS * sizeof(float), cudaMemcpyDeviceToHost,
                  stream);

  // Record end time and wait
  cudaEventRecord(end, stream);
  cudaStreamSynchronize(stream);

  // Get elapsed time
  float elapsed_ms;
  cudaEventElapsedTime(&elapsed_ms, start, end);
  last_gpu_time_ns_ = static_cast<uint64_t>(elapsed_ms * 1000000.0);

  cudaFree(d_windowed);
  cudaEventDestroy(start);
  cudaEventDestroy(end);

  return num_frames;
}

int MelSpectrogramProcessor::processChunk(const int16_t *audio, int num_samples,
                                          float *mel_output, int chunk_index,
                                          cudaStream_t stream) {
  // For streaming: handle overlap between chunks
  // First chunk doesn't have overlap
  if (chunk_index == 0) {
    overlap_samples_ = 0;
    return process(audio, num_samples, mel_output, stream);
  }

  // Subsequent chunks need to prepend overlap from previous chunk
  int total_samples = overlap_samples_ + num_samples;

  // Create combined buffer
  int16_t *combined = new int16_t[total_samples];

  // Copy overlap from previous chunk (stored as float, convert back)
  for (int i = 0; i < overlap_samples_; ++i) {
    combined[i] = static_cast<int16_t>(overlap_buffer_[i] * 32768.0f);
  }

  // Copy new samples
  std::memcpy(combined + overlap_samples_, audio,
              num_samples * sizeof(int16_t));

  // Process combined audio
  int result = process(combined, total_samples, mel_output, stream);

  // Store overlap for next chunk (last N_FFT - HOP_LENGTH samples)
  overlap_samples_ = N_FFT - HOP_LENGTH;
  for (int i = 0; i < overlap_samples_; ++i) {
    int idx = num_samples - overlap_samples_ + i;
    overlap_buffer_[i] = audio[idx] / 32768.0f;
  }

  delete[] combined;
  return result;
}

} // namespace cuda
