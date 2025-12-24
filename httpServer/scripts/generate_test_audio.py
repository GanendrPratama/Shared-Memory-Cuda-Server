#!/usr/bin/env python3
"""
Generate test audio files for testing the audio processing endpoint.

Usage:
    python3 generate_test_audio.py --output test_audio.raw --duration 10
"""

import argparse
import numpy as np
import struct
import sys


def generate_sine_wave(duration_sec: float, frequency_hz: float, 
                       sample_rate: int = 16000) -> np.ndarray:
    """Generate a sine wave."""
    num_samples = int(duration_sec * sample_rate)
    t = np.linspace(0, duration_sec, num_samples, dtype=np.float64)
    return np.sin(2 * np.pi * frequency_hz * t)


def generate_speech_like(duration_sec: float, sample_rate: int = 16000) -> np.ndarray:
    """Generate speech-like audio with varying frequencies and amplitude modulation."""
    num_samples = int(duration_sec * sample_rate)
    t = np.linspace(0, duration_sec, num_samples, dtype=np.float64)
    
    # Base frequencies for formants (typical speech ranges)
    f1 = 300  # First formant
    f2 = 2000  # Second formant
    f3 = 3500  # Third formant
    
    # Generate formants with amplitude modulation
    envelope = np.abs(np.sin(2 * np.pi * 3 * t))  # 3 Hz modulation
    
    audio = (0.5 * np.sin(2 * np.pi * f1 * t) +
             0.3 * np.sin(2 * np.pi * f2 * t) +
             0.2 * np.sin(2 * np.pi * f3 * t))
    
    audio *= envelope
    
    # Add some noise
    noise = np.random.randn(num_samples) * 0.02
    audio += noise
    
    # Normalize
    audio = audio / np.max(np.abs(audio)) * 0.9
    
    return audio


def generate_chirp(duration_sec: float, f_start: float, f_end: float,
                   sample_rate: int = 16000) -> np.ndarray:
    """Generate a frequency chirp (sweep from f_start to f_end)."""
    num_samples = int(duration_sec * sample_rate)
    t = np.linspace(0, duration_sec, num_samples, dtype=np.float64)
    
    # Linear chirp
    phase = 2 * np.pi * (f_start * t + (f_end - f_start) * t**2 / (2 * duration_sec))
    return np.sin(phase) * 0.8


def save_raw_audio(audio: np.ndarray, filename: str):
    """Save audio as raw PCM 16-bit file."""
    audio_int16 = (audio * 32767).astype(np.int16)
    
    with open(filename, 'wb') as f:
        f.write(audio_int16.tobytes())
    
    return len(audio_int16)


def save_wav(audio: np.ndarray, filename: str, sample_rate: int = 16000):
    """Save audio as WAV file (if scipy is available)."""
    try:
        from scipy.io import wavfile
        audio_int16 = (audio * 32767).astype(np.int16)
        wavfile.write(filename, sample_rate, audio_int16)
        return True
    except ImportError:
        print("Warning: scipy not available, skipping WAV output")
        return False


def main():
    parser = argparse.ArgumentParser(description="Generate test audio files")
    parser.add_argument("--output", "-o", default="test_audio.raw",
                        help="Output filename")
    parser.add_argument("--duration", "-d", type=float, default=1.0,
                        help="Duration in seconds")
    parser.add_argument("--sample-rate", "-s", type=int, default=16000,
                        help="Sample rate (default: 16000 for Whisper)")
    parser.add_argument("--type", "-t", 
                        choices=["sine", "speech", "chirp", "all"],
                        default="speech",
                        help="Type of audio to generate")
    parser.add_argument("--frequency", "-f", type=float, default=440.0,
                        help="Frequency for sine wave (Hz)")
    parser.add_argument("--wav", action="store_true",
                        help="Also save as WAV file")
    
    args = parser.parse_args()
    
    print(f"Generating {args.duration}s audio at {args.sample_rate}Hz")
    
    if args.type == "sine":
        audio = generate_sine_wave(args.duration, args.frequency, args.sample_rate)
        print(f"Generated {args.frequency}Hz sine wave")
    elif args.type == "speech":
        audio = generate_speech_like(args.duration, args.sample_rate)
        print("Generated speech-like audio")
    elif args.type == "chirp":
        audio = generate_chirp(args.duration, 200, 4000, args.sample_rate)
        print("Generated chirp (200-4000Hz)")
    elif args.type == "all":
        # Generate all types and concatenate
        sine = generate_sine_wave(args.duration / 3, 440, args.sample_rate)
        speech = generate_speech_like(args.duration / 3, args.sample_rate)
        chirp = generate_chirp(args.duration / 3, 200, 4000, args.sample_rate)
        audio = np.concatenate([sine, speech, chirp])
        print("Generated mixed audio (sine + speech + chirp)")
    
    # Save raw PCM
    num_samples = save_raw_audio(audio, args.output)
    file_size = num_samples * 2  # 16-bit = 2 bytes per sample
    print(f"Saved to {args.output} ({file_size} bytes, {num_samples} samples)")
    
    # Optionally save WAV
    if args.wav:
        wav_filename = args.output.rsplit('.', 1)[0] + '.wav'
        if save_wav(audio, wav_filename, args.sample_rate):
            print(f"Saved WAV to {wav_filename}")
    
    # Print curl command example
    print(f"\nTo test with the server:")
    print(f"  curl -X POST http://localhost:8000/audio/stream \\")
    print(f"    -H 'Content-Type: application/octet-stream' \\")
    print(f"    --data-binary @{args.output}")


if __name__ == "__main__":
    main()
