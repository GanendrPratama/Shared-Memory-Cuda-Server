#!/usr/bin/env python3
"""
Performance Test Client for Shared Memory CUDA Worker System

Usage:
    python3 perf_test.py --url http://localhost:8000 --requests 1000
    python3 perf_test.py --url http://localhost:8000 --mode audio --requests 100
"""

import argparse
import requests
import numpy as np
import time
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List, Optional
import struct


@dataclass
class LatencyStats:
    min_ms: float
    max_ms: float
    mean_ms: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    p999_ms: float
    
    def __str__(self):
        return (f"  min: {self.min_ms:.2f}ms\n"
                f"  p50: {self.p50_ms:.2f}ms\n"
                f"  p90: {self.p90_ms:.2f}ms\n"
                f"  p95: {self.p95_ms:.2f}ms\n"
                f"  p99: {self.p99_ms:.2f}ms\n"
                f"  p99.9: {self.p999_ms:.2f}ms\n"
                f"  max: {self.max_ms:.2f}ms\n"
                f"  mean: {self.mean_ms:.2f}ms")


def calculate_stats(latencies_ms: List[float]) -> LatencyStats:
    """Calculate latency statistics from a list of latencies in milliseconds."""
    arr = np.array(latencies_ms)
    return LatencyStats(
        min_ms=np.min(arr),
        max_ms=np.max(arr),
        mean_ms=np.mean(arr),
        p50_ms=np.percentile(arr, 50),
        p90_ms=np.percentile(arr, 90),
        p95_ms=np.percentile(arr, 95),
        p99_ms=np.percentile(arr, 99),
        p999_ms=np.percentile(arr, 99.9)
    )


def generate_test_audio(duration_sec: float = 1.0, sample_rate: int = 16000) -> bytes:
    """Generate synthetic test audio (sine wave)."""
    num_samples = int(duration_sec * sample_rate)
    t = np.linspace(0, duration_sec, num_samples, dtype=np.float32)
    
    # Generate a 440Hz sine wave with some harmonics
    audio = np.sin(2 * np.pi * 440 * t) * 0.5
    audio += np.sin(2 * np.pi * 880 * t) * 0.3
    audio += np.sin(2 * np.pi * 1320 * t) * 0.2
    
    # Convert to int16
    audio_int16 = (audio * 32767).astype(np.int16)
    return audio_int16.tobytes()


def test_text_single(url: str, message: str) -> tuple:
    """Send a single text processing request and return (latency_ms, success)."""
    start = time.perf_counter_ns()
    try:
        response = requests.post(
            f"{url}/process",
            json={"message": message},
            timeout=10.0
        )
        end = time.perf_counter_ns()
        
        if response.status_code == 200:
            return ((end - start) / 1e6, True, response.json())
        else:
            return ((end - start) / 1e6, False, None)
    except Exception as e:
        end = time.perf_counter_ns()
        return ((end - start) / 1e6, False, str(e))


def test_audio_single(url: str, audio_data: bytes) -> tuple:
    """Send a single audio processing request and return (latency_ms, success)."""
    start = time.perf_counter_ns()
    try:
        response = requests.post(
            f"{url}/audio/stream",
            data=audio_data,
            headers={"Content-Type": "application/octet-stream"},
            timeout=30.0
        )
        end = time.perf_counter_ns()
        
        if response.status_code == 200:
            return ((end - start) / 1e6, True, response.json())
        else:
            return ((end - start) / 1e6, False, response.text)
    except Exception as e:
        end = time.perf_counter_ns()
        return ((end - start) / 1e6, False, str(e))


def run_text_benchmark(url: str, num_requests: int, concurrency: int, 
                       message_size: int = 100) -> dict:
    """Run text processing benchmark."""
    message = "x" * message_size
    latencies = []
    errors = 0
    
    print(f"\nRunning text benchmark: {num_requests} requests, "
          f"{concurrency} concurrent, {message_size} bytes")
    
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(test_text_single, url, message) 
                   for _ in range(num_requests)]
        
        for future in as_completed(futures):
            latency, success, result = future.result()
            if success:
                latencies.append(latency)
            else:
                errors += 1
    
    elapsed = time.time() - start_time
    
    if not latencies:
        print("ERROR: All requests failed!")
        return None
    
    stats = calculate_stats(latencies)
    throughput = len(latencies) / elapsed
    
    result = {
        "type": "text",
        "num_requests": num_requests,
        "successful": len(latencies),
        "errors": errors,
        "elapsed_sec": elapsed,
        "throughput_rps": throughput,
        "latency": stats
    }
    
    return result


def run_audio_benchmark(url: str, num_requests: int, concurrency: int,
                        audio_duration_sec: float = 1.0) -> dict:
    """Run audio processing benchmark."""
    audio_data = generate_test_audio(audio_duration_sec)
    latencies = []
    gpu_times = []
    errors = 0
    
    print(f"\nRunning audio benchmark: {num_requests} requests, "
          f"{concurrency} concurrent, {audio_duration_sec}s audio")
    
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(test_audio_single, url, audio_data)
                   for _ in range(num_requests)]
        
        for future in as_completed(futures):
            latency, success, result = future.result()
            if success:
                latencies.append(latency)
                if result and "gpu_time_ns" in result:
                    gpu_times.append(result["gpu_time_ns"] / 1e6)
            else:
                errors += 1
    
    elapsed = time.time() - start_time
    
    if not latencies:
        print("ERROR: All requests failed!")
        return None
    
    stats = calculate_stats(latencies)
    throughput = len(latencies) / elapsed
    
    # Calculate real-time factor
    total_audio_sec = len(latencies) * audio_duration_sec
    rtf = total_audio_sec / elapsed
    
    result = {
        "type": "audio",
        "num_requests": num_requests,
        "successful": len(latencies),
        "errors": errors,
        "elapsed_sec": elapsed,
        "throughput_rps": throughput,
        "real_time_factor": rtf,
        "latency": stats,
    }
    
    if gpu_times:
        result["gpu_latency"] = calculate_stats(gpu_times)
    
    return result


def check_targets(results: dict, mode: str) -> bool:
    """Check if results meet performance targets."""
    passed = True
    
    print("\n=== Target Validation ===")
    
    if mode == "text":
        targets = {
            "p50": (5.0, results["latency"].p50_ms),
            "p95": (15.0, results["latency"].p95_ms),
            "p99": (25.0, results["latency"].p99_ms),
        }
        
        for name, (target, actual) in targets.items():
            status = "✓" if actual < target else "✗"
            print(f"  {name}: {actual:.2f}ms (target: <{target}ms) {status}")
            if actual >= target:
                passed = False
        
        if results["throughput_rps"] >= 10000:
            print(f"  throughput: {results['throughput_rps']:.0f} rps (target: >10000) ✓")
        else:
            print(f"  throughput: {results['throughput_rps']:.0f} rps (target: >10000) ✗")
            passed = False
    
    elif mode == "audio":
        # First chunk latency target: <50ms (using p50 as proxy)
        if results["latency"].p50_ms < 100:
            print(f"  p50 latency: {results['latency'].p50_ms:.2f}ms (target: <100ms) ✓")
        else:
            print(f"  p50 latency: {results['latency'].p50_ms:.2f}ms (target: <100ms) ✗")
            passed = False
        
        # Real-time factor target: >10x
        if results["real_time_factor"] >= 10:
            print(f"  real-time factor: {results['real_time_factor']:.1f}x (target: >10x) ✓")
        else:
            print(f"  real-time factor: {results['real_time_factor']:.1f}x (target: >10x) ✗")
            passed = False
    
    return passed


def main():
    parser = argparse.ArgumentParser(description="Performance test client")
    parser.add_argument("--url", default="http://localhost:8000", 
                        help="Server URL")
    parser.add_argument("--mode", choices=["text", "audio", "both"], default="text",
                        help="Test mode")
    parser.add_argument("--requests", type=int, default=1000,
                        help="Number of requests")
    parser.add_argument("--concurrency", type=int, default=10,
                        help="Number of concurrent clients")
    parser.add_argument("--message-size", type=int, default=100,
                        help="Text message size in bytes")
    parser.add_argument("--audio-duration", type=float, default=1.0,
                        help="Audio duration in seconds")
    parser.add_argument("--validate", action="store_true",
                        help="Validate against performance targets")
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("Shared Memory CUDA Worker Performance Test")
    print("=" * 50)
    print(f"Server URL: {args.url}")
    
    # Check server health
    try:
        resp = requests.get(f"{args.url}/health", timeout=5.0)
        if resp.status_code != 200:
            print(f"ERROR: Server health check failed: {resp.text}")
            sys.exit(1)
        print("Server health: OK")
    except Exception as e:
        print(f"ERROR: Cannot connect to server: {e}")
        sys.exit(1)
    
    # Get metrics before test
    try:
        resp = requests.get(f"{args.url}/metrics", timeout=5.0)
        if resp.status_code == 200:
            metrics = resp.json()
            print(f"Active workers: {metrics.get('active_workers', 'unknown')}")
    except:
        pass
    
    all_passed = True
    
    if args.mode in ["text", "both"]:
        results = run_text_benchmark(
            args.url, args.requests, args.concurrency, args.message_size)
        
        if results:
            print("\n=== Text Processing Results ===")
            print(f"Requests: {results['successful']}/{results['num_requests']} "
                  f"({results['errors']} errors)")
            print(f"Elapsed: {results['elapsed_sec']:.2f}s")
            print(f"Throughput: {results['throughput_rps']:.2f} req/s")
            print(f"Latency:\n{results['latency']}")
            
            if args.validate:
                if not check_targets(results, "text"):
                    all_passed = False
    
    if args.mode in ["audio", "both"]:
        results = run_audio_benchmark(
            args.url, args.requests, args.concurrency, args.audio_duration)
        
        if results:
            print("\n=== Audio Processing Results ===")
            print(f"Requests: {results['successful']}/{results['num_requests']} "
                  f"({results['errors']} errors)")
            print(f"Elapsed: {results['elapsed_sec']:.2f}s")
            print(f"Real-time factor: {results['real_time_factor']:.2f}x")
            print(f"Latency:\n{results['latency']}")
            
            if "gpu_latency" in results:
                print(f"GPU Latency:\n{results['gpu_latency']}")
            
            if args.validate:
                if not check_targets(results, "audio"):
                    all_passed = False
    
    print("\n" + "=" * 50)
    if args.validate:
        if all_passed:
            print("✓ All performance targets met")
            sys.exit(0)
        else:
            print("✗ Some performance targets missed")
            sys.exit(1)
    else:
        print("Benchmark complete")


if __name__ == "__main__":
    main()
