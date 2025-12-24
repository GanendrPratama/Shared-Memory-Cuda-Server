#!/bin/bash
# Benchmark script for Shared Memory CUDA Worker System
# 
# Usage:
#   ./benchmark.sh              # Run all benchmarks
#   ./benchmark.sh quick        # Run quick benchmark
#   ./benchmark.sh text         # Run text-only benchmark
#   ./benchmark.sh audio        # Run audio-only benchmark

set -e

SERVER_URL="${SERVER_URL:-http://localhost:8000}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/../build"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

print_header() {
    echo ""
    echo "============================================"
    echo " $1"
    echo "============================================"
}

check_server() {
    echo "Checking server health..."
    if curl -s -f "${SERVER_URL}/health" > /dev/null; then
        echo -e "${GREEN}Server is healthy${NC}"
        return 0
    else
        echo -e "${RED}Server is not responding at ${SERVER_URL}${NC}"
        return 1
    fi
}

check_metrics() {
    echo "Getting current metrics..."
    curl -s "${SERVER_URL}/metrics" | python3 -m json.tool 2>/dev/null || true
}

run_text_benchmark() {
    local requests=${1:-1000}
    local concurrency=${2:-10}
    
    print_header "Text Processing Benchmark"
    echo "Requests: ${requests}, Concurrency: ${concurrency}"
    echo ""
    
    python3 "${SCRIPT_DIR}/perf_test.py" \
        --url "${SERVER_URL}" \
        --mode text \
        --requests "${requests}" \
        --concurrency "${concurrency}" \
        --validate
}

run_audio_benchmark() {
    local requests=${1:-100}
    local concurrency=${2:-4}
    local duration=${3:-1.0}
    
    print_header "Audio Processing Benchmark"
    echo "Requests: ${requests}, Concurrency: ${concurrency}, Audio: ${duration}s"
    echo ""
    
    python3 "${SCRIPT_DIR}/perf_test.py" \
        --url "${SERVER_URL}" \
        --mode audio \
        --requests "${requests}" \
        --concurrency "${concurrency}" \
        --audio-duration "${duration}" \
        --validate
}

run_wrk_benchmark() {
    if ! command -v wrk &> /dev/null; then
        echo -e "${YELLOW}wrk not found, skipping HTTP load test${NC}"
        return 0
    fi
    
    print_header "HTTP Load Test (wrk)"
    
    # Create a temporary Lua script for POST requests
    local lua_script=$(mktemp)
    cat > "${lua_script}" << 'EOF'
wrk.method = "POST"
wrk.headers["Content-Type"] = "application/json"
wrk.body = '{"message": "hello world benchmark test message for performance testing"}'
EOF
    
    echo "Running 30-second load test..."
    wrk -t4 -c100 -d30s -s "${lua_script}" "${SERVER_URL}/process"
    
    rm -f "${lua_script}"
}

run_quick_benchmark() {
    print_header "Quick Benchmark"
    
    check_server || exit 1
    check_metrics
    
    # Quick text test
    echo ""
    echo "Running quick text benchmark (100 requests)..."
    python3 "${SCRIPT_DIR}/perf_test.py" \
        --url "${SERVER_URL}" \
        --mode text \
        --requests 100 \
        --concurrency 5
    
    # Quick audio test
    echo ""
    echo "Running quick audio benchmark (10 requests)..."
    python3 "${SCRIPT_DIR}/perf_test.py" \
        --url "${SERVER_URL}" \
        --mode audio \
        --requests 10 \
        --concurrency 2 \
        --audio-duration 0.5
}

run_full_benchmark() {
    print_header "Full Performance Benchmark"
    
    check_server || exit 1
    check_metrics
    
    # Text benchmarks at different concurrency levels
    print_header "Text Scalability Test"
    for concurrency in 1 10 50 100; do
        echo ""
        echo "--- Concurrency: ${concurrency} ---"
        python3 "${SCRIPT_DIR}/perf_test.py" \
            --url "${SERVER_URL}" \
            --mode text \
            --requests 1000 \
            --concurrency "${concurrency}"
    done
    
    # Audio benchmarks
    run_audio_benchmark 100 8 1.0
    
    # 10-second audio processing
    print_header "Long Audio Test (10 seconds)"
    python3 "${SCRIPT_DIR}/perf_test.py" \
        --url "${SERVER_URL}" \
        --mode audio \
        --requests 10 \
        --concurrency 1 \
        --audio-duration 10.0
    
    # HTTP load test
    run_wrk_benchmark
    
    # Final metrics
    print_header "Final Metrics"
    check_metrics
}

# Main
case "${1:-full}" in
    quick)
        run_quick_benchmark
        ;;
    text)
        check_server || exit 1
        run_text_benchmark ${2:-1000} ${3:-10}
        ;;
    audio)
        check_server || exit 1
        run_audio_benchmark ${2:-100} ${3:-4} ${4:-1.0}
        ;;
    wrk)
        check_server || exit 1
        run_wrk_benchmark
        ;;
    full|*)
        run_full_benchmark
        ;;
esac

print_header "Benchmark Complete"
