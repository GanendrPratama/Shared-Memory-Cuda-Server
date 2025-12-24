cmake_minimum_required(VERSION 3.18)

# Check for CUDA before enabling it
include(CheckLanguage)
check_language(CUDA)

if(CMAKE_CUDA_COMPILER)
    project(SharedMemoryCUDAServer LANGUAGES CXX CUDA)
    set(CUDA_FOUND TRUE)
    message(STATUS "CUDA compiler found: ${CMAKE_CUDA_COMPILER}")
else()
    project(SharedMemoryCUDAServer LANGUAGES CXX)
    set(CUDA_FOUND FALSE)
    message(WARNING "CUDA compiler not found - building without CUDA audio support")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CUDA_FOUND)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -arch=sm_75 --expt-relaxed-constexpr")
endif()

find_package(Threads REQUIRED)

# FetchContent for Oat++
include(FetchContent)

# Set CMake policy for Oat++ compatibility
cmake_policy(SET CMP0077 NEW)

FetchContent_Declare(
    oatpp
    GIT_REPOSITORY https://github.com/oatpp/oatpp.git
    GIT_TAG master
)
FetchContent_MakeAvailable(oatpp)

# === Server executable (no CUDA needed) ===
add_executable(server
    src/App.cpp
    src/ipc/shared_memory.cpp
    src/dispatcher/dispatcher.cpp
)

target_include_directories(server PRIVATE 
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${oatpp_SOURCE_DIR}/src
)

target_link_libraries(server PRIVATE
    oatpp
    Threads::Threads
    rt
)

# === Worker executable ===
if(CUDA_FOUND)
    # Worker with CUDA support
    add_executable(worker
        src/worker/worker.cpp
        src/cuda/mel_spectrogram.cu
        src/cuda/audio_processor.cpp
        src/ipc/shared_memory.cpp
    )
    
    target_include_directories(worker PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CUDAToolkit_INCLUDE_DIRS}
    )
    
    target_link_libraries(worker PRIVATE
        CUDA::cudart
        CUDA::cufft
        Threads::Threads
        rt
    )
    
    set_target_properties(worker PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
    )
    
    target_compile_definitions(worker PRIVATE CUDA_ENABLED=1)
else()
    # Worker without CUDA (text-only mode)
    add_executable(worker
        src/worker/worker_nocuda.cpp
        src/ipc/shared_memory.cpp
    )
    
    target_include_directories(worker PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    
    target_link_libraries(worker PRIVATE
        Threads::Threads
        rt
    )
    
    target_compile_definitions(worker PRIVATE CUDA_ENABLED=0)
endif()

# === Test executable for IPC ===
add_executable(test_ipc
    test/test_ipc.cpp
    src/ipc/shared_memory.cpp
)

target_include_directories(test_ipc PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_ipc PRIVATE
    Threads::Threads
    rt
)

# Enable testing
enable_testing()
add_test(NAME IPCTest COMMAND test_ipc)

# Print build summary
message(STATUS "")
message(STATUS "=== Build Configuration ===")
message(STATUS "CUDA Support: ${CUDA_FOUND}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "===========================")
