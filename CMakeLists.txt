cmake_minimum_required(VERSION 3.18)
project(ugpu VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP)

add_library(ugpu STATIC
    src/ir_opencl.cpp
    src/ir_ptx.cpp
    src/cpu_backend.cpp
    src/opencl_backend.cpp
    src/cuda_drv_backend.cpp
    src/hw_detect.cpp
    src/memory_scheduler.cpp
    src/vulkan_backend.cpp
    src/prob_controller.cpp
    src/live_telemetry.cpp
)

target_include_directories(ugpu PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(ugpu PUBLIC ${CMAKE_DL_LIBS})

if(OpenMP_CXX_FOUND)
    target_link_libraries(ugpu PUBLIC OpenMP::OpenMP_CXX)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mavx2" HAS_AVX2)
    check_cxx_compiler_flag("-mfma" HAS_FMA)
    if(HAS_AVX2 AND HAS_FMA)
        target_compile_options(ugpu PRIVATE -mavx2 -mfma)
    endif()
endif()

add_executable(ugpu_bench benchmarks/ugpu_bench.cpp)
target_link_libraries(ugpu_bench PRIVATE ugpu)

enable_testing()
add_test(NAME cpu_correctness COMMAND ugpu_bench cpu test)
add_test(NAME opencl_correctness COMMAND ugpu_bench opencl test)
add_test(NAME cuda_ptx_correctness COMMAND ugpu_bench cuda-ptx test)
