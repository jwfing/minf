cmake_minimum_required(VERSION 3.28)
if(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
  set(CMAKE_OSX_DEPLOYMENT_TARGET 26.0 CACHE STRING "Metal 4 needs macOS 26" FORCE)
endif()
project(minf LANGUAGES C CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-mcpu=apple-m1 -Wall -Wextra -Werror)

# Repository conventions (file length, comments, logging, errors, headers, dependencies) fail the build like warnings do.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_custom_target(conventions ALL COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/check_conventions.py
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR} COMMENT "Checking repository conventions" VERBATIM)

add_executable(cpu_bw bench/cpu_bw.c)

add_executable(gpu_info bench/gpu_info.mm)
target_link_libraries(gpu_info "-framework Metal" "-framework Foundation")

function(add_metallib name std)
  set(out ${CMAKE_BINARY_DIR}/${name}.metallib)
  set(srcs)
  foreach(src ${ARGN})
    list(APPEND srcs ${CMAKE_SOURCE_DIR}/${src})
  endforeach()
  add_custom_command(OUTPUT ${out}
    COMMAND xcrun -sdk macosx metal -std=${std} -mmacosx-version-min=${CMAKE_OSX_DEPLOYMENT_TARGET} -O3 ${srcs} -o ${out}
    DEPENDS ${srcs} ${CMAKE_SOURCE_DIR}/src/kernels/conv.h ${CMAKE_SOURCE_DIR}/src/quant_tables.h
    COMMENT "metallib ${name}")
  add_custom_target(${name}_metallib DEPENDS ${out})
endfunction()

add_metallib(tensor_probe metal4.1 bench/tensor_probe.metal)
add_executable(tensor_probe bench/tensor_probe.mm)
add_dependencies(tensor_probe tensor_probe_metallib)
target_compile_definitions(tensor_probe PRIVATE TENSOR_PROBE_METALLIB="${CMAKE_BINARY_DIR}/tensor_probe.metallib")
target_link_libraries(tensor_probe "-framework Metal" "-framework Foundation")

add_metallib(gemm_bench metal4.1 bench/gemm_bench.metal)
add_executable(gemm_bench bench/gemm_bench.mm)
add_dependencies(gemm_bench gemm_bench_metallib)
target_compile_definitions(gemm_bench PRIVATE GEMM_BENCH_METALLIB="${CMAKE_BINARY_DIR}/gemm_bench.metallib")
target_link_libraries(gemm_bench "-framework Metal" "-framework Foundation")

add_metallib(gpu_bw metal4.1 bench/gpu_bw.metal)
add_executable(gpu_bw bench/gpu_bw.mm)
add_dependencies(gpu_bw gpu_bw_metallib)
target_compile_definitions(gpu_bw PRIVATE GPU_BW_METALLIB="${CMAKE_BINARY_DIR}/gpu_bw.metallib")
target_link_libraries(gpu_bw "-framework Metal" "-framework Foundation")

add_metallib(dispatch metal4.1 bench/dispatch.metal)
add_executable(dispatch_bench bench/dispatch_bench.mm)
add_dependencies(dispatch_bench dispatch_metallib)
target_compile_definitions(dispatch_bench PRIVATE DISPATCH_METALLIB="${CMAKE_BINARY_DIR}/dispatch.metallib")
target_link_libraries(dispatch_bench "-framework Metal" "-framework Foundation")

add_executable(minf src/main.cpp src/json.cpp src/weights.cpp src/dequant.cpp src/tokenizer.mm src/chat.cpp src/qwen_ref.cpp
  src/qwen_gpu.cpp src/gpu.mm src/sampler.cpp src/convert.cpp src/qwen4_ref.cpp src/inkling_ref.cpp src/inkling_gpu.cpp src/dspark_gpu.cpp src/dspine_gpu.cpp src/server.cpp src/tune.cpp)
set_source_files_properties(src/tokenizer.mm PROPERTIES COMPILE_OPTIONS -fobjc-arc)
add_dependencies(minf minf_metallib)
target_link_libraries(minf "-framework Foundation" "-framework Accelerate" "-framework Metal" "-framework IOKit")
add_executable(dequant_dump tests/dequant_dump.cpp src/json.cpp src/weights.cpp src/dequant.cpp)
add_executable(qwen_dump tests/qwen_dump.cpp src/json.cpp src/weights.cpp src/dequant.cpp src/qwen_ref.cpp src/qwen_gpu.cpp
  src/gpu.mm)
add_dependencies(qwen_dump minf_metallib)
set_source_files_properties(src/gpu.mm PROPERTIES COMPILE_OPTIONS -fobjc-arc)
target_link_libraries(qwen_dump "-framework Accelerate" "-framework Metal" "-framework Foundation" "-framework IOKit")
add_executable(qwen4_dump tests/qwen4_dump.cpp src/json.cpp src/weights.cpp src/dequant.cpp src/qwen4_ref.cpp)
target_link_libraries(qwen4_dump "-framework Accelerate")
add_executable(sampler_dump tests/sampler_dump.cpp src/json.cpp src/sampler.cpp)
add_executable(tokenize_dump tests/tokenize_dump.mm src/json.cpp src/tokenizer.mm src/chat.cpp)
target_compile_options(tokenize_dump PRIVATE -fobjc-arc)
target_link_libraries(tokenize_dump "-framework Foundation")

add_metallib(gpu_rt_test metal4.1 tests/gpu_rt_test.metal)
add_executable(gpu_rt_test tests/gpu_rt_test.mm src/json.cpp src/weights.cpp src/gpu.mm)
add_dependencies(gpu_rt_test gpu_rt_test_metallib)
target_compile_options(gpu_rt_test PRIVATE -fobjc-arc)
target_compile_definitions(gpu_rt_test PRIVATE GPU_RT_TEST_METALLIB="${CMAKE_BINARY_DIR}/gpu_rt_test.metallib")
target_link_libraries(gpu_rt_test "-framework Metal" "-framework Foundation" "-framework IOKit")

file(GLOB MINF_KERNELS CONFIGURE_DEPENDS RELATIVE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/src/kernels/*.metal)
add_metallib(minf metal4.1 ${MINF_KERNELS})
add_executable(kernel_test tests/kernel_test.mm src/json.cpp src/weights.cpp src/dequant.cpp src/gpu.mm)
add_dependencies(kernel_test minf_metallib)
target_compile_options(kernel_test PRIVATE -fobjc-arc)
target_link_libraries(kernel_test "-framework Metal" "-framework Foundation" "-framework Accelerate" "-framework IOKit")
add_executable(gemv_bench bench/gemv_bench.mm src/json.cpp src/weights.cpp src/gpu.mm)
add_dependencies(gemv_bench minf_metallib)
target_compile_options(gemv_bench PRIVATE -fobjc-arc)
target_link_libraries(gemv_bench "-framework Metal" "-framework Foundation" "-framework IOKit")

set(LLAMA_DIR ${CMAKE_SOURCE_DIR}/third_party/llama.cpp)
if(EXISTS ${LLAMA_DIR}/build/bin/libllama.dylib)
  add_executable(llama_dump tests/llama_dump.cpp)
  target_include_directories(llama_dump PRIVATE ${LLAMA_DIR}/include ${LLAMA_DIR}/ggml/include)
  target_link_libraries(llama_dump ${LLAMA_DIR}/build/bin/libllama.dylib ${LLAMA_DIR}/build/bin/libggml.dylib
    ${LLAMA_DIR}/build/bin/libggml-base.dylib)
  set_target_properties(llama_dump PROPERTIES BUILD_RPATH ${LLAMA_DIR}/build/bin)
endif()

add_executable(mtp_accept bench/mtp_accept.cpp src/json.cpp src/weights.cpp src/dequant.cpp src/qwen_ref.cpp src/qwen_gpu.cpp
  src/gpu.mm src/tokenizer.mm src/chat.cpp)
add_dependencies(mtp_accept minf_metallib)
target_compile_options(mtp_accept PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
target_link_libraries(mtp_accept "-framework Accelerate" "-framework Metal" "-framework Foundation" "-framework IOKit")
add_executable(batch_test tests/batch_test.cpp src/json.cpp src/weights.cpp src/dequant.cpp src/qwen_ref.cpp src/qwen_gpu.cpp src/gpu.mm)
add_dependencies(batch_test minf_metallib)
target_link_libraries(batch_test "-framework Accelerate" "-framework Metal" "-framework Foundation" "-framework IOKit")
add_executable(verify_bench bench/verify_bench.cpp src/json.cpp src/weights.cpp src/dequant.cpp src/qwen_ref.cpp src/qwen_gpu.cpp src/gpu.mm)
add_dependencies(verify_bench minf_metallib)
target_link_libraries(verify_bench "-framework Accelerate" "-framework Metal" "-framework Foundation" "-framework IOKit")
add_executable(spec_sampler_test tests/spec_sampler_test.cpp src/sampler.cpp)
add_executable(gemm_q4_bench bench/gemm_q4_bench.mm src/json.cpp src/weights.cpp src/gpu.mm)
add_dependencies(gemm_q4_bench minf_metallib)
target_compile_options(gemm_q4_bench PRIVATE -fobjc-arc)
target_link_libraries(gemm_q4_bench "-framework Metal" "-framework Foundation" "-framework IOKit")
add_executable(inkling_dump tests/inkling_dump.cpp src/inkling_ref.cpp src/json.cpp src/weights.cpp src/dequant.cpp)
target_link_libraries(inkling_dump "-framework Accelerate")

add_executable(inkling_moe_test tests/inkling_moe_test.cpp src/inkling_ref.cpp src/json.cpp src/weights.cpp src/dequant.cpp src/gpu.mm)
add_dependencies(inkling_moe_test minf_metallib)
target_link_libraries(inkling_moe_test "-framework Accelerate" "-framework Metal" "-framework Foundation" "-framework IOKit")

add_executable(inkling_attn_test tests/inkling_attn_test.cpp src/inkling_ref.cpp src/json.cpp src/weights.cpp src/dequant.cpp src/gpu.mm)
add_dependencies(inkling_attn_test minf_metallib)
target_link_libraries(inkling_attn_test "-framework Accelerate" "-framework Metal" "-framework Foundation" "-framework IOKit")

add_executable(inkling_gpu_test tests/inkling_gpu_test.cpp src/inkling_gpu.cpp src/inkling_ref.cpp src/json.cpp src/weights.cpp src/dequant.cpp src/gpu.mm)
add_dependencies(inkling_gpu_test minf_metallib)
target_link_libraries(inkling_gpu_test "-framework Accelerate" "-framework Metal" "-framework Foundation" "-framework IOKit")

add_executable(dspark_logits_test tests/dspark_logits_test.cpp src/dspark_gpu.cpp src/inkling_gpu.cpp src/inkling_ref.cpp src/json.cpp src/weights.cpp src/dequant.cpp src/gpu.mm)
add_dependencies(dspark_logits_test minf_metallib)
target_link_libraries(dspark_logits_test "-framework Accelerate" "-framework Metal" "-framework Foundation" "-framework IOKit")

add_executable(draft_sample_test tests/draft_sample_test.cpp src/json.cpp src/weights.cpp src/dequant.cpp src/qwen_ref.cpp src/qwen_gpu.cpp src/gpu.mm)
add_dependencies(draft_sample_test minf_metallib)
target_link_libraries(draft_sample_test "-framework Accelerate" "-framework Metal" "-framework Foundation" "-framework IOKit")
