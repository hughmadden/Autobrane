add_library(autobrane_core STATIC
  hardware_probe.cpp
  config.cpp
  lora.cpp
  safetensors.cpp
  npz_io.cpp
  tap_stream.cpp
  arena.cu
  host_memory.cpp
  decode_graph.cpp
)
autobrane_public_includes(autobrane_core)
autobrane_internal_includes(autobrane_core)
autobrane_cuda_target(autobrane_core)
target_link_libraries(autobrane_core PUBLIC
  CUDA::cudart
  nlohmann_json::nlohmann_json
  spdlog::spdlog
  yaml-cpp::yaml-cpp
  ZLIB::ZLIB
  Threads::Threads
)
if(ENABLE_FLARE)
  target_compile_definitions(autobrane_core PRIVATE AUTOBRANE_ENABLE_FLARE=1)
endif()
if(ENABLE_DEEPSEEK)
  target_compile_definitions(autobrane_core PRIVATE AUTOBRANE_ENABLE_DEEPSEEK=1)
endif()
if(ENABLE_MUSE OR ENABLE_NEMOCHONK OR ENABLE_QWEN4 OR ENABLE_DEEPSEEK OR ENABLE_INKLING OR ENABLE_BRAID OR ENABLE_CASCADE)
  target_compile_definitions(autobrane_core PRIVATE AUTOBRANE_HAS_LOCAL_GPU_BACKENDS=1)
else()
  target_compile_definitions(autobrane_core PRIVATE AUTOBRANE_HAS_LOCAL_GPU_BACKENDS=0)
endif()
