add_library(autobrane_model_flare STATIC
  flare_http.cpp
  flare_backend.cpp
)
autobrane_public_includes(autobrane_model_flare)
autobrane_internal_includes(autobrane_model_flare)
target_link_libraries(autobrane_model_flare PUBLIC
  autobrane_core
  autobrane_interp
  CURL::libcurl
  nlohmann_json::nlohmann_json
  spdlog::spdlog
)
