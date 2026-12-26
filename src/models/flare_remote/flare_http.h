#pragma once

#include <nlohmann/json.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace autobrane::flare {

struct FlareHttpConfig {
  std::string base_url = "http://127.0.0.1:8000";
  std::string admin_url = "http://127.0.0.1:8000";
  std::string api_key;        // Runtime-only serving bearer token (never logged or persisted)
  std::string admin_api_key;  // Optional admin bearer token for /admin/* (falls back to api_key)
  long connect_timeout_s = 10;
  long default_timeout_s = 600;
};

struct HttpResponse {
  long status = 0;
  std::string body;
  std::map<std::string, std::string> headers;  // Lowercase header names
};

struct FramedBinary {
  nlohmann::json header;
  std::vector<uint8_t> payload;
};

// Parses Flare's observatory framed binary response: `[u32_le hdr_len][hdr_json][payload]`.
FramedBinary parse_framed_binary(const std::string& body);

// Standard RFC 4648 base64 decoder.
std::vector<uint8_t> base64_decode(const std::string& input);

// Percent-encodes a single URL path segment (e.g., LoRA adapter name).
std::string url_encode_segment(const std::string& segment);

// Strips trailing slashes from a base URL.
std::string normalize_base_url(std::string url);

// Trims leading/trailing ASCII whitespace from a bearer token (empty if whitespace-only).
std::string normalize_bearer_token(std::string token);

// Returns true iff `url` targets `cfg.admin_url` with an `/admin` or `/admin/*` path.
bool is_admin_endpoint_url(const FlareHttpConfig& cfg, const std::string& url);

// Selects the bearer token for `url`: trimmed `admin_api_key` (falling back to trimmed
// `api_key` when unset or whitespace-only) strictly on `/admin/*` requests against
// `cfg.admin_url`, and trimmed `api_key` only elsewhere.
std::string select_bearer_token(const FlareHttpConfig& cfg, const std::string& url);

class FlareHttpClient {
 public:
  explicit FlareHttpClient(FlareHttpConfig cfg = {});

  void set_config(FlareHttpConfig cfg);
  [[nodiscard]] FlareHttpConfig config() const;

  HttpResponse request(const std::string& method, const std::string& url,
                       const std::string& body = {}, const std::string& content_type = {},
                       long timeout_s = 0, const std::atomic<bool>* cancel = nullptr) const;

  HttpResponse request_ms(const std::string& method, const std::string& url,
                          const std::string& body = {}, const std::string& content_type = {},
                          long timeout_ms = 0, const std::atomic<bool>* cancel = nullptr) const;

  nlohmann::json get_json(const std::string& url, long timeout_s = 30,
                          const std::atomic<bool>* cancel = nullptr) const;

  nlohmann::json get_json_ms(const std::string& url, long timeout_ms,
                             const std::atomic<bool>* cancel = nullptr) const;

  nlohmann::json post_json(const std::string& url, const nlohmann::json& payload,
                           long timeout_s = 0, const std::atomic<bool>* cancel = nullptr) const;

  nlohmann::json patch_json(const std::string& url, const nlohmann::json& payload,
                            long timeout_s = 60, const std::atomic<bool>* cancel = nullptr) const;

  nlohmann::json delete_json(const std::string& url, long timeout_s = 60,
                             const std::atomic<bool>* cancel = nullptr) const;

  HttpResponse post_json_raw(const std::string& url, const nlohmann::json& payload,
                             long timeout_s = 0, const std::atomic<bool>* cancel = nullptr) const;

  HttpResponse post_binary(const std::string& url, const void* data, std::size_t len,
                           long timeout_s = 0, const std::atomic<bool>* cancel = nullptr) const;

  nlohmann::json post_multipart_lora(const std::string& url, const std::string& name, int slot,
                                     float scale, const std::string& alias,
                                     const std::filesystem::path& safetensors_path,
                                     const std::filesystem::path& adapter_config_path = {},
                                     long timeout_s = 180) const;

  // Streams an OpenAI-compatible SSE POST endpoint (`data: <json>\n\n`).
  // Stops cleanly on `[DONE]`, when `on_data` returns false, or when `*cancel` becomes true.
  void post_sse(const std::string& url, const nlohmann::json& payload,
                const std::function<bool(const std::string& data_line)>& on_data,
                const std::atomic<bool>* cancel = nullptr) const;

  // Streams a chunked `[u32_le payload_len][payload]` binary endpoint using curl_multi_poll
  // so cancellation via `stop_flag` aborts within <= 50 ms even when the stream is idle.
  // Returns true if the stream connected (HTTP 200) and ran until EOF or `stop_flag`.
  bool get_framed_stream(const std::string& url,
                         const std::function<bool(const uint8_t* payload, std::size_t len)>& on_frame,
                         const std::atomic<bool>* stop_flag) const;

 private:
  mutable std::mutex cfg_mu_;
  FlareHttpConfig cfg_;
};

}  // namespace autobrane::flare
