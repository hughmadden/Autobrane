#include "models/flare_remote/flare_http.h"

#include <curl/curl.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace autobrane::flare {

namespace {

constexpr std::size_t kMaxFramedStreamPacketBytes = 4ULL * 1024ULL * 1024ULL;
constexpr std::size_t kMaxHttpResponseBytes = 256ULL * 1024ULL * 1024ULL;

struct CurlGlobalGuard {
  CurlGlobalGuard() { curl_global_init(CURL_GLOBAL_DEFAULT); }
  ~CurlGlobalGuard() { curl_global_cleanup(); }
};

void ensure_curl_init() {
  static CurlGlobalGuard guard;
  (void)guard;
}

std::string to_lower_ascii(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

std::string trim_ascii(std::string s) {
  auto is_ws = [](unsigned char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
  };
  std::size_t first = 0;
  while (first < s.size() && is_ws(static_cast<unsigned char>(s[first]))) ++first;
  std::size_t last = s.size();
  while (last > first && is_ws(static_cast<unsigned char>(s[last - 1]))) --last;
  if (first == 0 && last == s.size()) return s;
  return s.substr(first, last - first);
}

std::string extract_http_error_detail(const std::string& body) {
  if (body.empty()) return {};
  try {
    const auto j = nlohmann::json::parse(body);
    if (j.is_object() && j.contains("error")) {
      const auto& e = j["error"];
      if (e.is_string()) return e.get<std::string>();
      if (e.is_object() && e.contains("message") && e["message"].is_string()) {
        return e["message"].get<std::string>();
      }
    }
    if (j.is_object() && j.contains("message") && j["message"].is_string()) {
      return j["message"].get<std::string>();
    }
  } catch (...) {
  }
  return body.size() > 320 ? (body.substr(0, 320) + "...") : body;
}

struct StringWriteCtx {
  std::string* body = nullptr;
  bool overflow = false;
  std::exception_ptr exc;
};

std::size_t write_string_cb(char* ptr, std::size_t size, std::size_t nmemb, void* userdata) {
  auto* ctx = static_cast<StringWriteCtx*>(userdata);
  const std::size_t n = size * nmemb;
  if (n > kMaxHttpResponseBytes || ctx->body->size() > kMaxHttpResponseBytes - n) {
    ctx->overflow = true;
    return 0;
  }
  try {
    ctx->body->append(ptr, n);
    return n;
  } catch (...) {
    ctx->exc = std::current_exception();
    return 0;
  }
}

std::size_t header_map_cb(char* buffer, std::size_t size, std::size_t nitems, void* userdata) {
  const std::size_t total = size * nitems;
  auto* hdrs = static_cast<std::map<std::string, std::string>*>(userdata);
  std::string line(buffer, total);
  const auto colon = line.find(':');
  if (colon != std::string::npos) {
    const std::string key = to_lower_ascii(trim_ascii(line.substr(0, colon)));
    const std::string val = trim_ascii(line.substr(colon + 1));
    if (!key.empty()) (*hdrs)[key] = val;
  }
  return total;
}

int cancel_xferinfo_cb(void* clientp, curl_off_t, curl_off_t, curl_off_t, curl_off_t) {
  const auto* cancel = static_cast<const std::atomic<bool>*>(clientp);
  if (cancel && cancel->load(std::memory_order_acquire)) return 1;
  return 0;
}

curl_slist* build_common_headers(const FlareHttpConfig& cfg, const std::string& url,
                                 const std::string& content_type,
                                 const std::string& accept = {}) {
  curl_slist* hdrs = nullptr;
  hdrs = curl_slist_append(hdrs, "User-Agent: autobrane-flare/0.1");
  hdrs = curl_slist_append(hdrs, "Expect:");  // Avoid 100-continue stalls on local/LAN POSTs
  if (!content_type.empty()) {
    hdrs = curl_slist_append(hdrs, ("Content-Type: " + content_type).c_str());
  }
  if (!accept.empty()) {
    hdrs = curl_slist_append(hdrs, ("Accept: " + accept).c_str());
  }
  const std::string token = select_bearer_token(cfg, url);
  if (!token.empty()) {
    hdrs = curl_slist_append(hdrs, ("Authorization: Bearer " + token).c_str());
  }
  return hdrs;
}

void throw_if_http_error(const std::string& method, const std::string& url,
                         const HttpResponse& resp) {
  if (resp.status >= 200 && resp.status < 300) return;
  const std::string detail = extract_http_error_detail(resp.body);
  throw std::runtime_error("Flare HTTP " + method + " " + url + " failed (" +
                           std::to_string(resp.status) + ")" +
                           (detail.empty() ? std::string() : (": " + detail)));
}

}  // namespace

std::string normalize_base_url(std::string url) {
  url = trim_ascii(std::move(url));
  while (!url.empty() && url.back() == '/') url.pop_back();
  return url;
}

std::string normalize_bearer_token(std::string token) {
  return trim_ascii(std::move(token));
}

bool is_admin_endpoint_url(const FlareHttpConfig& cfg, const std::string& url) {
  const std::string admin_base =
      normalize_base_url(cfg.admin_url.empty() ? cfg.base_url : cfg.admin_url);
  if (admin_base.empty()) return false;
  if (url.size() <= admin_base.size() || url.compare(0, admin_base.size(), admin_base) != 0) {
    return false;
  }
  if (url[admin_base.size()] != '/') return false;

  std::string_view rest(url.data() + admin_base.size(), url.size() - admin_base.size());
  const std::size_t qpos = rest.find_first_of("?#");
  if (qpos != std::string_view::npos) rest = rest.substr(0, qpos);
  if (!(rest == "/admin" || rest.rfind("/admin/", 0) == 0)) return false;

  // Reject dot-segments or encoded dots to prevent path-traversal confusion (e.g. /admin/../v1/*).
  std::size_t pos = 1;
  while (pos < rest.size()) {
    const std::size_t slash = rest.find('/', pos);
    const std::string_view seg =
        (slash == std::string_view::npos) ? rest.substr(pos) : rest.substr(pos, slash - pos);
    if (seg == "." || seg == ".." || seg.find("%2e") != std::string_view::npos ||
        seg.find("%2E") != std::string_view::npos) {
      return false;
    }
    if (slash == std::string_view::npos) break;
    pos = slash + 1;
  }
  return true;
}

std::string select_bearer_token(const FlareHttpConfig& cfg, const std::string& url) {
  const std::string serve_key = normalize_bearer_token(cfg.api_key);
  if (is_admin_endpoint_url(cfg, url)) {
    const std::string admin_key = normalize_bearer_token(cfg.admin_api_key);
    return !admin_key.empty() ? admin_key : serve_key;
  }
  return serve_key;
}

std::string url_encode_segment(const std::string& segment) {
  std::ostringstream oss;
  oss << std::hex << std::uppercase;
  for (unsigned char c : segment) {
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
        c == '-' || c == '_' || c == '.' || c == '~') {
      oss << static_cast<char>(c);
    } else {
      oss << '%' << std::setw(2) << std::setfill('0') << static_cast<int>(c);
    }
  }
  return oss.str();
}

std::vector<uint8_t> base64_decode(const std::string& input) {
  static const std::array<int8_t, 256> kDec = []() {
    std::array<int8_t, 256> t{};
    t.fill(-1);
    for (int i = 0; i < 26; ++i) t[static_cast<std::size_t>('A' + i)] = static_cast<int8_t>(i);
    for (int i = 0; i < 26; ++i) t[static_cast<std::size_t>('a' + i)] = static_cast<int8_t>(26 + i);
    for (int i = 0; i < 10; ++i) t[static_cast<std::size_t>('0' + i)] = static_cast<int8_t>(52 + i);
    t[static_cast<std::size_t>('+')] = 62;
    t[static_cast<std::size_t>('/')] = 63;
    return t;
  }();

  std::vector<uint8_t> out;
  out.reserve((input.size() * 3) / 4);
  uint32_t val = 0;
  int valb = -8;
  for (unsigned char c : input) {
    if (c == '=') break;
    const int8_t d = kDec[c];
    if (d < 0) continue;
    val = (val << 6) | static_cast<uint32_t>(d);
    valb += 6;
    if (valb >= 0) {
      out.push_back(static_cast<uint8_t>((val >> valb) & 0xFFu));
      valb -= 8;
    }
  }
  return out;
}

FramedBinary parse_framed_binary(const std::string& body) {
  if (body.size() < 4) {
    throw std::runtime_error("Flare framed binary response truncated (< 4 bytes)");
  }
  const auto* p = reinterpret_cast<const uint8_t*>(body.data());
  const uint32_t hdr_len = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                           (static_cast<uint32_t>(p[2]) << 16) |
                           (static_cast<uint32_t>(p[3]) << 24);
  if (4ULL + static_cast<std::size_t>(hdr_len) > body.size()) {
    throw std::runtime_error("Flare framed binary header_len (" + std::to_string(hdr_len) +
                             ") exceeds body size (" + std::to_string(body.size()) + ")");
  }
  FramedBinary fb;
  fb.header = nlohmann::json::parse(body.data() + 4, body.data() + 4 + hdr_len);
  const std::size_t pay_off = 4ULL + static_cast<std::size_t>(hdr_len);
  const std::size_t pay_len = body.size() - pay_off;
  fb.payload.resize(pay_len);
  if (pay_len > 0) {
    std::memcpy(fb.payload.data(), body.data() + pay_off, pay_len);
  }
  return fb;
}

FlareHttpClient::FlareHttpClient(FlareHttpConfig cfg) : cfg_(std::move(cfg)) {
  cfg_.base_url = normalize_base_url(std::move(cfg_.base_url));
  cfg_.admin_url = normalize_base_url(std::move(cfg_.admin_url));
  if (cfg_.admin_url.empty()) cfg_.admin_url = cfg_.base_url;
  cfg_.api_key = normalize_bearer_token(std::move(cfg_.api_key));
  cfg_.admin_api_key = normalize_bearer_token(std::move(cfg_.admin_api_key));
}

void FlareHttpClient::set_config(FlareHttpConfig cfg) {
  cfg.base_url = normalize_base_url(std::move(cfg.base_url));
  cfg.admin_url = normalize_base_url(std::move(cfg.admin_url));
  if (cfg.admin_url.empty()) cfg.admin_url = cfg.base_url;
  cfg.api_key = normalize_bearer_token(std::move(cfg.api_key));
  cfg.admin_api_key = normalize_bearer_token(std::move(cfg.admin_api_key));
  std::lock_guard<std::mutex> lk(cfg_mu_);
  cfg_ = std::move(cfg);
}

FlareHttpConfig FlareHttpClient::config() const {
  std::lock_guard<std::mutex> lk(cfg_mu_);
  return cfg_;
}

HttpResponse FlareHttpClient::request(const std::string& method, const std::string& url,
                                      const std::string& body, const std::string& content_type,
                                      long timeout_s, const std::atomic<bool>* cancel) const {
  return request_ms(method, url, body, content_type, timeout_s > 0 ? timeout_s * 1000L : 0L,
                    cancel);
}

HttpResponse FlareHttpClient::request_ms(const std::string& method, const std::string& url,
                                         const std::string& body, const std::string& content_type,
                                         long timeout_ms, const std::atomic<bool>* cancel) const {
  ensure_curl_init();
  const auto cfg = config();
  CURL* curl = curl_easy_init();
  if (!curl) throw std::runtime_error("curl_easy_init failed");

  HttpResponse resp;
  StringWriteCtx write_ctx{&resp.body, false, nullptr};
  curl_slist* hdrs = build_common_headers(cfg, url, content_type);

  curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl, CURLOPT_HTTPHEADER, hdrs);
  curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, cfg.connect_timeout_s);
  curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS,
                   timeout_ms > 0 ? timeout_ms : cfg.default_timeout_s * 1000L);
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_string_cb);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, &write_ctx);
  curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, header_map_cb);
  curl_easy_setopt(curl, CURLOPT_HEADERDATA, &resp.headers);

  if (method == "POST") {
    curl_easy_setopt(curl, CURLOPT_POST, 1L);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.data());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(body.size()));
  } else if (method != "GET") {
    curl_easy_setopt(curl, CURLOPT_CUSTOMREQUEST, method.c_str());
    if (!body.empty()) {
      curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.data());
      curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(body.size()));
    }
  }

  if (cancel) {
    curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, cancel_xferinfo_cb);
    curl_easy_setopt(curl, CURLOPT_XFERINFODATA, const_cast<std::atomic<bool>*>(cancel));
  }

  const CURLcode rc = curl_easy_perform(curl);
  curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &resp.status);
  curl_slist_free_all(hdrs);
  curl_easy_cleanup(curl);

  if (write_ctx.exc) std::rethrow_exception(write_ctx.exc);
  if (write_ctx.overflow) {
    throw std::runtime_error("Flare HTTP " + method + " " + url +
                             " response exceeded 256 MiB cap");
  }
  if (rc == CURLE_ABORTED_BY_CALLBACK && cancel && cancel->load(std::memory_order_acquire)) {
    throw std::runtime_error("Flare HTTP " + method + " " + url + " cancelled");
  }
  if (rc != CURLE_OK) {
    throw std::runtime_error("Flare HTTP " + method + " " + url +
                             " transport error: " + curl_easy_strerror(rc));
  }
  return resp;
}

nlohmann::json FlareHttpClient::get_json(const std::string& url, long timeout_s,
                                         const std::atomic<bool>* cancel) const {
  const auto resp = request("GET", url, {}, {}, timeout_s, cancel);
  throw_if_http_error("GET", url, resp);
  return resp.body.empty() ? nlohmann::json::object() : nlohmann::json::parse(resp.body);
}

nlohmann::json FlareHttpClient::get_json_ms(const std::string& url, long timeout_ms,
                                            const std::atomic<bool>* cancel) const {
  const auto resp = request_ms("GET", url, {}, {}, timeout_ms, cancel);
  throw_if_http_error("GET", url, resp);
  return resp.body.empty() ? nlohmann::json::object() : nlohmann::json::parse(resp.body);
}

nlohmann::json FlareHttpClient::post_json(const std::string& url, const nlohmann::json& payload,
                                          long timeout_s, const std::atomic<bool>* cancel) const {
  const auto resp = post_json_raw(url, payload, timeout_s, cancel);
  return resp.body.empty() ? nlohmann::json::object() : nlohmann::json::parse(resp.body);
}

nlohmann::json FlareHttpClient::patch_json(const std::string& url, const nlohmann::json& payload,
                                           long timeout_s, const std::atomic<bool>* cancel) const {
  const std::string encoded = payload.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
  const auto resp = request("PATCH", url, encoded, "application/json", timeout_s, cancel);
  throw_if_http_error("PATCH", url, resp);
  return resp.body.empty() ? nlohmann::json::object() : nlohmann::json::parse(resp.body);
}

nlohmann::json FlareHttpClient::delete_json(const std::string& url, long timeout_s,
                                            const std::atomic<bool>* cancel) const {
  const auto resp = request("DELETE", url, {}, {}, timeout_s, cancel);
  throw_if_http_error("DELETE", url, resp);
  return resp.body.empty() ? nlohmann::json::object() : nlohmann::json::parse(resp.body);
}

HttpResponse FlareHttpClient::post_json_raw(const std::string& url, const nlohmann::json& payload,
                                            long timeout_s, const std::atomic<bool>* cancel) const {
  const std::string encoded = payload.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
  const auto resp = request("POST", url, encoded, "application/json", timeout_s, cancel);
  throw_if_http_error("POST", url, resp);
  return resp;
}

HttpResponse FlareHttpClient::post_binary(const std::string& url, const void* data,
                                          std::size_t len, long timeout_s,
                                          const std::atomic<bool>* cancel) const {
  std::string body;
  if (data && len > 0) body.assign(static_cast<const char*>(data), len);
  const auto resp =
      request("POST", url, body, "application/octet-stream", timeout_s, cancel);
  throw_if_http_error("POST", url, resp);
  return resp;
}

nlohmann::json FlareHttpClient::post_multipart_lora(
    const std::string& url, const std::string& name, int slot, float scale,
    const std::string& alias, const std::filesystem::path& safetensors_path,
    const std::filesystem::path& adapter_config_path, long timeout_s) const {
  ensure_curl_init();
  const auto cfg = config();
  CURL* curl = curl_easy_init();
  if (!curl) throw std::runtime_error("curl_easy_init failed");

  HttpResponse resp;
  StringWriteCtx write_ctx{&resp.body, false, nullptr};
  curl_slist* hdrs = build_common_headers(cfg, url, {});
  curl_mime* mime = curl_mime_init(curl);

  auto add_text_part = [&](const char* field_name, const std::string& val) {
    curl_mimepart* p = curl_mime_addpart(mime);
    curl_mime_name(p, field_name);
    curl_mime_data(p, val.c_str(), val.size());
  };

  add_text_part("name", name);
  if (slot >= 0) {
    add_text_part("slot", std::to_string(slot));
  }
  {
    std::ostringstream oss;
    oss << std::setprecision(7) << scale;
    add_text_part("scale", oss.str());
  }
  if (!alias.empty()) {
    add_text_part("alias", alias);
  }
  if (!adapter_config_path.empty() && std::filesystem::exists(adapter_config_path)) {
    curl_mimepart* cfg_part = curl_mime_addpart(mime);
    curl_mime_name(cfg_part, "adapter_config");
    curl_mime_filedata(cfg_part, adapter_config_path.string().c_str());
    curl_mime_type(cfg_part, "application/json");
  }
  {
    curl_mimepart* sf_part = curl_mime_addpart(mime);
    curl_mime_name(sf_part, "safetensors");
    curl_mime_filedata(sf_part, safetensors_path.string().c_str());
    curl_mime_filename(sf_part, "adapter_model.safetensors");
    curl_mime_type(sf_part, "application/octet-stream");
  }

  curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl, CURLOPT_HTTPHEADER, hdrs);
  curl_easy_setopt(curl, CURLOPT_MIMEPOST, mime);
  curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, cfg.connect_timeout_s);
  curl_easy_setopt(curl, CURLOPT_TIMEOUT, timeout_s > 0 ? timeout_s : cfg.default_timeout_s);
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_string_cb);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, &write_ctx);
  curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, header_map_cb);
  curl_easy_setopt(curl, CURLOPT_HEADERDATA, &resp.headers);

  const CURLcode rc = curl_easy_perform(curl);
  curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &resp.status);
  curl_mime_free(mime);
  curl_slist_free_all(hdrs);
  curl_easy_cleanup(curl);

  if (write_ctx.exc) std::rethrow_exception(write_ctx.exc);
  if (write_ctx.overflow) {
    throw std::runtime_error("Flare multipart POST " + url + " response exceeded 256 MiB cap");
  }
  if (rc != CURLE_OK) {
    throw std::runtime_error("Flare multipart POST " + url +
                             " transport error: " + curl_easy_strerror(rc));
  }
  throw_if_http_error("POST", url, resp);
  return resp.body.empty() ? nlohmann::json::object() : nlohmann::json::parse(resp.body);
}

void FlareHttpClient::post_sse(const std::string& url, const nlohmann::json& payload,
                               const std::function<bool(const std::string& data_line)>& on_data,
                               const std::atomic<bool>* cancel) const {
  ensure_curl_init();
  CURL* curl = curl_easy_init();
  if (!curl) throw std::runtime_error("curl_easy_init failed");

  struct SseCtx {
    CURL* curl = nullptr;
    const std::function<bool(const std::string&)>* on_data = nullptr;
    const std::atomic<bool>* cancel = nullptr;
    std::string line_buf;
    std::string err_body;
    long status = 0;
    bool stopped = false;
    bool non_2xx = false;
    std::exception_ptr cb_exc;
  };
  SseCtx ctx;
  ctx.curl = curl;
  ctx.on_data = &on_data;
  ctx.cancel = cancel;

  auto write_sse = [](char* ptr, std::size_t size, std::size_t nmemb, void* userdata) -> std::size_t {
    auto* c = static_cast<SseCtx*>(userdata);
    try {
      const std::size_t n = size * nmemb;
      if (c->cancel && c->cancel->load(std::memory_order_acquire)) {
        c->stopped = true;
        return 0;
      }
      if (c->status == 0) {
        curl_easy_getinfo(c->curl, CURLINFO_RESPONSE_CODE, &c->status);
        if (c->status < 200 || c->status >= 300) c->non_2xx = true;
      }
      if (c->non_2xx) {
        if (c->err_body.size() < 8192) c->err_body.append(ptr, n);
        return n;
      }
      c->line_buf.append(ptr, n);
      std::size_t pos = 0;
      while (true) {
        const std::size_t nl = c->line_buf.find('\n', pos);
        if (nl == std::string::npos) break;
        std::string line = c->line_buf.substr(pos, nl - pos);
        pos = nl + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("data:", 0) == 0) {
          std::string data = line.substr(5);
          if (!data.empty() && data.front() == ' ') data.erase(data.begin());
          if (data == "[DONE]") {
            c->stopped = true;
            return n;
          }
          if (c->on_data && *c->on_data) {
            if (!(*c->on_data)(data)) {
              c->stopped = true;
              return 0;
            }
          }
        }
      }
      if (pos > 0) c->line_buf.erase(0, pos);
      return n;
    } catch (...) {
      c->cb_exc = std::current_exception();
      c->stopped = true;
      return 0;
    }
  };

  const auto cfg = config();
  const std::string encoded = payload.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
  curl_slist* hdrs = build_common_headers(cfg, url, "application/json", "text/event-stream");

  curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl, CURLOPT_HTTPHEADER, hdrs);
  curl_easy_setopt(curl, CURLOPT_POST, 1L);
  curl_easy_setopt(curl, CURLOPT_POSTFIELDS, encoded.data());
  curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(encoded.size()));
  curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, cfg.connect_timeout_s);
  curl_easy_setopt(curl, CURLOPT_TIMEOUT, 0L);  // Streaming generation may run arbitrarily long
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, static_cast<curl_write_callback>(write_sse));
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, &ctx);
  if (cancel) {
    curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, cancel_xferinfo_cb);
    curl_easy_setopt(curl, CURLOPT_XFERINFODATA, const_cast<std::atomic<bool>*>(cancel));
  }

  const CURLcode rc = curl_easy_perform(curl);
  if (ctx.status == 0) curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &ctx.status);
  curl_slist_free_all(hdrs);
  curl_easy_cleanup(curl);

  if (ctx.cb_exc) std::rethrow_exception(ctx.cb_exc);
  if (ctx.non_2xx || (ctx.status != 0 && (ctx.status < 200 || ctx.status >= 300))) {
    HttpResponse err_resp;
    err_resp.status = ctx.status;
    err_resp.body = ctx.err_body;
    throw_if_http_error("POST", url, err_resp);
  }
  if (!ctx.stopped && !ctx.line_buf.empty()) {
    std::string line = ctx.line_buf;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.rfind("data:", 0) == 0) {
      std::string data = line.substr(5);
      if (!data.empty() && data.front() == ' ') data.erase(data.begin());
      if (data != "[DONE]" && on_data) (void)on_data(data);
    }
  }
  if (rc != CURLE_OK && !ctx.stopped) {
    if (cancel && cancel->load(std::memory_order_acquire)) return;
    throw std::runtime_error("Flare SSE POST " + url +
                             " transport error: " + curl_easy_strerror(rc));
  }
}

bool FlareHttpClient::get_framed_stream(
    const std::string& url,
    const std::function<bool(const uint8_t* payload, std::size_t len)>& on_frame,
    const std::atomic<bool>* stop_flag) const {
  ensure_curl_init();
  CURLM* multi = curl_multi_init();
  CURL* easy = curl_easy_init();
  if (!multi || !easy) {
    if (easy) curl_easy_cleanup(easy);
    if (multi) curl_multi_cleanup(multi);
    return false;
  }

  struct StreamCtx {
    CURL* easy = nullptr;
    const std::function<bool(const uint8_t*, std::size_t)>* on_frame = nullptr;
    const std::atomic<bool>* stop_flag = nullptr;
    std::vector<uint8_t> buf;
    long status = 0;
    bool got_ok_status = false;
    bool abort_stream = false;
    std::exception_ptr cb_exc;
  };
  StreamCtx ctx;
  ctx.easy = easy;
  ctx.on_frame = &on_frame;
  ctx.stop_flag = stop_flag;
  ctx.buf.reserve(131072);

  auto write_framed = [](char* ptr, std::size_t size, std::size_t nmemb,
                         void* userdata) -> std::size_t {
    auto* c = static_cast<StreamCtx*>(userdata);
    try {
      const std::size_t n = size * nmemb;
      if (c->stop_flag && c->stop_flag->load(std::memory_order_acquire)) {
        c->abort_stream = true;
        return 0;
      }
      if (c->status == 0) {
        curl_easy_getinfo(c->easy, CURLINFO_RESPONSE_CODE, &c->status);
        if (c->status >= 200 && c->status < 300) {
          c->got_ok_status = true;
        } else {
          c->abort_stream = true;
          return 0;
        }
      }
      const auto* raw = reinterpret_cast<const uint8_t*>(ptr);
      c->buf.insert(c->buf.end(), raw, raw + n);

      std::size_t off = 0;
      while (c->buf.size() - off >= 4) {
        const uint8_t* p = c->buf.data() + off;
        const uint32_t frame_len =
            static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
            (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
        if (frame_len == 0) {
          off += 4;
          continue;
        }
        if (frame_len > kMaxFramedStreamPacketBytes) {
          c->abort_stream = true;
          return 0;
        }
        if (c->buf.size() - off < 4ULL + static_cast<std::size_t>(frame_len)) break;
        const uint8_t* payload = p + 4;
        off += 4ULL + static_cast<std::size_t>(frame_len);
        if (c->on_frame && *c->on_frame) {
          if (!(*c->on_frame)(payload, frame_len)) {
            c->abort_stream = true;
            return 0;
          }
        }
      }
      if (off > 0) {
        c->buf.erase(c->buf.begin(), c->buf.begin() + static_cast<std::ptrdiff_t>(off));
      }
      return n;
    } catch (...) {
      c->cb_exc = std::current_exception();
      c->abort_stream = true;
      return 0;
    }
  };

  const auto cfg = config();
  curl_slist* hdrs = build_common_headers(cfg, url, {}, "application/octet-stream");
  curl_easy_setopt(easy, CURLOPT_URL, url.c_str());
  curl_easy_setopt(easy, CURLOPT_HTTPHEADER, hdrs);
  curl_easy_setopt(easy, CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(easy, CURLOPT_CONNECTTIMEOUT, std::min<long>(cfg.connect_timeout_s, 5L));
  curl_easy_setopt(easy, CURLOPT_TIMEOUT, 0L);
  curl_easy_setopt(easy, CURLOPT_WRITEFUNCTION, static_cast<curl_write_callback>(write_framed));
  curl_easy_setopt(easy, CURLOPT_WRITEDATA, &ctx);

  curl_multi_add_handle(multi, easy);
  int still_running = 1;
  while (still_running > 0) {
    if (stop_flag && stop_flag->load(std::memory_order_acquire)) break;
    if (ctx.abort_stream) break;
    const CURLMcode mc = curl_multi_perform(multi, &still_running);
    if (mc != CURLM_OK) break;
    if (still_running > 0) {
      if (stop_flag && stop_flag->load(std::memory_order_acquire)) break;
      (void)curl_multi_poll(multi, nullptr, 0, 40, nullptr);
    }
  }
  if (ctx.status == 0) curl_easy_getinfo(easy, CURLINFO_RESPONSE_CODE, &ctx.status);
  if (ctx.status >= 200 && ctx.status < 300) ctx.got_ok_status = true;

  curl_multi_remove_handle(multi, easy);
  curl_easy_cleanup(easy);
  curl_multi_cleanup(multi);
  curl_slist_free_all(hdrs);
  if (ctx.cb_exc) std::rethrow_exception(ctx.cb_exc);
  return ctx.got_ok_status;
}

}  // namespace autobrane::flare
