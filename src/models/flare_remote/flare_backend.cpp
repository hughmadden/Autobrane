#include "models/flare_remote/flare_backend.h"

#include "autobrane/decision_api.h"
#include "autobrane/lora.h"
#include "core/tap_stream.h"
#include "interp/jacobian_math.h"
#include "interp/rs_lens_pack.h"
#include "models/flare_remote/flare_http.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace autobrane {

namespace {

using json = nlohmann::json;

float bf16_bits_to_f32(std::uint16_t b) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(float));
  return out;
}

std::string trim_verbalization(std::string raw) {
  if (const auto p_nl = raw.find('\n'); p_nl != std::string::npos) raw.resize(p_nl);
  if (const auto p_ar = raw.find("->"); p_ar != std::string::npos && p_ar > 0) raw.resize(p_ar);
  auto is_trim = [](unsigned char ch) {
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '"' || ch == '\'' || ch == '`';
  };
  while (!raw.empty() && is_trim(static_cast<unsigned char>(raw.front()))) raw.erase(raw.begin());
  while (!raw.empty() && (is_trim(static_cast<unsigned char>(raw.back())) || raw.back() == '.')) {
    raw.pop_back();
  }
  return raw;
}

double logsumexp_vec(const std::vector<float>& vals) {
  if (vals.empty()) return -1e30;
  float mx = vals[0];
  for (float v : vals) mx = std::max(mx, v);
  double s = 0.0;
  for (float v : vals) s += std::exp(static_cast<double>(v - mx));
  return static_cast<double>(mx) + std::log(std::max(s, 1e-30));
}

bool is_valid_direction(const std::vector<float>& dir, int expected_h) noexcept {
  if (static_cast<int>(dir.size()) != expected_h || expected_h <= 0) return false;
  double n2 = 0.0;
  for (float v : dir) {
    if (!std::isfinite(v)) return false;
    n2 += static_cast<double>(v) * static_cast<double>(v);
  }
  return std::isfinite(n2) && std::sqrt(n2) > 1e-12;
}

std::vector<std::string> make_tap_labels(const std::vector<int>& layers, int n_layers) {
  std::vector<std::string> out;
  out.reserve(layers.size());
  for (int l : layers) {
    if (l == n_layers - 1) out.push_back("Final");
    else out.push_back("L" + std::to_string(l));
  }
  return out;
}

std::string sanitize_flare_adapter_name(const std::string& raw) {
  std::string out;
  out.reserve(std::min<std::size_t>(raw.size(), 128));
  for (unsigned char c : raw) {
    if (std::isalnum(c) || c == '.' || c == '_' || c == '-') {
      out.push_back(static_cast<char>(c));
    } else {
      out.push_back('_');
    }
    if (out.size() >= 120) break;
  }
  // Remove any ".." traversal sequences required by Flare's validate_adapter_name.
  while (true) {
    const auto pos = out.find("..");
    if (pos == std::string::npos) break;
    out.replace(pos, 2, "_");
  }
  if (out.empty() || out == "." || out == "..") out = "autobrane_lora";
  return out;
}

std::filesystem::path find_adapter_config_path(const std::filesystem::path& path) {
  std::error_code ec;
  if (path.empty()) return {};
  if (std::filesystem::is_directory(path, ec)) {
    const auto p = path / "adapter_config.json";
    if (std::filesystem::exists(p, ec)) return p;
  } else if (path.has_parent_path()) {
    const auto p = path.parent_path() / "adapter_config.json";
    if (std::filesystem::exists(p, ec)) return p;
  }
  return {};
}

// Non-blocking check whether a live AF_UNIX SOCK_DGRAM listener is bound at `socket_path`.
// Uses connect() on a temporary non-blocking datagram socket (0 bytes sent; returns false for
// absent paths or stale unattached socket files).
bool local_unix_tap_listener_active(const std::string& socket_path) noexcept {
  if (socket_path.empty() || socket_path.size() >= sizeof(sockaddr_un::sun_path)) return false;
  struct stat st{};
  if (::lstat(socket_path.c_str(), &st) != 0 || !S_ISSOCK(st.st_mode)) return false;
  const int fd = ::socket(AF_UNIX, SOCK_DGRAM, 0);
  if (fd < 0) return false;
  if (const int flags = ::fcntl(fd, F_GETFL, 0); flags >= 0) {
    (void)::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
  }
  (void)::fcntl(fd, F_SETFD, FD_CLOEXEC);
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::memcpy(addr.sun_path, socket_path.data(), socket_path.size() + 1);
  const bool ok =
      (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);
  ::close(fd);
  return ok;
}

flare::FlareHttpConfig resolve_http_config(const ProfileConfig& cfg) {
  flare::FlareHttpConfig hc;
  auto get_extra = [&](const char* k) -> std::string {
    auto it = cfg.extra.find(k);
    return (it != cfg.extra.end()) ? it->second : std::string();
  };

  std::string base_url = flare::normalize_base_url(get_extra("flare_url"));
  if (base_url.empty()) {
    if (const char* env_u = std::getenv("AUTOBRANE_FLARE_URL"); env_u && *env_u) {
      base_url = flare::normalize_base_url(env_u);
    }
    if (base_url.empty()) {
      base_url = "http://127.0.0.1:8000";
    }
  }
  std::string admin_url = flare::normalize_base_url(get_extra("flare_admin_url"));
  if (admin_url.empty()) {
    if (const char* env_a = std::getenv("AUTOBRANE_FLARE_ADMIN_URL"); env_a && *env_a) {
      admin_url = flare::normalize_base_url(env_a);
    }
    if (admin_url.empty()) {
      admin_url = base_url;
    }
  }

  std::string api_key = flare::normalize_bearer_token(get_extra("flare_api_key"));
  if (api_key.empty()) {
    std::string key_env = flare::normalize_bearer_token(get_extra("flare_api_key_env"));
    if (key_env.empty()) key_env = "FLARE_API_KEY";
    if (const char* env_k = std::getenv(key_env.c_str()); env_k && *env_k) {
      api_key = flare::normalize_bearer_token(env_k);
    }
  }

  std::string admin_api_key = flare::normalize_bearer_token(get_extra("flare_admin_api_key"));
  if (admin_api_key.empty()) {
    std::string admin_key_env = flare::normalize_bearer_token(get_extra("flare_admin_api_key_env"));
    if (admin_key_env.empty()) admin_key_env = "FLARE_ADMIN_API_KEY";
    if (const char* env_ak = std::getenv(admin_key_env.c_str()); env_ak && *env_ak) {
      admin_api_key = flare::normalize_bearer_token(env_ak);
    }
  }

  hc.base_url = std::move(base_url);
  hc.admin_url = std::move(admin_url);
  hc.api_key = std::move(api_key);
  hc.admin_api_key = std::move(admin_api_key);
  return hc;
}

class FlareBackend final : public ModelBackend, public LoraExtension {
 public:
  explicit FlareBackend(const ProfileConfig& cfg)
      : profile_(cfg), http_(resolve_http_config(cfg)) {
    lora_status_.supported = true;
    lora_status_.live_scale_supported = true;
    lora_status_.mode = "runtime";
    lora_status_.dtype = "bf16";
    if (auto it = cfg.extra.find("flare_lora_slot"); it != cfg.extra.end() && !it->second.empty()) {
      try {
        configured_lora_slot_ = std::max(0, std::stoi(it->second));
      } catch (...) {
        configured_lora_slot_ = 0;
      }
    }
  }

  ~FlareBackend() override {
    try {
      unload();
    } catch (...) {
    }
  }

  // ── Lifecycle, Config & Telemetry ──────────────────────────────────────────────────────────

  bool uses_local_gpu() const noexcept override { return false; }

  ModelInfo info() const override {
    std::shared_lock<std::shared_mutex> llk(life_mu_);
    ModelInfo mi;
    mi.id = profile_.id.empty() ? "deepseek" : profile_.id;
    mi.family = profile_.family.empty() ? "flare_deepseek_v4" : profile_.family;
    mi.display_name = profile_.display_name.empty() ? "DeepSeek-V4.1" : profile_.display_name;
    mi.model_id = !remote_model_id_.empty()
                      ? remote_model_id_
                      : (profile_.model_id.empty() ? "deepseek-v4.1-flash" : profile_.model_id);
    mi.theme_hex = "#2563EB";
    mi.num_layers = num_layers_;
    mi.hidden_dim = hidden_dim_;
    mi.vocab_size = vocab_size_;
    mi.max_ctx = max_sequence_tokens_ > 0 ? max_sequence_tokens_
                                          : (profile_.max_ctx > 0 ? profile_.max_ctx : 1048576);
    mi.default_tap_layers = default_tap_layers_;
    mi.tap_labels = tap_labels_;
    mi.caps = kCapText | kCapThinking | kCapSteering | kCapAblation | kCapSelfIE | kCapLexotomy |
              kCapLogitLens | kCapJacobianLens | kCapLora;
    if (vision_enabled_) mi.caps |= kCapVision;
    if (speculative_enabled_) mi.caps |= kCapSpeculative;
    if (!profile_.rs_lens_path.empty()) mi.caps |= kCapRSLensPack;
    return mi;
  }

  BudgetReport plan_budget(const ProfileConfig& cfg, const HardwareInventory& hw) const override {
    BudgetReport rep;
    rep.fits = true;
    rep.primary_vram_required_bytes = 0;
    rep.sidecar_vram_required_bytes = 0;
    rep.host_ram_required_bytes = 0;
    rep.primary_vram_available_bytes = hw.usable_primary_vram();
    rep.host_ram_available_bytes = hw.usable_host_ram();
    const auto hc = resolve_http_config(cfg);
    rep.summary = "Remote Flare Observatory backend (" + hc.base_url +
                  "): 0 B local VRAM required; model weights reside on Flare server.";
    return rep;
  }

  void load(const ProfileConfig& cfg, const HardwareInventory& /*hw*/,
            ProgressCb progress = nullptr) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (loaded_.load(std::memory_order_acquire)) return;

    {
      std::unique_lock<std::shared_mutex> llk(life_mu_);
      state_str_ = "loading";
      last_error_.clear();
      profile_ = cfg;
      http_.set_config(resolve_http_config(cfg));
      {
        std::lock_guard<std::mutex> clk(ctrl_mu_);
        if (auto it = cfg.extra.find("flare_lora_slot");
            it != cfg.extra.end() && !it->second.empty()) {
          try {
            configured_lora_slot_ = std::max(0, std::stoi(it->second));
          } catch (...) {
            configured_lora_slot_ = 0;
          }
        }
      }
      vision_enabled_ = cfg.enable_vision;
      speculative_enabled_ = cfg.enable_spec;
    }

    try {
      if (progress) progress(0.15, "Probing Flare /admin/observatory/info");
      const auto hc = http_.config();
      const json info_j = http_.get_json(hc.admin_url + "/admin/observatory/info", 30);

      // Inference endpoint verification (/v1/models): collect all served aliases/IDs so raw
      // internal manifest model_id never shadows a locked --model-alias.
      std::vector<std::string> v1_models;
      try {
        const json models_j = http_.get_json(hc.base_url + "/v1/models", 15);
        if (models_j.contains("data") && models_j["data"].is_array()) {
          for (const auto& item : models_j["data"]) {
            if (item.is_object() && item.contains("id") && item["id"].is_string()) {
              const std::string id = item["id"].get<std::string>();
              if (!id.empty()) v1_models.push_back(id);
            }
          }
        }
      } catch (const std::exception& ex) {
        spdlog::warn("[flare_remote] /v1/models probe warning ({}): {}", hc.base_url, ex.what());
      }

      {
        std::unique_lock<std::shared_mutex> llk(life_mu_);
        ingest_info_json_locked(info_j, v1_models);
      }

      if (progress) progress(0.45, "Loading optional R/S-Lens pack and special token IDs");
      if (!cfg.rs_lens_path.empty() && std::filesystem::exists(cfg.rs_lens_path)) {
        rs_lens_pack_.load(cfg.rs_lens_path, num_layers_, hidden_dim_);
      }

      // Cache special chat/SelfIE tokens once on load (best-effort if /tokenize is available).
      prime_special_tokens_locked();

      if (progress) progress(0.65, "Synchronizing overlays (steering, lexotomy, LoRA)");
      push_combined_steering_locked(/*ignore_if_empty=*/true);
      push_lexotomy_locked(/*ignore_if_empty=*/true);

      if (!cfg.lora_path.empty()) {
        LoraLoadSpec spec;
        spec.path = cfg.lora_path;
        spec.scale = cfg.lora_scale;
        spec.mode = LoraMode::Runtime;
        spec.dtype = LoraStorageDtype::BF16;
        set_lora_locked(spec);
      }

      start_tap_relay_thread();
      {
        std::unique_lock<std::shared_mutex> llk(life_mu_);
        loaded_.store(true, std::memory_order_release);
        state_str_ = "loaded";
      }

      // Attach demand callback if TapStreamer was registered before load().
      attach_tap_demand_callback();

      if (progress) progress(1.0, "Flare backend ready");
      spdlog::info("[flare_remote] Connected to {} (admin={}, model={}, L={}, H={}, V={}, obs={})",
                   hc.base_url, hc.admin_url, remote_model_id_, num_layers_, hidden_dim_,
                   vocab_size_, observatory_enabled_);
    } catch (const std::exception& ex) {
      {
        std::unique_lock<std::shared_mutex> llk(life_mu_);
        state_str_ = "error";
        last_error_ = ex.what();
        loaded_.store(false, std::memory_order_release);
      }
      stop_tap_relay_thread();
      throw;
    }
  }

  void unload() override {
    detach_tap_demand_callback();
    stop_tap_relay_thread();

    std::lock_guard<std::mutex> lk(mu_);
    std::unique_lock<std::shared_mutex> llk(life_mu_);
    rs_lens_pack_.unload();
    {
      std::lock_guard<std::mutex> tk(tok_cache_mu_);
      token_text_cache_.clear();
    }
    special_tokens_primed_ = false;
    selfie_prompt_primed_ = false;
    has_last_generation_ = false;
    last_history_tokenized_ = false;
    last_prompt_ = Prompt{};
    last_full_reasoning_.clear();
    last_full_text_.clear();
    last_prompt_ids_.clear();
    last_gen_ids_.clear();
    {
      std::lock_guard<std::mutex> tlk(tel_mu_);
      has_remote_tel_cache_ = false;
      cached_remote_active_reqs_ = 0;
      cached_remote_kv_used_ = 0;
      cached_remote_kv_max_ = 0;
      cached_remote_lora_vram_ = 0;
      cached_remote_lora_present_ = false;
      cached_remote_lora_name_.clear();
      cached_remote_lora_scale_ = 0.0f;
    }
    loaded_.store(false, std::memory_order_release);
    state_str_ = "unloaded";
  }

  bool is_loaded() const override { return loaded_.load(std::memory_order_acquire); }

  TelemetrySnapshot telemetry() const override {
    TelemetrySnapshot snap;
    {
      std::shared_lock<std::shared_mutex> llk(life_mu_);
      snap.loaded = loaded_.load(std::memory_order_acquire);
      snap.state = state_str_;
      snap.last_error = last_error_;
      snap.kv_used_tokens = kv_used_tokens_;
      snap.kv_max_tokens = kv_max_tokens_;
      snap.active_requests = active_reqs_.load(std::memory_order_relaxed);
    }
    snap.busy = snap.active_requests > 0;
    snap.primary_vram_used_bytes = 0;
    snap.sidecar_vram_used_bytes = 0;
    snap.host_ram_used_bytes = 0;
    snap.last_prefill_tps = last_prefill_tps_.load(std::memory_order_relaxed);
    snap.last_decode_tps = last_decode_tps_.load(std::memory_order_relaxed);

    int target_lora_slot = 0;
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      target_lora_slot = configured_lora_slot_;
      snap.active_steering_count = count_active_steering_locked();
      snap.active_sculpt_lock_count = static_cast<int>(sculpt_locks_.size());
      snap.lora_loaded = lora_status_.loaded;
      snap.lora_scale = lora_status_.scale;
      snap.lora_name = lora_status_.name;
      snap.lora_mode = lora_status_.mode;
      snap.lora_vram_bytes = lora_status_.vram_bytes;
    }

    // Cached non-blocking refresh from Flare /admin/observatory/info (2 s TTL, 1.5 s timeout,
    // skipped while busy so /status polling never blocks behind active generations).
    if (snap.loaded) {
      constexpr auto kTelCacheTtl = std::chrono::seconds(2);
      const auto now = std::chrono::steady_clock::now();
      bool need_refresh = false;
      {
        std::lock_guard<std::mutex> tlk(tel_mu_);
        if (!snap.busy && (!has_remote_tel_cache_ || (now - last_remote_tel_at_) >= kTelCacheTtl)) {
          need_refresh = true;
        }
      }
      if (need_refresh) {
        try {
          const auto hc = http_.config();
          const json info_j = http_.get_json_ms(hc.admin_url + "/admin/observatory/info", 1500);
          std::lock_guard<std::mutex> tlk(tel_mu_);
          cached_remote_active_reqs_ = info_j.value("active_requests", 0);
          cached_remote_kv_used_ = info_j.value("kv_used_tokens", snap.kv_used_tokens);
          cached_remote_kv_max_ = info_j.value("kv_max_tokens", snap.kv_max_tokens);
          cached_remote_lora_vram_ = 0;
          cached_remote_lora_present_ = false;
          cached_remote_lora_name_.clear();
          cached_remote_lora_scale_ = 0.0f;
          if (info_j.contains("overlays") && info_j["overlays"].is_object() &&
              info_j["overlays"].contains("loras") && info_j["overlays"]["loras"].is_object()) {
            const auto& lj = info_j["overlays"]["loras"];
            if (lj.contains("vram_bytes") && lj["vram_bytes"].is_number_unsigned()) {
              cached_remote_lora_vram_ = lj["vram_bytes"].get<std::size_t>();
            }
            if (lj.contains("loras") && lj["loras"].is_array()) {
              for (const auto& item : lj["loras"]) {
                if (item.value("slot", -1) == target_lora_slot) {
                  cached_remote_lora_present_ = true;
                  cached_remote_lora_name_ = item.value("name", "");
                  cached_remote_lora_scale_ = item.value("scale", 1.0f);
                  const auto item_vb = item.value("active_tensor_bytes", std::size_t{0});
                  if (item_vb > 0) cached_remote_lora_vram_ = item_vb;
                  break;
                }
              }
            }
          }
          last_remote_tel_at_ = std::chrono::steady_clock::now();
          has_remote_tel_cache_ = true;
        } catch (...) {
          std::lock_guard<std::mutex> tlk(tel_mu_);
          last_remote_tel_at_ = std::chrono::steady_clock::now();
        }
      }

      std::lock_guard<std::mutex> tlk(tel_mu_);
      if (has_remote_tel_cache_) {
        snap.active_requests = std::max(snap.active_requests, cached_remote_active_reqs_);
        snap.kv_used_tokens = cached_remote_kv_used_;
        snap.kv_max_tokens = cached_remote_kv_max_;
        if (snap.lora_loaded && snap.lora_vram_bytes == 0 && cached_remote_lora_vram_ > 0) {
          snap.lora_vram_bytes = cached_remote_lora_vram_;
        } else if (!snap.lora_loaded && cached_remote_lora_present_) {
          snap.lora_loaded = true;
          snap.lora_name = cached_remote_lora_name_;
          snap.lora_scale = cached_remote_lora_scale_;
          snap.lora_mode = "runtime";
          snap.lora_vram_bytes = cached_remote_lora_vram_;
        }
      }
    }
    return snap;
  }

  // ── Generation, Tokenization & Chat Rendering ──────────────────────────────────────────────

  GenerateStats generate(const Prompt& prompt, const GenerateParams& params,
                         const TokenCallback& on_tokens, std::atomic<bool>& cancel) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);

    // Activate local AF_UNIX tap relay only if a local consumer is actually bound.
    struct LocalTapDemandGuard {
      FlareBackend* self = nullptr;
      bool armed = false;
      ~LocalTapDemandGuard() {
        if (armed && self) self->adjust_local_gen_demand(-1);
      }
    } local_tap_guard;
    if (params.stream_taps && tap_enabled_) {
      TapStreamer* ts = nullptr;
      {
        std::lock_guard<std::mutex> tlk(tap_mu_);
        ts = tap_streamer_;
      }
      if (ts && local_unix_tap_listener_active(ts->socket_path())) {
        adjust_local_gen_demand(+1);
        local_tap_guard.self = this;
        local_tap_guard.armed = true;
      }
    }

    const auto hc = http_.config();
    const bool use_chat = !prompt.messages_json.empty();
    const std::string endpoint =
        hc.base_url + (use_chat ? "/v1/chat/completions" : "/v1/completions");

    int lora_slot = -1;
    float lora_scale = 0.0f;
    std::string lora_alias;
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      lora_slot = active_lora_slot_;
      lora_scale = active_lora_scale_;
      lora_alias = active_lora_alias_;
    }
    const bool lora_active = (lora_slot >= 0 && std::fabs(lora_scale) > 1e-6f);
    const std::string model_for_req =
        (lora_active && !lora_alias.empty()) ? lora_alias : effective_base_model_id_locked();

    json req = {
        {"model", model_for_req},
        {"stream", true},
        {"stream_options", {{"include_usage", true}}},
        {"max_tokens", std::max(1, params.max_new_tokens)},
        {"temperature", params.sampling.temperature},
        {"top_p", params.sampling.top_p},
    };
    if (params.sampling.top_k > 0) req["top_k"] = params.sampling.top_k;
    if (std::fabs(params.sampling.repetition_penalty - 1.0f) > 1e-5f) {
      req["repetition_penalty"] = params.sampling.repetition_penalty;
    }
    if (std::fabs(params.sampling.presence_penalty) > 1e-5f) {
      req["presence_penalty"] = params.sampling.presence_penalty;
    }
    if (std::fabs(params.sampling.frequency_penalty) > 1e-5f) {
      req["frequency_penalty"] = params.sampling.frequency_penalty;
    }
    if (params.sampling.seed.has_value()) {
      req["seed"] = *params.sampling.seed;
    }
    if (!params.stop_strings.empty()) {
      req["stop"] = params.stop_strings;
    }

    if (use_chat) {
      req["messages"] = json::parse(prompt.messages_json);
      if (!prompt.tools_json.empty()) {
        const json tools = json::parse(prompt.tools_json);
        if (tools.is_array() && !tools.empty()) req["tools"] = tools;
      }
      json ctk = json::object();
      if (params.think_budget == 0) {
        ctk["enable_thinking"] = false;
      } else if (prompt.enable_thinking.has_value()) {
        ctk["enable_thinking"] = *prompt.enable_thinking;
      }
      if (!ctk.empty()) req["chat_template_kwargs"] = std::move(ctk);
      if (prompt.reasoning_effort.has_value() && !prompt.reasoning_effort->empty()) {
        req["reasoning_effort"] = *prompt.reasoning_effort;
      }
      if (params.think_budget > 0 && params.think_budget < 1000000 &&
          (!prompt.enable_thinking.has_value() || *prompt.enable_thinking)) {
        req["thinking_token_budget"] = params.think_budget;
      }
    } else if (!prompt.token_ids.empty()) {
      req["prompt"] = prompt.token_ids;
    } else {
      req["prompt"] = prompt.raw_text;
    }

    // Only pass raw core_parameters when no dynamic LoRA alias is bound (locked aliases forbid
    // caller-supplied core_parameters; PATCH /admin/loras/{name} already updated the alias scale).
    if (lora_active && lora_alias.empty()) {
      req["core_parameters"] = {
          {"lora_slot", lora_slot},
          {"lora_scale", lora_scale},
      };
    }

    GenerateStats stats;
    const auto t0 = std::chrono::steady_clock::now();
    auto t_first = t0;
    bool saw_first = false;
    int delta_chunks = 0;

    http_.post_sse(
        endpoint, req,
        [&](const std::string& data) -> bool {
          if (cancel.load(std::memory_order_acquire)) return false;
          if (data.empty()) return true;
          json chunk;
          try {
            chunk = json::parse(data);
          } catch (...) {
            return true;
          }

          if (chunk.contains("usage") && chunk["usage"].is_object()) {
            const auto& u = chunk["usage"];
            if (u.contains("prompt_tokens") && u["prompt_tokens"].is_number_integer()) {
              stats.prompt_tokens = u["prompt_tokens"].get<int>();
            }
            if (u.contains("completion_tokens") && u["completion_tokens"].is_number_integer()) {
              stats.generated_tokens = u["completion_tokens"].get<int>();
            }
            if (u.contains("prompt_tokens_details") && u["prompt_tokens_details"].is_object() &&
                u["prompt_tokens_details"].contains("cached_tokens") &&
                u["prompt_tokens_details"]["cached_tokens"].is_number_integer()) {
              stats.reused_tokens = u["prompt_tokens_details"]["cached_tokens"].get<int>();
            }
          }

          if (!chunk.contains("choices") || !chunk["choices"].is_array() ||
              chunk["choices"].empty()) {
            return true;
          }
          const auto& c0 = chunk["choices"][0];
          if (c0.contains("finish_reason") && c0["finish_reason"].is_string()) {
            stats.finish_reason = c0["finish_reason"].get<std::string>();
          }

          std::string reasoning_piece;
          std::string content_piece;
          if (c0.contains("delta") && c0["delta"].is_object()) {
            const auto& d = c0["delta"];
            if (d.contains("reasoning_content") && d["reasoning_content"].is_string()) {
              reasoning_piece = d["reasoning_content"].get<std::string>();
            } else if (d.contains("reasoning") && d["reasoning"].is_string()) {
              reasoning_piece = d["reasoning"].get<std::string>();
            }
            if (d.contains("content") && d["content"].is_string()) {
              content_piece = d["content"].get<std::string>();
            }
          } else if (c0.contains("text") && c0["text"].is_string()) {
            content_piece = c0["text"].get<std::string>();
          }

          if (!reasoning_piece.empty()) {
            if (!saw_first) {
              t_first = std::chrono::steady_clock::now();
              saw_first = true;
            }
            ++delta_chunks;
            stats.full_reasoning += reasoning_piece;
            if (on_tokens) {
              TokenDelta td;
              td.reasoning_text = reasoning_piece;
              td.is_thinking = true;
              if (!on_tokens(td)) return false;
            }
          }
          if (!content_piece.empty()) {
            if (!saw_first) {
              t_first = std::chrono::steady_clock::now();
              saw_first = true;
            }
            ++delta_chunks;
            stats.full_text += content_piece;
            if (on_tokens) {
              TokenDelta td;
              td.text = content_piece;
              td.is_thinking = false;
              if (!on_tokens(td)) return false;
            }
          }
          return true;
        },
        &cancel);

    const auto t_end = std::chrono::steady_clock::now();
    if (saw_first) {
      stats.prefill_seconds = std::chrono::duration<double>(t_first - t0).count();
      stats.decode_seconds = std::chrono::duration<double>(t_end - t_first).count();
    } else {
      stats.prefill_seconds = std::chrono::duration<double>(t_end - t0).count();
      stats.decode_seconds = 0.0;
    }
    if (stats.generated_tokens == 0 && delta_chunks > 0) {
      stats.generated_tokens = delta_chunks;
    }
    if (cancel.load(std::memory_order_acquire)) {
      stats.finish_reason = "cancelled";
    }
    if (stats.prefill_tps() > 0.0) {
      last_prefill_tps_.store(stats.prefill_tps(), std::memory_order_relaxed);
    }
    if (stats.decode_tps() > 0.0) {
      last_decode_tps_.store(stats.decode_tps(), std::memory_order_relaxed);
    }

    // Store raw prompt & generated text cheaply; branch_steer() tokenizes lazily on demand
    // so normal generate() incurs zero extra /render_chat or /tokenize roundtrips.
    has_last_generation_ = true;
    last_history_tokenized_ = false;
    last_prompt_ = prompt;
    last_full_reasoning_ = stats.full_reasoning;
    last_full_text_ = stats.full_text;
    last_sampling_ = params.sampling;
    last_prompt_ids_.clear();
    last_gen_ids_.clear();
    if (stats.prompt_tokens == 0 && !prompt.token_ids.empty()) {
      stats.prompt_tokens = static_cast<int>(prompt.token_ids.size());
    }
    return stats;
  }

  std::vector<int32_t> encode_plain_text(const std::string& text) const override {
    std::shared_lock<std::shared_mutex> llk(life_mu_);
    ensure_loaded_locked();
    return tokenize_remote_locked(text, /*add_bos=*/false, /*parse_special=*/false);
  }

  std::string decode_token_text(int32_t token_id) const override {
    if (token_id < 0) return {};
    {
      std::lock_guard<std::mutex> tk(tok_cache_mu_);
      auto it = token_text_cache_.find(token_id);
      if (it != token_text_cache_.end()) return it->second;
    }
    std::shared_lock<std::shared_mutex> llk(life_mu_);
    if (!loaded_.load(std::memory_order_acquire)) return {};
    const auto hc = http_.config();
    const json resp = http_.post_json(
        hc.admin_url + "/admin/observatory/detokenize",
        json{{"token_ids", json::array({token_id})}, {"skip_special", false}, {"per_token", true}},
        30);
    std::string piece;
    if (resp.contains("pieces") && resp["pieces"].is_array() && !resp["pieces"].empty() &&
        resp["pieces"][0].is_string()) {
      piece = resp["pieces"][0].get<std::string>();
    } else if (resp.contains("text") && resp["text"].is_string()) {
      piece = resp["text"].get<std::string>();
    }
    cache_token_piece(token_id, piece);
    return piece;
  }

  // ── Calibrated Decisions & NLL (Zero-Output-Token) ─────────────────────────────────────────

  DecisionBatchRes score_decision_batch(const DecisionBatchReq& req,
                                        std::atomic<bool>& cancel) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);
    if (cancel.load(std::memory_order_acquire)) {
      DecisionBatchRes r;
      r.cancelled = true;
      return r;
    }

    prime_special_tokens_locked();

    auto append_plain = [&](std::vector<int32_t>& dst, const std::string& s) {
      if (s.empty()) return;
      const auto t = tokenize_remote_locked(s, /*add_bos=*/false, /*parse_special=*/false);
      dst.insert(dst.end(), t.begin(), t.end());
    };

    std::vector<int32_t> prefix_ids;
    if (!req.null_mode && !req.messages_json.empty()) {
      const json rj = render_chat_remote_locked(req.messages_json, "", std::optional<bool>(false),
                                                std::nullopt, true);
      prefix_ids = rj.at("token_ids").get<std::vector<int32_t>>();
      prefix_ids.insert(prefix_ids.end(), user_tag_ids_.begin(), user_tag_ids_.end());
    } else {
      if (bos_id_ >= 0) prefix_ids.push_back(bos_id_);
      if (!req.system_prompt.empty()) append_plain(prefix_ids, req.system_prompt);
      prefix_ids.insert(prefix_ids.end(), user_tag_ids_.begin(), user_tag_ids_.end());
      append_plain(prefix_ids, std::string("Context:\n") +
                                   (req.null_mode ? std::string(decision_api::kNullContextPlaceholder)
                                                  : req.input_text) +
                                   "\n\n");
    }

    json questions_json = json::array();
    std::vector<int> suffix_lens;
    suffix_lens.reserve(req.questions.size());
    for (const auto& q : req.questions) {
      std::vector<int32_t> suffix_ids;
      append_plain(suffix_ids, q.suffix_text);
      suffix_ids.insert(suffix_ids.end(), assistant_tag_ids_.begin(), assistant_tag_ids_.end());
      if (req.enable_thinking) {
        if (think_start_id_ >= 0) suffix_ids.push_back(think_start_id_);
        suffix_ids.insert(suffix_ids.end(), newline_ids_.begin(), newline_ids_.end());
      } else {
        if (think_end_id_ >= 0) suffix_ids.push_back(think_end_id_);
      }
      if (!req.answer_prefix.empty()) append_plain(suffix_ids, req.answer_prefix);
      suffix_lens.push_back(static_cast<int>(suffix_ids.size()));

      questions_json.push_back({
          {"suffix_ids", std::move(suffix_ids)},
          {"option_token_ids", q.option_token_ids},
      });
    }

    json payload = {
        {"prefix_ids", prefix_ids},
        {"questions", std::move(questions_json)},
        {"reuse_prefix", req.reuse_prefix},
    };
    append_active_lora_obs_params(payload);

    const auto hc = http_.config();
    const json resp =
        http_.post_json(hc.admin_url + "/admin/observatory/decisions", payload, 300, &cancel);

    DecisionBatchRes out;
    out.prefix_tokens = resp.value("prefix_tokens", static_cast<int>(prefix_ids.size()));
    out.reused_prefix_tokens = resp.value("reused_prefix_tokens", 0);
    out.questions_ms = resp.value("questions_ms", 0.0);
    if (resp.contains("questions") && resp["questions"].is_array()) {
      const auto& qarr = resp["questions"];
      out.questions.reserve(qarr.size());
      for (std::size_t i = 0; i < qarr.size(); ++i) {
        DecisionBatchItemResult item;
        item.option_logits = qarr[i].at("option_logits").get<std::vector<float>>();
        item.full_logsumexp = qarr[i].value("full_logsumexp", 0.0f);
        item.suffix_tokens =
            qarr[i].value("suffix_tokens", i < suffix_lens.size() ? suffix_lens[i] : 0);
        out.questions.push_back(std::move(item));
      }
    }
    return out;
  }

  DecisionResult eval_decisions(const DecisionRequest& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);

    std::vector<int32_t> prefix_ids = tokenize_prompt_locked(req.prompt);
    if (prefix_ids.empty() && bos_id_ >= 0) prefix_ids.push_back(bos_id_);

    std::vector<std::vector<int32_t>> opt_ids;
    opt_ids.reserve(req.choices.size());
    for (const auto& ch : req.choices) {
      if (!ch.token_ids.empty()) {
        opt_ids.push_back(ch.token_ids);
      } else {
        auto ids = tokenize_remote_locked(ch.label, false, false);
        std::vector<int32_t> variants;
        if (!ids.empty()) variants.push_back(ids.front());
        if (!ch.label.empty() && ch.label.front() != ' ') {
          auto sp = tokenize_remote_locked(" " + ch.label, false, false);
          if (!sp.empty() && (variants.empty() || sp.front() != variants.front())) {
            variants.push_back(sp.front());
          }
        }
        if (variants.empty()) variants.push_back(0);
        opt_ids.push_back(std::move(variants));
      }
    }

    DecisionResult res;
    if (opt_ids.empty()) return res;

    json payload = {
        {"prefix_ids", prefix_ids},
        {"questions", json::array({{{"suffix_ids", json::array()}, {"option_token_ids", opt_ids}}})},
        {"reuse_prefix", true},
    };
    append_active_lora_obs_params(payload);

    const auto hc = http_.config();
    const json resp = http_.post_json(hc.admin_url + "/admin/observatory/decisions", payload, 120);
    if (!resp.contains("questions") || !resp["questions"].is_array() ||
        resp["questions"].empty()) {
      return res;
    }

    const auto& q0 = resp["questions"][0];
    const auto opt_logits = q0.at("option_logits").get<std::vector<float>>();
    const float full_lse = q0.value("full_logsumexp", 0.0f);
    const std::size_t n = opt_logits.size();
    res.logprobs.resize(n);
    res.probs.resize(n);
    const double lse = logsumexp_vec(opt_logits);
    double best_lp = -1e30;
    double ent = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const double lp = static_cast<double>(opt_logits[i]) - lse;
      const double p = std::exp(lp);
      res.logprobs[i] = static_cast<double>(opt_logits[i] - full_lse);
      res.probs[i] = p;
      if (lp > best_lp) {
        best_lp = lp;
        res.best_index = static_cast<int>(i);
      }
      if (p > 1e-12) ent -= p * std::log(p);
    }
    res.entropy = req.return_entropy ? ent : 0.0;
    return res;
  }

  double eval_nll(std::span<const int32_t> tokens) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);
    std::vector<int32_t> ids(tokens.begin(), tokens.end());
    json payload = {
        {"token_ids", std::move(ids)},
        {"start_pos", 1},
    };
    append_active_lora_obs_params(payload);
    const auto hc = http_.config();
    const json resp = http_.post_json(hc.admin_url + "/admin/observatory/nll", payload, 180);
    return resp.at("nll").get<double>();
  }

  // ── Mechanistic Interpretability (Tiers 1, 2 & 3) ──────────────────────────────────────────

  ResidualBatch extract_residuals(const ResidualExtractReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);

    const int L = num_layers_;
    const int H = hidden_dim_;
    std::vector<int> layers = req.layers.empty() ? default_tap_layers_ : req.layers;
    for (int& l : layers) l = std::clamp(l, 0, L - 1);

    std::string pool = req.pool;
    if (pool.empty() || (pool != "mean" && pool != "mean_no_bos" && pool != "last" &&
                         pool != "all_tokens")) {
      pool = "mean_no_bos";
    }
    const std::string readout = (req.readout == "layer_mix") ? "layer_mix" : "final";
    const bool all_tokens = (pool == "all_tokens");

    ResidualBatch batch;
    batch.num_layers = static_cast<int>(layers.size());
    batch.hidden_dim = H;
    batch.layer_indices = layers;
    batch.layer_labels = make_tap_labels(layers, L);

    const std::size_t total_p = req.prompts.size();
    if (total_p == 0) return batch;

    const std::size_t chunk_sz = all_tokens ? 1 : 16;
    const auto hc = http_.config();

    for (std::size_t start = 0; start < total_p; start += chunk_sz) {
      if (req.cancel && req.cancel->load(std::memory_order_acquire)) {
        throw std::runtime_error("Extraction cancelled");
      }
      const std::size_t end = std::min(total_p, start + chunk_sz);
      const std::size_t n_chunk = end - start;

      std::vector<std::string> chunk_prompts(
          req.prompts.begin() + static_cast<std::ptrdiff_t>(start),
          req.prompts.begin() + static_cast<std::ptrdiff_t>(end));
      json payload = {
          {"prompts", std::move(chunk_prompts)},
          {"layers", layers},
          {"pool", pool},
          {"readout", readout},
          {"pos_start", 0},
          {"suppress_steering", false},
      };
      append_active_lora_obs_params(payload);

      const auto raw = http_.post_json_raw(hc.admin_url + "/admin/observatory/extract", payload,
                                           600, req.cancel);
      const auto fb = flare::parse_framed_binary(raw.body);
      const int resp_h = fb.header.value("hidden_dim", H);
      if (resp_h != H) {
        throw std::runtime_error("Flare extract hidden_dim mismatch: expected " +
                                 std::to_string(H) + ", got " + std::to_string(resp_h));
      }
      const auto token_counts = fb.header.at("token_counts").get<std::vector<int>>();
      const std::size_t f32_count = fb.header.at("f32_count").get<std::size_t>();
      if (fb.payload.size() < f32_count * sizeof(float)) {
        throw std::runtime_error("Flare extract binary payload truncated");
      }
      const auto* fptr = reinterpret_cast<const float*>(fb.payload.data());

      if (!all_tokens) {
        const std::size_t expected = n_chunk * layers.size() * static_cast<std::size_t>(H);
        if (f32_count < expected) {
          throw std::runtime_error("Flare pooled extract returned fewer floats than expected");
        }
        batch.data.insert(batch.data.end(), fptr, fptr + expected);
        for (int tc : token_counts) batch.item_token_counts.push_back(tc);
        batch.num_items += static_cast<int>(n_chunk);
      } else {
        // Flare emits token-major `[T, num_layers, hidden_dim]` directly (matching ResidualBatch).
        // Retain an explicit `"layout": "layer_major"` transpose fallback for backwards compatibility.
        const std::size_t K = layers.size();
        const bool layer_major =
            (fb.header.value("layout", std::string("token_major")) == "layer_major");
        std::size_t total_chunk_tokens = 0;
        for (int tc : token_counts) {
          const int w = std::max(0, tc);
          batch.item_token_counts.push_back(w);
          total_chunk_tokens += static_cast<std::size_t>(w);
        }
        const std::size_t expected_floats =
            total_chunk_tokens * K * static_cast<std::size_t>(H);
        if (f32_count < expected_floats) {
          throw std::runtime_error("Flare all_tokens extract payload out of bounds");
        }

        if (!layer_major) {
          batch.data.insert(batch.data.end(), fptr, fptr + expected_floats);
        } else {
          std::size_t f_off = 0;
          const std::size_t old_size = batch.data.size();
          batch.data.resize(old_size + expected_floats);
          float* dst_base = batch.data.data() + old_size;
          std::size_t tok_off = 0;
          for (int tc : token_counts) {
            const int win_len = std::max(0, tc);
            const std::size_t prompt_floats =
                K * static_cast<std::size_t>(win_len) * static_cast<std::size_t>(H);
            for (int t = 0; t < win_len; ++t) {
              for (std::size_t li = 0; li < K; ++li) {
                const float* src_row =
                    fptr + f_off +
                    (li * static_cast<std::size_t>(win_len) + static_cast<std::size_t>(t)) *
                        static_cast<std::size_t>(H);
                float* dst_row =
                    dst_base +
                    ((tok_off + static_cast<std::size_t>(t)) * K + li) *
                        static_cast<std::size_t>(H);
                std::memcpy(dst_row, src_row, static_cast<std::size_t>(H) * sizeof(float));
              }
            }
            f_off += prompt_floats;
            tok_off += static_cast<std::size_t>(win_len);
          }
        }
        batch.num_items += static_cast<int>(total_chunk_tokens);

        std::vector<int32_t> hdr_tids;
        if (fb.header.contains("token_ids") && fb.header["token_ids"].is_array()) {
          hdr_tids = fb.header["token_ids"].get<std::vector<int32_t>>();
        } else {
          hdr_tids.assign(total_chunk_tokens, 0);
        }
        batch.token_ids.insert(batch.token_ids.end(), hdr_tids.begin(), hdr_tids.end());

        if (fb.header.contains("token_texts") && fb.header["token_texts"].is_array() &&
            fb.header["token_texts"].size() == hdr_tids.size()) {
          const auto hdr_texts = fb.header["token_texts"].get<std::vector<std::string>>();
          batch.token_texts.insert(batch.token_texts.end(), hdr_texts.begin(), hdr_texts.end());
          for (std::size_t i = 0; i < hdr_tids.size(); ++i) {
            cache_token_piece(hdr_tids[i], hdr_texts[i]);
          }
        } else {
          prefetch_token_texts_locked(hdr_tids);
          for (int32_t tid : hdr_tids) {
            batch.token_texts.push_back(decode_token_cached_locked(tid));
          }
        }
      }

      if (req.progress_cb) {
        req.progress_cb(static_cast<double>(end) / static_cast<double>(total_p),
                        "Prompts " + std::to_string(end) + "/" + std::to_string(total_p));
      }
    }
    return batch;
  }

  std::vector<float> project_residuals_to_logits(std::span<const float> vecs_f32,
                                                 int count) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);
    return project_residuals_to_logits_locked(vecs_f32, count);
  }

  PatchedForwardResult eval_patched_forward(const PatchedForwardReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);
    return eval_patched_forward_locked(req);
  }

  SelfIEResult decode_peak(const SelfIEReq& req) override {
    std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
    if (req.wait_lock) {
      lk.lock();
    } else if (!lk.try_lock()) {
      throw std::runtime_error("Flare backend is busy");
    }
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);

    if (static_cast<int>(req.residual.size()) != hidden_dim_) {
      throw std::invalid_argument("decode_peak: residual length mismatch (expected " +
                                  std::to_string(hidden_dim_) + ", got " +
                                  std::to_string(req.residual.size()) + ")");
    }
    prime_selfie_prompt_locked();

    const int inject_layer = (req.inject_layer >= 0)
                                 ? std::clamp(req.inject_layer, 0, num_layers_ - 1)
                                 : std::min(3, std::max(0, num_layers_ - 1));
    const int max_toks = std::clamp(req.max_tokens, 2, 24);

    std::set<int32_t> stop_set;
    for (int32_t eid : eos_ids_) {
      if (eid >= 0) stop_set.insert(eid);
    }
    if (selfie_nl_id_ >= 0) stop_set.insert(selfie_nl_id_);
    if (think_start_id_ >= 0) stop_set.insert(think_start_id_);
    std::vector<int32_t> stop_ids(stop_set.begin(), stop_set.end());

    json payload = {
        {"prefix_ids", selfie_prefix_ids_},
        {"placeholder_id", selfie_placeholder_id_},
        {"suffix_ids", selfie_suffix_ids_},
        {"residual", req.residual},
        {"inject_layer", inject_layer},
        {"max_tokens", max_toks},
        {"patch_scale", 1.4f},
        {"patch_blend", 1.0f},
        {"stop_ids", std::move(stop_ids)},
        {"suppress_steering", true},
    };
    append_active_lora_obs_params(payload);

    const auto hc = http_.config();
    const json resp =
        http_.post_json(hc.admin_url + "/admin/observatory/patchscope", payload, 120);

    SelfIEResult out;
    if (resp.contains("token_ids") && resp["token_ids"].is_array()) {
      out.token_ids = resp["token_ids"].get<std::vector<int32_t>>();
    }
    out.verbalization = trim_verbalization(resp.value("text", ""));
    out.latency_ms = resp.value("latency_ms", 0.0);
    return out;
  }

  void set_steering(const std::vector<SteeringSpec>& specs) override {
    std::lock_guard<std::mutex> lk(mu_);
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      steering_specs_ = specs;
    }
    if (loaded_.load(std::memory_order_acquire)) {
      push_combined_steering_locked(/*ignore_if_empty=*/false);
    }
  }

  void set_sculpt_locks(const std::vector<SculptLockSpec>& locks) override {
    std::lock_guard<std::mutex> lk(mu_);
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      sculpt_locks_ = locks;
    }
    if (loaded_.load(std::memory_order_acquire)) {
      push_combined_steering_locked(/*ignore_if_empty=*/false);
    }
  }

  void set_lexotomy(const LexotomySpec& spec) override {
    std::lock_guard<std::mutex> lk(mu_);
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      lexotomy_ = spec;
    }
    if (loaded_.load(std::memory_order_acquire)) {
      push_lexotomy_locked(/*ignore_if_empty=*/false);
    }
  }

  BranchSteerResult branch_steer(const BranchSteerReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);

    if (!last_history_tokenized_) {
      if (!has_last_generation_) {
        throw std::runtime_error("branch_steer: no previous generation recorded yet");
      }
      last_prompt_ids_ = tokenize_prompt_locked(last_prompt_);
      last_gen_ids_.clear();
      if (!last_full_reasoning_.empty()) {
        if (think_start_id_ >= 0) last_gen_ids_.push_back(think_start_id_);
        const auto r_ids = tokenize_remote_locked(last_full_reasoning_, false, false);
        last_gen_ids_.insert(last_gen_ids_.end(), r_ids.begin(), r_ids.end());
        if (think_end_id_ >= 0) last_gen_ids_.push_back(think_end_id_);
      }
      if (!last_full_text_.empty()) {
        const auto t_ids = tokenize_remote_locked(last_full_text_, false, false);
        last_gen_ids_.insert(last_gen_ids_.end(), t_ids.begin(), t_ids.end());
      }
      last_history_tokenized_ = true;
    }

    if (last_prompt_ids_.empty()) {
      throw std::runtime_error("branch_steer: no previous generation recorded yet");
    }

    std::vector<int32_t> full_ids = last_prompt_ids_;
    full_ids.insert(full_ids.end(), last_gen_ids_.begin(), last_gen_ids_.end());
    const int total_n = static_cast<int>(full_ids.size());
    const int p_len = static_cast<int>(last_prompt_ids_.size());
    const int keep_len = std::clamp(req.branch_pos > 0 ? req.branch_pos : total_n, 1, total_n);
    std::vector<int32_t> branch_prefix(full_ids.begin(), full_ids.begin() + keep_len);

    json pins_json = json::array();
    for (const auto& pin : req.pins) {
      if (!is_valid_direction(pin.direction, hidden_dim_) || !std::isfinite(pin.strength) ||
          std::fabs(pin.strength) <= 1e-7f) {
        continue;
      }
      const int l0 = std::clamp(pin.layer_start, 0, num_layers_ - 1);
      const int l1 =
          (pin.layer_end < 0) ? (num_layers_ - 1) : std::clamp(pin.layer_end, l0, num_layers_ - 1);
      const float span_scale = 1.0f / std::sqrt(static_cast<float>(std::max(1, l1 - l0 + 1)));
      if (pin.directional_ablate) {
        const float beta = std::clamp(std::abs(pin.strength), 0.0f, 1.5f);
        pins_json.push_back({
            {"kind", "ablate"},
            {"direction", pin.direction},
            {"layer_start", l0},
            {"layer_end", l1},
            {"stream_mask", 15},
            {"positive_only", true},
            {"betas", json::array({beta, beta, beta, beta})},
        });
        pins_json.push_back({
            {"kind", "additive"},
            {"mode", "rms_matched"},
            {"layer_start", l0},
            {"layer_end", l1},
            {"streams", json::array({pin.direction, pin.direction, pin.direction, pin.direction})},
            {"scale", -std::abs(pin.strength) * span_scale},
        });
      } else {
        pins_json.push_back({
            {"kind", "additive"},
            {"mode", "rms_matched"},
            {"layer_start", l0},
            {"layer_end", l1},
            {"streams", json::array({pin.direction, pin.direction, pin.direction, pin.direction})},
            {"scale", pin.strength * span_scale},
        });
      }
    }

    const std::string mode = (req.mode == "impulse") ? "impulse" : "sustained";
    const int max_ctx = max_sequence_tokens_ > 0 ? max_sequence_tokens_ : 65536;
    const int max_new = std::clamp(req.max_tokens, 1, std::max(1, max_ctx - keep_len - 1));

    json payload = {
        {"prefix_ids", branch_prefix},
        {"pins", std::move(pins_json)},
        {"mode", mode},
        {"max_tokens", max_new},
        {"temperature", last_sampling_.temperature},
        {"top_p", last_sampling_.top_p},
        {"capture_taps", tap_enabled_},
    };
    if (last_sampling_.top_k > 0) payload["top_k"] = last_sampling_.top_k;
    if (last_sampling_.seed.has_value()) payload["seed"] = *last_sampling_.seed;
    append_active_lora_obs_params(payload);

    const auto hc = http_.config();
    const json resp =
        http_.post_json(hc.admin_url + "/admin/observatory/branch_steer", payload, 300);

    BranchSteerResult res;
    res.branch_pos = resp.value("branch_pos", keep_len);
    if (resp.contains("token_ids") && resp["token_ids"].is_array()) {
      res.token_ids = resp["token_ids"].get<std::vector<int32_t>>();
    }
    res.text = resp.value("text", "");
    res.reasoning = resp.value("reasoning", "");
    res.num_taps = resp.value("num_taps", static_cast<int>(default_tap_layers_.size()));
    res.hidden_dim = resp.value("hidden_dim", hidden_dim_);

    if (resp.contains("taps_b64") && resp["taps_b64"].is_string()) {
      const std::string b64 = resp["taps_b64"].get<std::string>();
      if (!b64.empty()) {
        const auto raw = flare::base64_decode(b64);
        const std::size_t n_bf16 = raw.size() / 2;
        res.taps_flat.resize(n_bf16);
        for (std::size_t i = 0; i < n_bf16; ++i) {
          const uint16_t bits = static_cast<uint16_t>(raw[2 * i]) |
                                (static_cast<uint16_t>(raw[2 * i + 1]) << 8);
          res.taps_flat[i] = bf16_bits_to_f32(bits);
        }
      }
    }

    std::vector<int32_t> merged_gen;
    if (keep_len > p_len) {
      merged_gen.assign(full_ids.begin() + p_len, full_ids.begin() + keep_len);
    }
    merged_gen.insert(merged_gen.end(), res.token_ids.begin(), res.token_ids.end());
    last_gen_ids_ = std::move(merged_gen);
    return res;
  }

  LogitLensResult run_logit_lens(const LogitLensReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<int32_t> ids = tokenize_prompt_locked(req.prompt);
    if (ids.empty() && bos_id_ >= 0) ids.push_back(bos_id_);
    if (ids.empty()) ids.push_back(0);

    const int L = num_layers_;
    const int H = hidden_dim_;
    const int V = vocab_size_;
    const int T = static_cast<int>(ids.size());
    const int max_pos = std::clamp(req.max_positions, 1, T);
    const int pos_start = T - max_pos;

    std::vector<int> layers = req.layers;
    if (layers.empty()) {
      const int stride = (L > 20) ? 2 : 1;
      for (int l = 0; l < L; l += stride) layers.push_back(l);
      if (layers.empty() || layers.back() != L - 1) layers.push_back(L - 1);
    } else {
      for (int& l : layers) l = std::clamp(l, 0, L - 1);
      std::sort(layers.begin(), layers.end());
      layers.erase(std::unique(layers.begin(), layers.end()), layers.end());
    }

    // Ensure final layer (L - 1) is extracted so KL divergence to final layer is exact.
    std::vector<int> ext_layers = layers;
    int final_ext_idx = -1;
    for (std::size_t i = 0; i < ext_layers.size(); ++i) {
      if (ext_layers[i] == L - 1) final_ext_idx = static_cast<int>(i);
    }
    if (final_ext_idx < 0) {
      final_ext_idx = static_cast<int>(ext_layers.size());
      ext_layers.push_back(L - 1);
    }

    json ext_payload = {
        {"token_id_lists", json::array({ids})},
        {"layers", ext_layers},
        {"pool", "all_tokens"},
        {"readout", "final"},
        {"pos_start", pos_start},
        {"suppress_steering", false},
    };
    append_active_lora_obs_params(ext_payload);

    const auto hc = http_.config();
    const auto raw =
        http_.post_json_raw(hc.admin_url + "/admin/observatory/extract", ext_payload, 300);
    const auto fb = flare::parse_framed_binary(raw.body);
    const std::size_t K_ext = ext_layers.size();
    const bool layer_major =
        (fb.header.value("layout", std::string("token_major")) == "layer_major");
    const std::size_t total_vecs = K_ext * static_cast<std::size_t>(max_pos);
    const std::size_t need_f32 = total_vecs * static_cast<std::size_t>(H);
    if (fb.payload.size() < need_f32 * sizeof(float)) {
      throw std::runtime_error("Flare logit_lens extract payload truncated");
    }
    const auto* fptr = reinterpret_cast<const float*>(fb.payload.data());

    // Prime token text cache from extract header_json when Flare supplies token_ids/token_texts.
    if (fb.header.contains("token_ids") && fb.header["token_ids"].is_array() &&
        fb.header.contains("token_texts") && fb.header["token_texts"].is_array()) {
      const auto& tids_j = fb.header["token_ids"];
      const auto& txts_j = fb.header["token_texts"];
      const std::size_t n = std::min(tids_j.size(), txts_j.size());
      for (std::size_t i = 0; i < n; ++i) {
        if (tids_j[i].is_number_integer() && txts_j[i].is_string()) {
          cache_token_piece(tids_j[i].get<int32_t>(), txts_j[i].get<std::string>());
        }
      }
    }

    // Batch-project all [max_pos * K_ext, H] vectors through /project_logits in <= 64-row chunks.
    const auto all_logits = project_residuals_to_logits_locked(
        std::span<const float>(fptr, need_f32), static_cast<int>(total_vecs));
    if (all_logits.size() < total_vecs * static_cast<std::size_t>(V)) {
      throw std::runtime_error("Flare logit_lens project_logits returned incomplete logits");
    }

    auto vec_row_idx = [&](std::size_t li, int pi) -> std::size_t {
      return layer_major
                 ? (li * static_cast<std::size_t>(max_pos) + static_cast<std::size_t>(pi))
                 : (static_cast<std::size_t>(pi) * K_ext + li);
    };

    // Compute final-layer softmax probabilities for each position.
    std::vector<std::vector<float>> final_probs(static_cast<std::size_t>(max_pos));
    for (int pi = 0; pi < max_pos; ++pi) {
      const std::size_t row_idx = vec_row_idx(static_cast<std::size_t>(final_ext_idx), pi);
      final_probs[static_cast<std::size_t>(pi)] = softmax_f32(
          std::span<const float>(all_logits.data() + row_idx * static_cast<std::size_t>(V), V));
    }

    // First pass: analyze cells with numeric placeholder decoder so we can batch-fetch all needed
    // token texts in ONE /detokenize RPC instead of O(L * max_pos * top_k) RPCs.
    std::vector<int32_t> tids_to_decode;
    tids_to_decode.reserve(static_cast<std::size_t>(max_pos) +
                           layers.size() * static_cast<std::size_t>(max_pos) *
                               static_cast<std::size_t>(std::max(1, req.top_k)));
    for (int pi = 0; pi < max_pos; ++pi) {
      tids_to_decode.push_back(ids[static_cast<std::size_t>(pos_start + pi)]);
    }

    LogitLensResult res;
    res.layers = layers;
    res.layer_labels = make_tap_labels(layers, L);
    res.prompt_token_ids.reserve(static_cast<std::size_t>(max_pos));
    for (int pi = 0; pi < max_pos; ++pi) {
      res.prompt_token_ids.push_back(ids[static_cast<std::size_t>(pos_start + pi)]);
    }

    res.cells.reserve(layers.size() * static_cast<std::size_t>(max_pos));
    auto noop_dec = [](int32_t) { return std::string{}; };
    for (std::size_t li = 0; li < layers.size(); ++li) {
      for (int pi = 0; pi < max_pos; ++pi) {
        const std::size_t row_idx = vec_row_idx(li, pi);
        const std::span<const float> row_logits(
            all_logits.data() + row_idx * static_cast<std::size_t>(V), V);
        auto cell = analyze_logit_lens_cell(
            layers[li], pos_start + pi, row_logits, final_probs[static_cast<std::size_t>(pi)],
            req.top_k, req.track_tokens, noop_dec);
        for (const auto& tp : cell.top_k) tids_to_decode.push_back(tp.token_id);
        res.cells.push_back(std::move(cell));
      }
    }

    prefetch_token_texts_locked(tids_to_decode);
    res.prompt_token_texts.reserve(res.prompt_token_ids.size());
    for (int32_t tid : res.prompt_token_ids) {
      res.prompt_token_texts.push_back(decode_token_cached_locked(tid));
    }
    for (auto& cell : res.cells) {
      for (auto& tp : cell.top_k) {
        tp.text = decode_token_cached_locked(tp.token_id);
      }
    }

    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  JacobianLensResult run_jacobian_lens(const JacobianLensReq& req) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    ActiveReqGuard req_guard(active_reqs_);
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<int32_t> ids = tokenize_prompt_locked(req.prompt);
    if (ids.empty() && bos_id_ >= 0) ids.push_back(bos_id_);
    if (ids.empty()) ids.push_back(0);

    const int L = num_layers_;
    const int H = hidden_dim_;
    const int V = vocab_size_;
    const int T = std::min<int>(static_cast<int>(ids.size()), probe_max_tokens_);
    ids.resize(static_cast<std::size_t>(T));

    const int src_l = std::clamp(req.src_layer, 0, L - 1);
    const int dst_l = (req.dst_layer < 0) ? (L - 1) : std::clamp(req.dst_layer, src_l, L - 1);
    const int tok_pos = (req.token_pos < 0) ? (T - 1) : std::clamp(req.token_pos, 0, T - 1);

    auto eval_single = [&](int p_layer, int p_pos, const std::vector<float>& delta, float scale,
                           int cap_layer, bool ret_logits) -> PatchedForwardResult {
      PatchedForwardReq pr;
      pr.token_ids = ids;
      pr.patch_layer = p_layer;
      pr.patch_layer_end = p_layer;
      pr.patch_pos = p_pos;
      pr.delta_vec = delta;
      pr.scale = scale;
      pr.directional_ablate = false;
      if (cap_layer >= 0) pr.capture_layers = {cap_layer};
      pr.return_logits = ret_logits;
      pr.logits_pos = tok_pos;
      return eval_patched_forward_locked(pr);
    };

    auto vocab_decode = [&](const std::vector<float>& vec, int k) -> std::vector<LogitLensTokenProb> {
      const auto logits = project_residuals_to_logits_locked(vec, 1);
      if (static_cast<int>(logits.size()) < V) return {};
      const auto probs = softmax_f32(logits);
      const int kk = std::clamp(k, 1, std::min(64, V));
      std::vector<int> idx(static_cast<std::size_t>(V));
      std::iota(idx.begin(), idx.end(), 0);
      std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                        [&](int a, int b) { return logits[a] > logits[b]; });
      std::vector<int32_t> tids;
      tids.reserve(static_cast<std::size_t>(kk));
      for (int i = 0; i < kk; ++i) tids.push_back(idx[static_cast<std::size_t>(i)]);
      prefetch_token_texts_locked(tids);
      std::vector<LogitLensTokenProb> out;
      out.reserve(static_cast<std::size_t>(kk));
      for (int i = 0; i < kk; ++i) {
        const int32_t tid = tids[static_cast<std::size_t>(i)];
        out.push_back(
            LogitLensTokenProb{tid, decode_token_cached_locked(tid), probs[tid], logits[tid]});
      }
      return out;
    };

    auto measure_eps = [&]() -> float {
      const auto base = eval_single(-1, tok_pos, {}, 0.0f, src_l, false);
      const std::size_t off = static_cast<std::size_t>(tok_pos) * static_cast<std::size_t>(H);
      double ss = 0.0;
      if (base.captured_residuals.size() >= off + static_cast<std::size_t>(H)) {
        for (int i = 0; i < H; ++i) {
          const double v = base.captured_residuals[off + static_cast<std::size_t>(i)];
          ss += v * v;
        }
      }
      const float norm_h = static_cast<float>(std::sqrt(ss + 1e-8));
      return std::max(1e-3f, std::max(0.05f, req.eps_scale) * std::max(norm_h, 1e-2f));
    };

    if (req.mode == JacobianMode::LayerSpectrum) {
      const float eps = measure_eps();
      const std::size_t off = static_cast<std::size_t>(tok_pos) * static_cast<std::size_t>(H);
      auto jvp_fn = [&](const std::vector<float>& v) -> std::vector<float> {
        const auto pos = eval_single(src_l, tok_pos, v, +eps, dst_l, false);
        const auto neg = eval_single(src_l, tok_pos, v, -eps, dst_l, false);
        std::vector<float> y(static_cast<std::size_t>(H), 0.0f);
        const float inv = 0.5f / eps;
        if (pos.captured_residuals.size() >= off + static_cast<std::size_t>(H) &&
            neg.captured_residuals.size() >= off + static_cast<std::size_t>(H)) {
          for (int i = 0; i < H; ++i) {
            y[static_cast<std::size_t>(i)] =
                (pos.captured_residuals[off + static_cast<std::size_t>(i)] -
                 neg.captured_residuals[off + static_cast<std::size_t>(i)]) *
                inv;
          }
        }
        return y;
      };
      // Pass device_id = -1 to use the pure-C++ symmetric Jacobi eigensolver (0 B local VRAM).
      return solve_jacobian_spectrum_jvp(-1, H, src_l, dst_l, tok_pos, req.rank, req.top_k,
                                         jvp_fn, vocab_decode);
    }

    if (req.mode == JacobianMode::TokenCausal) {
      JacobianLensResult res;
      res.mode = JacobianMode::TokenCausal;
      res.src_layer = src_l;
      res.dst_layer = dst_l;
      res.token_pos = tok_pos;

      const int win = std::min(T, 20);
      const int t_off = T - win;
      res.causal_dim = win;
      std::vector<int32_t> win_tids(ids.begin() + t_off, ids.begin() + t_off + win);
      prefetch_token_texts_locked(win_tids);
      res.token_texts.reserve(static_cast<std::size_t>(win));
      for (int32_t tid : win_tids) res.token_texts.push_back(decode_token_cached_locked(tid));
      res.causal_matrix.assign(static_cast<std::size_t>(win) * win, 0.0f);

      const float eps = measure_eps();
      std::vector<float> dir(static_cast<std::size_t>(H));
      const float inv_sq = 1.0f / std::sqrt(static_cast<float>(H));
      for (int d = 0; d < H; ++d) {
        dir[static_cast<std::size_t>(d)] =
            (((static_cast<uint32_t>(d) * 2654435761u) >> 31) ? 1.0f : -1.0f) * inv_sq;
      }

      const float inv_2e = 0.5f / eps;
      for (int i = 0; i < win; ++i) {
        const int t1 = t_off + i;
        const auto pos = eval_single(src_l, t1, dir, +eps, dst_l, false);
        const auto neg = eval_single(src_l, t1, dir, -eps, dst_l, false);
        for (int j = i; j < win; ++j) {
          const int t2 = t_off + j;
          const std::size_t row_off =
              static_cast<std::size_t>(t2) * static_cast<std::size_t>(H);
          double n2 = 0.0;
          if (pos.captured_residuals.size() >= row_off + static_cast<std::size_t>(H) &&
              neg.captured_residuals.size() >= row_off + static_cast<std::size_t>(H)) {
            for (int d = 0; d < H; ++d) {
              const double diff =
                  static_cast<double>(pos.captured_residuals[row_off + d] -
                                      neg.captured_residuals[row_off + d]) *
                  inv_2e;
              n2 += diff * diff;
            }
          }
          res.causal_matrix[static_cast<std::size_t>(j) * win + i] =
              static_cast<float>(std::sqrt(n2));
        }
      }
      res.elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return res;
    }

    if (req.mode == JacobianMode::ConceptLogit) {
      JacobianLensResult res;
      res.mode = JacobianMode::ConceptLogit;
      res.src_layer = src_l;
      res.dst_layer = dst_l;
      res.token_pos = tok_pos;

      const float eps = measure_eps();
      const float inv_2e = 0.5f / eps;
      const int kk = std::clamp(req.top_k, 1, std::min(32, V));

      for (const auto& sp : req.probe_directions) {
        if (static_cast<int>(sp.direction.size()) != H) continue;
        double d2 = 0.0;
        bool all_finite = true;
        for (float v : sp.direction) {
          if (!std::isfinite(v)) {
            all_finite = false;
            break;
          }
          d2 += static_cast<double>(v) * v;
        }
        if (!all_finite || d2 < 1e-12) continue;
        const float inv_n = static_cast<float>(1.0 / std::sqrt(d2));
        std::vector<float> u(static_cast<std::size_t>(H));
        for (int i = 0; i < H; ++i) u[static_cast<std::size_t>(i)] = sp.direction[static_cast<std::size_t>(i)] * inv_n;

        const auto pos = eval_single(src_l, tok_pos, u, +eps, -1, true);
        const auto neg = eval_single(src_l, tok_pos, u, -eps, -1, true);
        if (static_cast<int>(pos.logits.size()) < V || static_cast<int>(neg.logits.size()) < V) {
          continue;
        }
        std::vector<float> dl(static_cast<std::size_t>(V));
        double n2 = 0.0;
        for (int v = 0; v < V; ++v) {
          const float g = (pos.logits[v] - neg.logits[v]) * inv_2e;
          dl[static_cast<std::size_t>(v)] = g;
          n2 += static_cast<double>(g) * g;
        }
        JacobianLensResult::ConceptSensitivity cs;
        cs.label = sp.label.empty() ? sp.slug : sp.label;
        cs.logit_l2_norm = static_cast<float>(std::sqrt(n2));

        std::vector<int> idx(static_cast<std::size_t>(V));
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                          [&](int a, int b) { return dl[a] > dl[b]; });
        std::vector<int32_t> promo_ids(idx.begin(), idx.begin() + kk);
        std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                          [&](int a, int b) { return dl[a] < dl[b]; });
        std::vector<int32_t> supp_ids(idx.begin(), idx.begin() + kk);

        std::vector<int32_t> batch_ids = promo_ids;
        batch_ids.insert(batch_ids.end(), supp_ids.begin(), supp_ids.end());
        prefetch_token_texts_locked(batch_ids);

        for (int32_t tid : promo_ids) {
          cs.top_promoted.push_back(
              LogitLensTokenProb{tid, decode_token_cached_locked(tid), 0.0f, dl[tid]});
        }
        for (int32_t tid : supp_ids) {
          cs.top_suppressed.push_back(
              LogitLensTokenProb{tid, decode_token_cached_locked(tid), 0.0f, dl[tid]});
        }
        res.concept_sensitivities.push_back(std::move(cs));
      }
      res.elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return res;
    }

    // JacobianMode::RSLensCompare
    JacobianLensResult res;
    res.mode = JacobianMode::RSLensCompare;
    res.src_layer = src_l;
    res.dst_layer = dst_l;
    res.token_pos = tok_pos;
    res.depth_band = RSLensPack::depth_band(src_l, L);
    res.has_rs_pack = rs_lens_pack_.loaded();

    const auto base = eval_single(-1, tok_pos, {}, 0.0f, src_l, false);
    const std::size_t off = static_cast<std::size_t>(tok_pos) * static_cast<std::size_t>(H);
    std::vector<float> x(static_cast<std::size_t>(H), 0.0f);
    if (base.captured_residuals.size() >= off + static_cast<std::size_t>(H)) {
      std::memcpy(x.data(), base.captured_residuals.data() + off,
                  static_cast<std::size_t>(H) * sizeof(float));
    }

    std::vector<float> r_vec(static_cast<std::size_t>(H));
    std::vector<float> s_vec(static_cast<std::size_t>(H));
    if (rs_lens_pack_.loaded()) {
      rs_lens_pack_.apply_r(src_l, x, r_vec, req.hub_strip, rs_lens_pack_.final_rms());
      rs_lens_pack_.apply_s(src_l, x, s_vec, req.hub_strip, /*apply_metric=*/true);
    } else {
      r_vec = x;
      s_vec = x;
    }

    std::vector<float> two_vecs(static_cast<std::size_t>(2) * static_cast<std::size_t>(H));
    std::copy(r_vec.begin(), r_vec.end(), two_vecs.begin());
    std::copy(s_vec.begin(), s_vec.end(), two_vecs.begin() + static_cast<std::ptrdiff_t>(H));
    const auto proj = project_residuals_to_logits_locked(two_vecs, 2);
    if (static_cast<int>(proj.size()) >= 2 * V) {
      const std::span<const float> r_logits(proj.data(), V);
      const std::span<const float> s_logits(proj.data() + V, V);
      res.vocab_skew = RSLensPack::vocab_skew(r_logits);
      const auto r_probs = softmax_f32(r_logits);
      const auto s_probs = softmax_f32(s_logits);
      const int kk = std::clamp(req.top_k, 1, std::min(32, V));

      std::vector<int> idx(static_cast<std::size_t>(V));
      std::iota(idx.begin(), idx.end(), 0);
      std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                        [&](int a, int b) { return r_logits[a] > r_logits[b]; });
      std::vector<int32_t> r_ids(idx.begin(), idx.begin() + kk);

      std::iota(idx.begin(), idx.end(), 0);
      std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                        [&](int a, int b) { return s_logits[a] > s_logits[b]; });
      std::vector<int32_t> s_ids(idx.begin(), idx.begin() + kk);

      std::vector<int32_t> all_ids = r_ids;
      all_ids.insert(all_ids.end(), s_ids.begin(), s_ids.end());
      prefetch_token_texts_locked(all_ids);

      for (int32_t tid : r_ids) {
        res.r_lens_top.push_back(
            LogitLensTokenProb{tid, decode_token_cached_locked(tid), r_probs[tid], r_logits[tid]});
      }
      for (int32_t tid : s_ids) {
        res.s_lens_top.push_back(
            LogitLensTokenProb{tid, decode_token_cached_locked(tid), s_probs[tid], s_logits[tid]});
      }
    }

    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  // ── Hot-Loaded LoRA Control (LoraExtension) ────────────────────────────────────────────────

  LoraExtension* lora_ext() override { return this; }

  LoraStatus lora_status() const override {
    std::lock_guard<std::mutex> clk(ctrl_mu_);
    return lora_status_;
  }

  LoraStatus set_lora(const LoraLoadSpec& spec) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    return set_lora_locked(spec);
  }

  LoraStatus set_lora_scale(float scale) override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    std::string adapter_name;
    int slot = -1;
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      adapter_name = active_lora_name_;
      slot = active_lora_slot_;
      if (!lora_status_.loaded || slot < 0 || adapter_name.empty()) return lora_status_;
    }

    const float clamped = std::clamp(scale, -4.0f, 4.0f);
    const auto hc = http_.config();
    const json resp = http_.patch_json(
        hc.admin_url + "/admin/loras/" + flare::url_encode_segment(adapter_name),
        json{{"scale", clamped}}, 60);

    std::lock_guard<std::mutex> clk(ctrl_mu_);
    active_lora_scale_ = resp.value("scale", clamped);
    if (resp.contains("alias") && resp["alias"].is_string()) {
      active_lora_alias_ = resp["alias"].get<std::string>();
    }
    lora_status_.scale = active_lora_scale_;
    lora_status_.active = std::fabs(active_lora_scale_) > 1e-6f;
    return lora_status_;
  }

  LoraStatus clear_lora() override {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
    return clear_lora_locked();
  }

  // ── Zero-Tax Live ITAP/ITOK Tap Relay ──────────────────────────────────────────────────────

  void set_tap_streamer(TapStreamer* streamer) override {
    detach_tap_demand_callback();
    {
      std::lock_guard<std::mutex> tlk(tap_mu_);
      tap_streamer_ = streamer;
      if (!streamer) {
        tap_remote_demand_ = false;
        tap_stream_abort_.store(true, std::memory_order_release);
      }
    }
    tap_cv_.notify_all();
    if (streamer && loaded_.load(std::memory_order_acquire)) {
      attach_tap_demand_callback();
    }
  }

 private:
  struct ActiveReqGuard {
    std::atomic<int>& counter;
    explicit ActiveReqGuard(std::atomic<int>& c) : counter(c) {
      counter.fetch_add(1, std::memory_order_relaxed);
    }
    ~ActiveReqGuard() { counter.fetch_sub(1, std::memory_order_relaxed); }
  };

  void ensure_loaded_locked() const {
    if (!loaded_.load(std::memory_order_acquire)) {
      throw std::runtime_error("Flare backend is not loaded");
    }
  }

  std::string effective_base_model_id_locked() const {
    auto it = profile_.extra.find("flare_model");
    if (it != profile_.extra.end() && !it->second.empty()) return it->second;
    if (!remote_model_id_.empty()) return remote_model_id_;
    return profile_.model_id.empty() ? "deepseek-v4.1-flash" : profile_.model_id;
  }

  void ingest_info_json_locked(const json& info_j, const std::vector<std::string>& v1_models) {
    const std::string info_model_id =
        (info_j.contains("model_id") && info_j["model_id"].is_string())
            ? info_j["model_id"].get<std::string>()
            : std::string();
    auto in_v1_models = [&](const std::string& id) {
      return !id.empty() &&
             std::find(v1_models.begin(), v1_models.end(), id) != v1_models.end();
    };
    if (!v1_models.empty()) {
      if (in_v1_models(profile_.model_id)) {
        remote_model_id_ = profile_.model_id;
      } else if (in_v1_models(info_model_id)) {
        remote_model_id_ = info_model_id;
      } else {
        remote_model_id_ = v1_models.front();
      }
    } else if (!info_model_id.empty()) {
      remote_model_id_ = info_model_id;
    } else if (!profile_.model_id.empty()) {
      remote_model_id_ = profile_.model_id;
    }

    if (info_j.contains("num_layers") && info_j["num_layers"].is_number_integer() &&
        info_j["num_layers"].get<int>() > 0) {
      num_layers_ = info_j["num_layers"].get<int>();
    }
    if (info_j.contains("hidden_dim") && info_j["hidden_dim"].is_number_integer() &&
        info_j["hidden_dim"].get<int>() > 0) {
      hidden_dim_ = info_j["hidden_dim"].get<int>();
    }
    if (info_j.contains("vocab_size") && info_j["vocab_size"].is_number_integer() &&
        info_j["vocab_size"].get<int>() > 0) {
      vocab_size_ = info_j["vocab_size"].get<int>();
    }
    if (info_j.contains("max_sequence_tokens") && info_j["max_sequence_tokens"].is_number_integer() &&
        info_j["max_sequence_tokens"].get<int>() > 0) {
      max_sequence_tokens_ = info_j["max_sequence_tokens"].get<int>();
    }
    if (info_j.contains("proj_batch_capacity") && info_j["proj_batch_capacity"].is_number_integer() &&
        info_j["proj_batch_capacity"].get<int>() > 0) {
      proj_batch_capacity_ = info_j["proj_batch_capacity"].get<int>();
    }
    if (info_j.contains("probe_max_tokens") && info_j["probe_max_tokens"].is_number_integer() &&
        info_j["probe_max_tokens"].get<int>() > 0) {
      probe_max_tokens_ = info_j["probe_max_tokens"].get<int>();
    }
    if (info_j.contains("bos_id") && info_j["bos_id"].is_number_integer()) {
      bos_id_ = info_j["bos_id"].get<int32_t>();
    }
    eos_ids_.clear();
    if (info_j.contains("eos_ids") && info_j["eos_ids"].is_array()) {
      for (const auto& v : info_j["eos_ids"]) {
        if (v.is_number_integer()) eos_ids_.push_back(v.get<int32_t>());
      }
    }
    if (info_j.contains("think_start_id") && info_j["think_start_id"].is_number_integer()) {
      think_start_id_ = info_j["think_start_id"].get<int32_t>();
    }
    if (info_j.contains("think_end_id") && info_j["think_end_id"].is_number_integer()) {
      think_end_id_ = info_j["think_end_id"].get<int32_t>();
    }
    observatory_enabled_ = info_j.value("observatory_enabled", true);
    tap_enabled_ = info_j.value("tap_enabled", true);
    if (info_j.contains("vision_enabled") && info_j["vision_enabled"].is_boolean()) {
      vision_enabled_ = info_j["vision_enabled"].get<bool>();
    }
    if (info_j.contains("speculative_enabled") && info_j["speculative_enabled"].is_boolean()) {
      speculative_enabled_ = info_j["speculative_enabled"].get<bool>();
    }
    kv_used_tokens_ = info_j.value("kv_used_tokens", 0);
    kv_max_tokens_ = info_j.value("kv_max_tokens", 0);

    // Align Flare's tap_layers (7 intermediate layers) + Final slot into Autobrane's 8-element
    // default_tap_layers vector matching tap_labels ("L4".."L34","Final").
    const int num_live_taps = info_j.value("num_live_taps", 0);
    if (info_j.contains("tap_layers") && info_j["tap_layers"].is_array() &&
        !info_j["tap_layers"].empty()) {
      default_tap_layers_ = info_j["tap_layers"].get<std::vector<int>>();
      if (num_live_taps > static_cast<int>(default_tap_layers_.size()) &&
          (default_tap_layers_.empty() || default_tap_layers_.back() != num_layers_ - 1)) {
        default_tap_layers_.push_back(num_layers_ - 1);
      }
    }
    if (info_j.contains("tap_labels") && info_j["tap_labels"].is_array() &&
        info_j["tap_labels"].size() == default_tap_layers_.size()) {
      tap_labels_ = info_j["tap_labels"].get<std::vector<std::string>>();
    } else {
      tap_labels_ = make_tap_labels(default_tap_layers_, num_layers_);
    }

    // Sync overlay support flags & any pre-loaded LoRA on the target slot.
    if (info_j.contains("overlays") && info_j["overlays"].is_object()) {
      const auto& ov = info_j["overlays"];
      if (ov.contains("loras") && ov["loras"].is_object()) {
        std::lock_guard<std::mutex> clk(ctrl_mu_);
        lora_supported_ = ov["loras"].value("supported", true);
        lora_status_.supported = lora_supported_;
        lora_status_.live_scale_supported = lora_supported_;
        if (ov["loras"].contains("loras") && ov["loras"]["loras"].is_array()) {
          bool found_slot = false;
          for (const auto& item : ov["loras"]["loras"]) {
            if (item.value("slot", -1) == configured_lora_slot_) {
              active_lora_slot_ = configured_lora_slot_;
              active_lora_name_ = item.value("name", "");
              active_lora_alias_ =
                  (item.contains("alias") && item["alias"].is_string())
                      ? item["alias"].get<std::string>()
                      : std::string();
              active_lora_scale_ = item.value("scale", 1.0f);
              lora_status_.loaded = true;
              lora_status_.name = active_lora_name_;
              lora_status_.scale = active_lora_scale_;
              lora_status_.active = std::fabs(active_lora_scale_) > 1e-6f;
              lora_status_.rank = item.value("max_rank", 0);
              lora_status_.vram_bytes = item.value("active_tensor_bytes", std::size_t{0});
              found_slot = true;
              break;
            }
          }
          if (!found_slot) {
            active_lora_slot_ = -1;
            active_lora_name_.clear();
            active_lora_alias_.clear();
            active_lora_scale_ = 0.0f;
            lora_status_.loaded = false;
            lora_status_.active = false;
            lora_status_.name.clear();
            lora_status_.scale = 0.0f;
            lora_status_.vram_bytes = 0;
          }
        }
      }
    }
    {
      std::lock_guard<std::mutex> tlk(tel_mu_);
      cached_remote_active_reqs_ = info_j.value("active_requests", 0);
      cached_remote_kv_used_ = kv_used_tokens_;
      cached_remote_kv_max_ = kv_max_tokens_;
      cached_remote_lora_vram_ = 0;
      cached_remote_lora_present_ = false;
      cached_remote_lora_name_.clear();
      cached_remote_lora_scale_ = 0.0f;
      last_remote_tel_at_ = std::chrono::steady_clock::now();
      has_remote_tel_cache_ = true;
    }
  }

  std::vector<int32_t> tokenize_remote_locked(const std::string& text, bool add_bos,
                                              bool parse_special) const {
    const auto hc = http_.config();
    const json resp = http_.post_json(
        hc.admin_url + "/admin/observatory/tokenize",
        json{{"text", text}, {"add_bos", add_bos}, {"parse_special", parse_special}}, 30);
    return resp.at("token_ids").get<std::vector<int32_t>>();
  }

  json render_chat_remote_locked(const std::string& messages_json, const std::string& tools_json,
                                 std::optional<bool> enable_thinking,
                                 std::optional<std::string> reasoning_effort,
                                 bool add_generation_prompt) const {
    json payload = {
        {"messages", json::parse(messages_json)},
        {"add_generation_prompt", add_generation_prompt},
    };
    if (!tools_json.empty()) {
      const json tools = json::parse(tools_json);
      if (tools.is_array() && !tools.empty()) payload["tools"] = tools;
    }
    if (enable_thinking.has_value()) payload["enable_thinking"] = *enable_thinking;
    if (reasoning_effort.has_value() && !reasoning_effort->empty()) {
      payload["reasoning_effort"] = *reasoning_effort;
    }
    const auto hc = http_.config();
    return http_.post_json(hc.admin_url + "/admin/observatory/render_chat", payload, 30);
  }

  std::vector<int32_t> tokenize_prompt_locked(const Prompt& prompt) const {
    if (!prompt.token_ids.empty()) return prompt.token_ids;
    if (!prompt.messages_json.empty()) {
      const json rj = render_chat_remote_locked(
          prompt.messages_json, prompt.tools_json, prompt.enable_thinking, prompt.reasoning_effort,
          true);
      return rj.at("token_ids").get<std::vector<int32_t>>();
    }
    return tokenize_remote_locked(prompt.raw_text, /*add_bos=*/true, /*parse_special=*/true);
  }

  void prime_special_tokens_locked() {
    if (special_tokens_primed_) return;
    try {
      user_tag_ids_ = tokenize_remote_locked("<｜User｜>", false, true);
      assistant_tag_ids_ = tokenize_remote_locked("<｜Assistant｜>", false, true);
      newline_ids_ = tokenize_remote_locked("\n", false, false);
      special_tokens_primed_ = true;
    } catch (const std::exception& ex) {
      spdlog::debug("[flare_remote] Special token priming deferred: {}", ex.what());
    }
  }

  void prime_selfie_prompt_locked() {
    if (selfie_prompt_primed_) return;
    const std::string prefix_txt =
        "cat -> Domestic feline\n"
        "photosynthesis -> Plant light energy conversion\n"
        "Westphalia -> Early modern European sovereignty\n"
        "qualia -> Subjective conscious experience\n";
    selfie_prefix_ids_.clear();
    if (bos_id_ >= 0) selfie_prefix_ids_.push_back(bos_id_);
    const auto pf = tokenize_remote_locked(prefix_txt, false, false);
    selfie_prefix_ids_.insert(selfie_prefix_ids_.end(), pf.begin(), pf.end());
    selfie_suffix_ids_ = tokenize_remote_locked(" ->", false, false);
    const auto ph = tokenize_remote_locked("X", false, false);
    selfie_placeholder_id_ = ph.empty() ? 1 : ph.front();
    const auto nl = tokenize_remote_locked("\n", false, false);
    selfie_nl_id_ = nl.empty() ? -1 : nl.front();
    selfie_prompt_primed_ = true;
  }

  void cache_token_piece(int32_t tid, const std::string& piece) const {
    std::lock_guard<std::mutex> tk(tok_cache_mu_);
    if (token_text_cache_.size() > 65536) token_text_cache_.clear();
    token_text_cache_[tid] = piece;
  }

  std::string decode_token_cached_locked(int32_t tid) const {
    std::lock_guard<std::mutex> tk(tok_cache_mu_);
    auto it = token_text_cache_.find(tid);
    return it != token_text_cache_.end() ? it->second : std::to_string(tid);
  }

  void prefetch_token_texts_locked(std::span<const int32_t> ids) const {
    std::vector<int32_t> missing;
    {
      std::lock_guard<std::mutex> tk(tok_cache_mu_);
      std::set<int32_t> seen;
      for (int32_t tid : ids) {
        if (tid < 0) continue;
        if (token_text_cache_.find(tid) == token_text_cache_.end() && seen.insert(tid).second) {
          missing.push_back(tid);
        }
      }
    }
    if (missing.empty()) return;
    const auto hc = http_.config();
    const json resp = http_.post_json(
        hc.admin_url + "/admin/observatory/detokenize",
        json{{"token_ids", missing}, {"skip_special", false}, {"per_token", true}}, 60);
    if (resp.contains("pieces") && resp["pieces"].is_array()) {
      const auto& pieces = resp["pieces"];
      std::lock_guard<std::mutex> tk(tok_cache_mu_);
      if (token_text_cache_.size() + pieces.size() > 65536) token_text_cache_.clear();
      for (std::size_t i = 0; i < missing.size() && i < pieces.size(); ++i) {
        if (pieces[i].is_string()) {
          token_text_cache_[missing[i]] = pieces[i].get<std::string>();
        }
      }
    }
  }

  void append_active_lora_obs_params(json& req) const {
    std::lock_guard<std::mutex> clk(ctrl_mu_);
    if (active_lora_slot_ >= 0) {
      req["lora_slot"] = active_lora_slot_;
      req["lora_scale"] = active_lora_scale_;
    }
  }

  std::vector<float> project_residuals_to_logits_locked(std::span<const float> vecs_f32,
                                                        int count) const {
    const int H = hidden_dim_;
    const int V = vocab_size_;
    if (count <= 0 || H <= 0 || V <= 0 ||
        vecs_f32.size() < static_cast<std::size_t>(count) * static_cast<std::size_t>(H)) {
      return {};
    }
    const int chunk_cap = std::clamp(proj_batch_capacity_ > 0 ? proj_batch_capacity_ : 16, 1, 64);
    const auto hc = http_.config();
    std::vector<float> out;
    out.resize(static_cast<std::size_t>(count) * static_cast<std::size_t>(V));

    for (int off = 0; off < count; off += chunk_cap) {
      const int n = std::min(chunk_cap, count - off);
      const float* src = vecs_f32.data() + static_cast<std::size_t>(off) * static_cast<std::size_t>(H);
      const auto resp = http_.post_binary(hc.admin_url + "/admin/observatory/project_logits", src,
                                          static_cast<std::size_t>(n) * static_cast<std::size_t>(H) *
                                              sizeof(float),
                                          300);
      const std::size_t expected_bytes =
          static_cast<std::size_t>(n) * static_cast<std::size_t>(V) * sizeof(float);
      if (resp.body.size() < expected_bytes) {
        throw std::runtime_error("Flare project_logits returned truncated binary body (" +
                                 std::to_string(resp.body.size()) + " < " +
                                 std::to_string(expected_bytes) + ")");
      }
      std::memcpy(out.data() + static_cast<std::size_t>(off) * static_cast<std::size_t>(V),
                  resp.body.data(), expected_bytes);
    }
    return out;
  }

  PatchedForwardResult eval_patched_forward_locked(const PatchedForwardReq& req) const {
    PatchedForwardResult out;
    if (req.token_ids.empty()) return out;

    const int L = num_layers_;
    const int H = hidden_dim_;
    const int V = vocab_size_;
    const int T = std::min<int>(static_cast<int>(req.token_ids.size()), probe_max_tokens_);
    std::vector<int32_t> ids(req.token_ids.begin(), req.token_ids.begin() + T);

    std::vector<int> cap_layers = req.capture_layers;
    for (int& l : cap_layers) l = std::clamp(l, 0, L - 1);

    const bool has_patch = (req.patch_layer >= 0 && !req.delta_vec.empty());
    const int src_l = has_patch ? std::clamp(req.patch_layer, 0, L - 1) : -1;
    const int end_l = has_patch
                          ? ((req.patch_layer_end < 0) ? src_l
                                                       : std::clamp(req.patch_layer_end, src_l, L - 1))
                          : -1;
    const int p_pos = (req.patch_pos < 0) ? (T - 1) : std::clamp(req.patch_pos, 0, T - 1);
    const int l_pos = (req.logits_pos < 0) ? (T - 1) : std::clamp(req.logits_pos, 0, T - 1);
    const std::string patch_mode =
        !has_patch ? "none" : (req.directional_ablate ? "directional_ablate" : "additive");

    json payload = {
        {"token_ids", std::move(ids)},
        {"patch_layer", src_l},
        {"patch_pos", has_patch ? p_pos : -1},
        {"patch_mode", patch_mode},
        {"scale", req.scale},
        {"blend", 1.0f},
        {"capture_layers", cap_layers},
        {"readout", "final"},
        {"return_logits", req.return_logits},
        {"logits_pos", l_pos},
        {"suppress_steering", true},
    };
    if (has_patch) {
      payload["patch_layer_end"] = end_l;
      payload["delta_vec"] = req.delta_vec;
    }
    append_active_lora_obs_params(payload);

    const auto hc = http_.config();
    const auto raw =
        http_.post_json_raw(hc.admin_url + "/admin/observatory/patched_forward", payload, 300);
    const auto fb = flare::parse_framed_binary(raw.body);

    const std::size_t res_count = fb.header.at("residuals_f32_count").get<std::size_t>();
    const std::size_t lg_count = fb.header.value("logits_f32_count", std::size_t{0});
    if (fb.payload.size() < (res_count + lg_count) * sizeof(float)) {
      throw std::runtime_error("Flare patched_forward binary payload truncated");
    }

    out.supported = true;
    out.used_multi_layer_stream = (has_patch && end_l > src_l);
    out.hidden_dim = fb.header.value("hidden_dim", H);
    out.vocab_size = fb.header.value("vocab_size", V);
    out.num_tokens = fb.header.value("num_tokens", T);
    out.captured_layers = fb.header.value("captured_layers", cap_layers);
    out.captured_residuals.resize(res_count);
    if (res_count > 0) {
      std::memcpy(out.captured_residuals.data(), fb.payload.data(), res_count * sizeof(float));
    }
    if (lg_count > 0) {
      out.logits.resize(lg_count);
      std::memcpy(out.logits.data(), fb.payload.data() + res_count * sizeof(float),
                  lg_count * sizeof(float));
    }
    return out;
  }

  int count_active_steering_locked() const {
    int cnt = 0;
    for (const auto& sp : steering_specs_) {
      if (std::fabs(sp.strength) > 1e-7f && !sp.direction.empty()) ++cnt;
    }
    return cnt;
  }

  void push_combined_steering_locked(bool ignore_if_empty) {
    std::vector<SteeringSpec> specs;
    std::vector<SculptLockSpec> locks;
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      specs = steering_specs_;
      locks = sculpt_locks_;
    }
    if (ignore_if_empty && specs.empty() && locks.empty()) return;

    const int L = num_layers_;
    const int H = hidden_dim_;
    json ablations = json::array();
    json additives = json::array();
    const std::vector<float> zeros(static_cast<std::size_t>(H), 0.0f);

    auto push_entry = [&](const std::vector<float>& dir, float strength, int l_start, int l_end,
                          uint32_t stream_mask, bool rms_distributed, bool ablate,
                          bool paired_repulsion) {
      if (!is_valid_direction(dir, H) || !std::isfinite(strength) ||
          std::fabs(strength) <= 1e-7f) {
        return;
      }
      const int l0 = std::clamp(l_start, 0, L - 1);
      const int l1 = (l_end < 0) ? (L - 1) : std::clamp(l_end, l0, L - 1);
      const float span_scale =
          rms_distributed ? (1.0f / std::sqrt(static_cast<float>(std::max(1, l1 - l0 + 1)))) : 1.0f;
      uint32_t mask4 = stream_mask & 0xFu;
      if (mask4 == 0u) mask4 = 0xFu;

      auto emit_additives = [&](float eff_scale, bool use_rms_matched) {
        const std::string mode = use_rms_matched ? "rms_matched" : "plain";
        int active_bits = 0;
        int single_stream = 0;
        for (int s = 0; s < 4; ++s) {
          if (mask4 & (1u << s)) {
            ++active_bits;
            single_stream = s;
          }
        }
        for (int l = l0; l <= l1; ++l) {
          if (active_bits == 1) {
            additives.push_back({
                {"layer", l},
                {"mode", mode},
                {"stream", single_stream},
                {"vector", dir},
                {"scale", eff_scale},
            });
          } else {
            json streams = json::array();
            for (int s = 0; s < 4; ++s) {
              streams.push_back((mask4 & (1u << s)) ? dir : zeros);
            }
            additives.push_back({
                {"layer", l},
                {"mode", mode},
                {"streams", std::move(streams)},
                {"scale", eff_scale},
            });
          }
        }
      };

      if (ablate) {
        const float beta = std::clamp(std::abs(strength), 0.0f, 1.5f);
        ablations.push_back({
            {"direction", dir},
            {"layer_start", l0},
            {"layer_end", l1},
            {"stream_mask", mask4},
            {"positive_only", true},
            {"betas", json::array({beta, beta, beta, beta})},
        });
        if (paired_repulsion) {
          emit_additives(-std::abs(strength) * span_scale, /*use_rms_matched=*/true);
        }
      } else {
        emit_additives(strength * span_scale, /*use_rms_matched=*/rms_distributed);
      }
    };

    for (const auto& sp : specs) {
      push_entry(sp.direction, sp.strength, sp.layer_start, sp.layer_end, sp.stream_mask,
                 sp.rms_distributed, sp.directional_ablate, /*paired_repulsion=*/false);
    }
    for (const auto& lk : locks) {
      push_entry(lk.direction, lk.strength, lk.layer_start, lk.layer_end, 0xFu,
                 /*rms_distributed=*/true, lk.directional_ablate, /*paired_repulsion=*/true);
    }

    const auto hc = http_.config();
    json payload;
    if (ablations.empty() && additives.empty()) {
      payload = {{"clear", true}};
    } else {
      payload = {
          {"ablations", std::move(ablations)},
          {"additives", std::move(additives)},
          {"clear", false},
      };
    }
    (void)http_.post_json(hc.admin_url + "/admin/steering", payload, 60);
  }

  void push_lexotomy_locked(bool ignore_if_empty) {
    LexotomySpec spec;
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      spec = lexotomy_;
    }
    const std::size_t n = std::min(spec.token_ids.size(), spec.biases.size());
    if (ignore_if_empty && n == 0) return;

    json entries = json::array();
    std::set<int32_t> seen;
    for (std::size_t i = 0; i < n; ++i) {
      const int32_t tid = spec.token_ids[i];
      const float bias = spec.biases[i];
      if (tid < 0 || tid >= vocab_size_ || !std::isfinite(bias)) continue;
      if (!seen.insert(tid).second) continue;
      entries.push_back({{"token_id", static_cast<uint32_t>(tid)}, {"bias", bias}});
    }

    const auto hc = http_.config();
    json payload;
    if (entries.empty()) {
      payload = {{"clear", true}};
    } else {
      payload = {{"entries", std::move(entries)}, {"clear", false}};
    }
    (void)http_.post_json(hc.admin_url + "/admin/lexotomy", payload, 60);
  }

  LoraStatus set_lora_locked(const LoraLoadSpec& spec) {
    if (spec.path.empty()) return clear_lora_locked();

    const auto t0 = std::chrono::steady_clock::now();
    const auto desc = inspect_lora_adapter(spec.path);
    const auto weights_path = resolve_lora_weights_path(spec.path);
    const auto cfg_path = find_adapter_config_path(spec.path);
    const auto peft_cfg = parse_peft_lora_config(spec.path);

    if (!std::filesystem::is_regular_file(weights_path)) {
      throw std::runtime_error("Flare LoRA upload requires a single .safetensors file: " +
                               weights_path.string());
    }

    const std::string adapter_name = sanitize_flare_adapter_name(desc.name);
    int target_slot = 0;
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      target_slot = configured_lora_slot_;
    }
    const float clamped_scale = std::clamp(spec.scale, -4.0f, 4.0f);
    const auto hc = http_.config();

    // If the target slot or adapter name is already occupied on Flare, unload cleanly first.
    try {
      const json cur = http_.get_json(hc.admin_url + "/admin/loras", 30);
      if (cur.contains("loras") && cur["loras"].is_array()) {
        for (const auto& item : cur["loras"]) {
          const int s = item.value("slot", -1);
          const std::string existing_name = item.value("name", "");
          if (!existing_name.empty() && (s == target_slot || existing_name == adapter_name)) {
            (void)http_.delete_json(hc.admin_url + "/admin/loras/" +
                                        flare::url_encode_segment(existing_name) + "?wait_ms=5000",
                                    60);
          }
        }
      }
    } catch (const std::exception& ex) {
      spdlog::debug("[flare_remote] Pre-load /admin/loras check note: {}", ex.what());
    }

    std::string alias;
    bool explicit_alias = false;
    if (auto it = profile_.extra.find("flare_lora_alias"); it != profile_.extra.end()) {
      alias = it->second;
      explicit_alias = true;
    } else {
      alias = "autobrane-lora-slot-" + std::to_string(target_slot);
    }

    json resp;
    try {
      resp = http_.post_multipart_lora(hc.admin_url + "/admin/loras", adapter_name, target_slot,
                                       clamped_scale, alias, weights_path, cfg_path, 180);
    } catch (const std::exception& ex) {
      const std::string msg = ex.what();
      const bool missing_core_params =
          !explicit_alias && !alias.empty() &&
          (msg.find("core_parameters") != std::string::npos ||
           msg.find("lora_slot") != std::string::npos ||
           msg.find("publishing a LoRA model alias") != std::string::npos);
      if (!missing_core_params) throw;
      spdlog::warn("[flare_remote] Dynamic LoRA alias unsupported by core ({}); retrying without alias",
                   msg);
      alias.clear();
      resp = http_.post_multipart_lora(hc.admin_url + "/admin/loras", adapter_name, target_slot,
                                       clamped_scale, alias, weights_path, cfg_path, 180);
    }
    const double load_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::lock_guard<std::mutex> clk(ctrl_mu_);
    active_lora_slot_ = resp.value("slot", target_slot);
    active_lora_name_ = resp.value("name", adapter_name);
    active_lora_alias_ =
        (resp.contains("alias") && resp["alias"].is_string())
            ? resp["alias"].get<std::string>()
            : std::string();
    active_lora_scale_ = resp.value("scale", clamped_scale);

    LoraStatus st;
    st.supported = true;
    st.loaded = true;
    st.active = std::fabs(active_lora_scale_) > 1e-6f;
    st.path = spec.path.string();
    st.name = active_lora_name_;
    st.base_model = desc.base_model;
    st.mode = "runtime";
    st.dtype = "bf16";
    st.rank = resp.value("max_rank", desc.rank);
    st.alpha = desc.alpha > 0.0f ? desc.alpha : static_cast<float>(st.rank);
    st.peft_scaling = peft_cfg.default_scaling();
    st.scale = active_lora_scale_;
    st.vram_bytes = resp.value("active_tensor_bytes", desc.file_bytes);
    st.load_ms = load_ms;
    st.live_scale_supported = true;
    if (resp.contains("active_projections") && resp["active_projections"].is_array()) {
      int attn_n = 0, moe_n = 0;
      for (const auto& p : resp["active_projections"]) {
        const std::string pname = p.is_string() ? p.get<std::string>() : std::string();
        if (pname.find("shared_") != std::string::npos) ++moe_n;
        else ++attn_n;
      }
      st.num_attn_adapters = attn_n;
      st.num_moe_adapters = moe_n;
    }
    lora_status_ = st;
    return st;
  }

  LoraStatus clear_lora_locked() {
    std::string adapter_name;
    {
      std::lock_guard<std::mutex> clk(ctrl_mu_);
      adapter_name = active_lora_name_;
    }
    if (!adapter_name.empty()) {
      try {
        const auto hc = http_.config();
        (void)http_.delete_json(hc.admin_url + "/admin/loras/" +
                                    flare::url_encode_segment(adapter_name) + "?wait_ms=5000",
                                60);
      } catch (const std::exception& ex) {
        spdlog::warn("[flare_remote] DELETE /admin/loras/{} warning: {}", adapter_name, ex.what());
      }
    }
    std::lock_guard<std::mutex> clk(ctrl_mu_);
    active_lora_slot_ = -1;
    active_lora_name_.clear();
    active_lora_alias_.clear();
    active_lora_scale_ = 0.0f;
    lora_status_ = LoraStatus{};
    lora_status_.supported = lora_supported_;
    lora_status_.live_scale_supported = lora_supported_;
    lora_status_.mode = "runtime";
    lora_status_.dtype = "bf16";
    return lora_status_;
  }

  // ── Tap Relay Lifecycle ────────────────────────────────────────────────────────────────────

  void on_tap_demand_changed(bool needed) {
    {
      std::lock_guard<std::mutex> tlk(tap_mu_);
      tap_remote_demand_ = needed;
      if (!tap_remote_demand_ && tap_local_gen_demand_ <= 0) {
        tap_stream_abort_.store(true, std::memory_order_release);
      } else {
        tap_stream_abort_.store(false, std::memory_order_release);
      }
    }
    tap_cv_.notify_all();
  }

  void adjust_local_gen_demand(int delta) {
    {
      std::lock_guard<std::mutex> tlk(tap_mu_);
      tap_local_gen_demand_ = std::max(0, tap_local_gen_demand_ + delta);
      if (!tap_remote_demand_ && tap_local_gen_demand_ <= 0) {
        tap_stream_abort_.store(true, std::memory_order_release);
      } else {
        tap_stream_abort_.store(false, std::memory_order_release);
      }
    }
    tap_cv_.notify_all();
  }

  void attach_tap_demand_callback() {
    TapStreamer* ts = nullptr;
    {
      std::lock_guard<std::mutex> tlk(tap_mu_);
      ts = tap_streamer_;
    }
    if (ts) {
      ts->set_demand_callback([this](bool needed) { on_tap_demand_changed(needed); });
    }
  }

  void detach_tap_demand_callback() {
    TapStreamer* ts = nullptr;
    {
      std::lock_guard<std::mutex> tlk(tap_mu_);
      ts = tap_streamer_;
    }
    if (ts) {
      ts->set_demand_callback(nullptr);
    }
  }

  void start_tap_relay_thread() {
    std::lock_guard<std::mutex> tlk(tap_mu_);
    if (tap_thread_.joinable()) return;
    tap_shutdown_ = false;
    tap_stream_abort_.store(false, std::memory_order_release);
    tap_thread_ = std::thread(&FlareBackend::tap_relay_loop, this);
  }

  void stop_tap_relay_thread() {
    {
      std::lock_guard<std::mutex> tlk(tap_mu_);
      tap_shutdown_ = true;
      tap_remote_demand_ = false;
      tap_local_gen_demand_ = 0;
      tap_stream_abort_.store(true, std::memory_order_release);
    }
    tap_cv_.notify_all();
    if (tap_thread_.joinable()) tap_thread_.join();
  }

  void tap_relay_loop() {
    int backoff_ms = 250;
    while (true) {
      {
        std::unique_lock<std::mutex> tlk(tap_mu_);
        tap_cv_.wait(tlk, [&]() {
          return tap_shutdown_ ||
                 (tap_enabled_ && (tap_remote_demand_ || tap_local_gen_demand_ > 0));
        });
        if (tap_shutdown_) break;
        tap_stream_abort_.store(false, std::memory_order_release);
      }

      const auto hc = http_.config();
      const std::string stream_url = hc.admin_url + "/admin/observatory/taps/stream";
      const bool ok = http_.get_framed_stream(
          stream_url,
          [this](const uint8_t* payload, std::size_t len) -> bool {
            if (tap_stream_abort_.load(std::memory_order_acquire)) return false;
            TapStreamer* ts = nullptr;
            {
              std::lock_guard<std::mutex> tlk(tap_mu_);
              ts = tap_streamer_;
            }
            if (ts) ts->emit_raw_packet(std::span<const uint8_t>(payload, len));
            return !tap_stream_abort_.load(std::memory_order_acquire);
          },
          &tap_stream_abort_);

      if (ok) backoff_ms = 250;

      // If still demanded and not shutting down, backoff interruptibly before reconnecting.
      std::unique_lock<std::mutex> tlk(tap_mu_);
      if (tap_shutdown_) break;
      if (tap_enabled_ && (tap_remote_demand_ || tap_local_gen_demand_ > 0)) {
        tap_cv_.wait_for(tlk, std::chrono::milliseconds(backoff_ms), [&]() {
          return tap_shutdown_ || (!tap_remote_demand_ && tap_local_gen_demand_ <= 0);
        });
        backoff_ms = std::min(backoff_ms * 2, 2000);
      }
    }
  }

  mutable std::mutex mu_;
  mutable std::shared_mutex life_mu_;
  mutable std::mutex ctrl_mu_;
  mutable std::mutex tok_cache_mu_;

  ProfileConfig profile_;
  flare::FlareHttpClient http_;
  RSLensPack rs_lens_pack_;

  // Discovered model geometry (defaults match DeepSeek-V4.1-Flash)
  std::string remote_model_id_;
  int num_layers_ = 40;
  int hidden_dim_ = 5120;
  int vocab_size_ = 129280;
  int max_sequence_tokens_ = 1048576;
  int proj_batch_capacity_ = 16;
  int probe_max_tokens_ = 512;
  std::vector<int> default_tap_layers_ = {4, 9, 14, 19, 24, 29, 34, 39};
  std::vector<std::string> tap_labels_ = {"L4", "L9", "L14", "L19", "L24", "L29", "L34", "Final"};
  int32_t bos_id_ = 0;
  std::vector<int32_t> eos_ids_ = {1};
  int32_t think_start_id_ = -1;
  int32_t think_end_id_ = -1;
  bool observatory_enabled_ = true;
  bool tap_enabled_ = true;
  bool vision_enabled_ = true;
  bool speculative_enabled_ = true;
  bool lora_supported_ = true;
  int kv_used_tokens_ = 0;
  int kv_max_tokens_ = 0;

  std::atomic<bool> loaded_{false};
  std::atomic<int> active_reqs_{0};
  std::atomic<double> last_prefill_tps_{0.0};
  std::atomic<double> last_decode_tps_{0.0};
  std::string state_str_ = "unloaded";
  std::string last_error_;

  // Overlay & LoRA state (guarded by ctrl_mu_)
  int configured_lora_slot_ = 0;
  int active_lora_slot_ = -1;
  std::string active_lora_name_;
  std::string active_lora_alias_;
  float active_lora_scale_ = 0.0f;
  LoraStatus lora_status_;
  std::vector<SteeringSpec> steering_specs_;
  std::vector<SculptLockSpec> sculpt_locks_;
  LexotomySpec lexotomy_;

  // Cached remote /admin/observatory/info telemetry (2 s TTL)
  mutable std::mutex tel_mu_;
  mutable std::chrono::steady_clock::time_point last_remote_tel_at_{};
  mutable bool has_remote_tel_cache_ = false;
  mutable int cached_remote_active_reqs_ = 0;
  mutable int cached_remote_kv_used_ = 0;
  mutable int cached_remote_kv_max_ = 0;
  mutable std::size_t cached_remote_lora_vram_ = 0;
  mutable bool cached_remote_lora_present_ = false;
  mutable std::string cached_remote_lora_name_;
  mutable float cached_remote_lora_scale_ = 0.0f;

  // Cached special / SelfIE tokens & token-text LRU
  bool special_tokens_primed_ = false;
  std::vector<int32_t> user_tag_ids_;
  std::vector<int32_t> assistant_tag_ids_;
  std::vector<int32_t> newline_ids_;
  bool selfie_prompt_primed_ = false;
  std::vector<int32_t> selfie_prefix_ids_;
  std::vector<int32_t> selfie_suffix_ids_;
  int32_t selfie_placeholder_id_ = 1;
  int32_t selfie_nl_id_ = -1;
  mutable std::unordered_map<int32_t, std::string> token_text_cache_;

  // Lazy history for branch_steer
  bool has_last_generation_ = false;
  bool last_history_tokenized_ = false;
  Prompt last_prompt_;
  std::string last_full_reasoning_;
  std::string last_full_text_;
  std::vector<int32_t> last_prompt_ids_;
  std::vector<int32_t> last_gen_ids_;
  SamplingParams last_sampling_;

  // Zero-tax tap relay state
  std::mutex tap_mu_;
  std::condition_variable tap_cv_;
  TapStreamer* tap_streamer_ = nullptr;
  bool tap_shutdown_ = false;
  bool tap_remote_demand_ = false;
  int tap_local_gen_demand_ = 0;
  std::atomic<bool> tap_stream_abort_{false};
  std::thread tap_thread_;
};

}  // namespace

std::unique_ptr<ModelBackend> create_flare_backend(const ProfileConfig& cfg) {
  return std::make_unique<FlareBackend>(cfg);
}

}  // namespace autobrane
