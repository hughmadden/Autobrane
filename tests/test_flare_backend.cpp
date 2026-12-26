#undef NDEBUG
#include "autobrane/backend.h"
#include "autobrane/config.h"
#include "autobrane/hardware.h"
#include "autobrane/lora.h"
#include "core/safetensors.h"
#include "core/tap_stream.h"
#include "models/flare_remote/flare_backend.h"
#include "models/flare_remote/flare_http.h"
#include "serve/server.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace autobrane;
using json = nlohmann::json;

namespace {

uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

std::string b64_encode(const uint8_t* data, std::size_t len) {
  static constexpr char kTab[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  for (std::size_t i = 0; i < len; i += 3) {
    const uint32_t a = data[i];
    const uint32_t b = (i + 1 < len) ? data[i + 1] : 0;
    const uint32_t c = (i + 2 < len) ? data[i + 2] : 0;
    const uint32_t tri = (a << 16) | (b << 8) | c;
    out.push_back(kTab[(tri >> 18) & 63]);
    out.push_back(kTab[(tri >> 12) & 63]);
    out.push_back((i + 1 < len) ? kTab[(tri >> 6) & 63] : '=');
    out.push_back((i + 2 < len) ? kTab[tri & 63] : '=');
  }
  return out;
}

std::string build_framed_binary(const json& hdr, const std::vector<float>& payload_a,
                                const std::vector<float>& payload_b = {}) {
  const std::string hdr_str = hdr.dump();
  const uint32_t hlen = static_cast<uint32_t>(hdr_str.size());
  std::string out;
  out.resize(4 + hdr_str.size() + (payload_a.size() + payload_b.size()) * sizeof(float));
  out[0] = static_cast<char>(hlen & 0xFFu);
  out[1] = static_cast<char>((hlen >> 8) & 0xFFu);
  out[2] = static_cast<char>((hlen >> 16) & 0xFFu);
  out[3] = static_cast<char>((hlen >> 24) & 0xFFu);
  std::memcpy(out.data() + 4, hdr_str.data(), hdr_str.size());
  std::size_t off = 4 + hdr_str.size();
  if (!payload_a.empty()) {
    std::memcpy(out.data() + off, payload_a.data(), payload_a.size() * sizeof(float));
    off += payload_a.size() * sizeof(float);
  }
  if (!payload_b.empty()) {
    std::memcpy(out.data() + off, payload_b.data(), payload_b.size() * sizeof(float));
  }
  return out;
}

std::vector<uint8_t> make_itap_packet(TapPhase phase, int num_taps, int hidden_dim, uint32_t seq,
                                      int32_t token_id, int32_t pos, float fill_val = 0.5f) {
  TapHeaderV1 hdr{};
  hdr.magic = 0x50415449u;
  hdr.version = 1;
  hdr.phase = static_cast<uint16_t>(phase);
  hdr.num_taps = static_cast<uint16_t>(phase == TapPhase::Idle ? 0 : num_taps);
  hdr.hidden_dim = static_cast<uint16_t>(phase == TapPhase::Idle ? 0 : hidden_dim);
  hdr.seq = seq;
  hdr.token_id = token_id;
  hdr.pos = pos;
  hdr.spec_accepted = 1;  // accepted draft count (emitted - 1)
  hdr.spec_width = 2;     // lane.tokens - 1
  hdr.reserved = pack_tap_meta(0.7f, false, 0.0f);
  hdr.timestamp_us = 1000ULL + seq * 100ULL;

  const std::size_t elems =
      (phase == TapPhase::Idle) ? 0 : static_cast<std::size_t>(num_taps) * hidden_dim;
  std::vector<uint8_t> pkt(sizeof(TapHeaderV1) + elems * 2);
  std::memcpy(pkt.data(), &hdr, sizeof(hdr));
  auto* bf = reinterpret_cast<uint16_t*>(pkt.data() + sizeof(hdr));
  const uint16_t v = f32_to_bf16(fill_val);
  for (std::size_t i = 0; i < elems; ++i) bf[i] = v;
  return pkt;
}

std::vector<uint8_t> make_itok_packet(TapPhase phase, int32_t pos,
                                      const std::vector<int32_t>& tids) {
  TapTokenHeaderV1 hdr{};
  hdr.magic = 0x4B4F5449u;
  hdr.version = 1;
  hdr.phase = static_cast<uint16_t>(phase);
  hdr.num_tokens = static_cast<uint16_t>(tids.size());
  hdr.reserved = 0;
  hdr.pos = pos;
  hdr.timestamp_us = 2000ULL;

  std::vector<uint8_t> pkt(sizeof(TapTokenHeaderV1) + tids.size() * sizeof(int32_t));
  std::memcpy(pkt.data(), &hdr, sizeof(hdr));
  if (!tids.empty()) {
    std::memcpy(pkt.data() + sizeof(hdr), tids.data(), tids.size() * sizeof(int32_t));
  }
  return pkt;
}

class MockFlareServer {
 public:
  static constexpr int kL = 8;
  static constexpr int kH = 16;
  static constexpr int kV = 32;

  MockFlareServer() {
    init_vocab();
    register_routes();
    port_ = svr_.bind_to_any_port("127.0.0.1");
    assert(port_ > 0);
    thread_ = std::thread([this]() { svr_.listen_after_bind(); });
    // Wait until accepting connections
    httplib::Client cli("127.0.0.1", port_);
    for (int i = 0; i < 40; ++i) {
      if (auto r = cli.Get("/v1/models"); r && r->status == 200) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  }

  ~MockFlareServer() { stop(); }

  void stop() {
    {
      std::lock_guard<std::mutex> lk(tap_mu_);
      tap_shutdown_ = true;
    }
    tap_cv_.notify_all();
    svr_.stop();
    if (thread_.joinable()) thread_.join();
  }

  std::string base_url() const { return "http://127.0.0.1:" + std::to_string(port_); }

  void push_tap_packet(const std::vector<uint8_t>& raw_pkt) {
    std::vector<uint8_t> framed(4 + raw_pkt.size());
    const uint32_t plen = static_cast<uint32_t>(raw_pkt.size());
    framed[0] = static_cast<uint8_t>(plen & 0xFFu);
    framed[1] = static_cast<uint8_t>((plen >> 8) & 0xFFu);
    framed[2] = static_cast<uint8_t>((plen >> 16) & 0xFFu);
    framed[3] = static_cast<uint8_t>((plen >> 24) & 0xFFu);
    std::memcpy(framed.data() + 4, raw_pkt.data(), raw_pkt.size());
    {
      std::lock_guard<std::mutex> lk(tap_mu_);
      tap_queue_.push_back(std::move(framed));
    }
    tap_cv_.notify_all();
  }

  // Observable state for assertions
  std::atomic<bool> vision_enabled{true};
  std::atomic<bool> speculative_enabled{false};
  std::atomic<bool> strict_aliases{false};
  std::atomic<bool> reject_alias_on_lora_post{false};
  std::atomic<int> active_tap_streams{0};
  std::atomic<int> total_tap_stream_opens{0};
  std::atomic<int> tokenize_calls{0};
  std::atomic<int> render_chat_calls{0};
  std::atomic<int> extract_calls{0};
  std::atomic<int> detokenize_calls{0};
  std::atomic<int> project_calls{0};
  std::atomic<int> decisions_calls{0};
  std::atomic<int> decisions_null_calls{0};
  std::atomic<int> lora_post_calls{0};
  std::atomic<int> lora_patch_calls{0};
  std::atomic<int> lora_delete_calls{0};
  std::atomic<int> steering_calls{0};
  std::atomic<int> lexotomy_calls{0};

  mutable std::mutex state_mu;
  std::string expected_v1_auth;
  std::string expected_admin_auth;
  std::vector<std::string> seen_v1_auths;
  std::vector<std::string> seen_admin_auths;
  std::string info_model_id = "deepseek-v4.1-flash";
  std::vector<std::string> served_v1_models = {"deepseek-v4.1-flash"};
  std::map<std::string, float> dynamic_lora_aliases;
  json last_chat_req;
  json last_steering_req;
  json last_lexotomy_req;
  json last_branch_req;
  std::string last_lora_multipart_name;
  std::string last_lora_multipart_alias;
  int last_lora_multipart_slot = -1;
  float last_lora_multipart_scale = 0.0f;
  bool last_lora_had_safetensors = false;
  bool last_lora_had_config = false;
  std::map<std::string, json> loaded_loras;

 private:
  void init_vocab() {
    id_to_tok_.resize(kV);
    const std::vector<std::string> base = {
        "<bos>", "<eos>", "<think>", "</think>", "<｜User｜>", "<｜Assistant｜>", "\n", "X",
        " ->",   "Yes",   " Yes",    "yes",      " yes",       "YES",             " YES", "No",
        " No",   "no",    " no",     "NO",       " NO",        "A",               " A",   "B",
        " B",    "C",     " C",      "hello",    "world",      "cat",             "dog",  "feline"};
    for (int i = 0; i < kV; ++i) {
      id_to_tok_[i] = base[static_cast<std::size_t>(i)];
      tok_to_id_[id_to_tok_[i]] = i;
    }
  }

  std::vector<int32_t> tokenize_simple(const std::string& text, bool add_bos) const {
    std::vector<int32_t> ids;
    if (add_bos) ids.push_back(0);
    auto it = tok_to_id_.find(text);
    if (it != tok_to_id_.end()) {
      ids.push_back(it->second);
      return ids;
    }
    // Simple deterministic word/char tokenizer mapping into 7..31
    std::size_t i = 0;
    while (i < text.size()) {
      if (text.compare(i, 12, "<｜User｜>") == 0) {
        ids.push_back(4);
        i += 12;
        continue;
      }
      if (text.compare(i, 17, "<｜Assistant｜>") == 0) {
        ids.push_back(5);
        i += 17;
        continue;
      }
      if (text[i] == '\n') {
        ids.push_back(6);
        ++i;
        continue;
      }
      std::size_t j = i;
      while (j < text.size() && text[j] != ' ' && text[j] != '\n') ++j;
      const std::string w = text.substr(i, j - i);
      if (!w.empty()) {
        auto wit = tok_to_id_.find(w);
        if (wit != tok_to_id_.end()) {
          ids.push_back(wit->second);
        } else {
          uint32_t h = 2166136261u;
          for (unsigned char c : w) h = (h ^ c) * 16777619u;
          ids.push_back(static_cast<int32_t>(7 + (h % (kV - 7))));
        }
      }
      i = (j < text.size() && text[j] == ' ') ? (j + 1) : j;
    }
    if (ids.empty()) ids.push_back(27);
    return ids;
  }

  bool check_auth(const httplib::Request& req, httplib::Response& res, bool is_admin) {
    const std::string got = req.get_header_value("Authorization");
    std::string expected;
    {
      std::lock_guard<std::mutex> lk(state_mu);
      if (is_admin) {
        seen_admin_auths.push_back(got);
        expected = expected_admin_auth;
      } else {
        seen_v1_auths.push_back(got);
        expected = expected_v1_auth;
      }
    }
    if (!expected.empty() && got != expected) {
      res.status = 401;
      res.set_content(R"({"error":{"message":"unauthorized"}})", "application/json");
      return false;
    }
    return true;
  }

  void register_routes() {
    svr_.Get("/v1/models", [this](const httplib::Request& req, httplib::Response& res) {
      if (!check_auth(req, res, /*is_admin=*/false)) return;
      json data = json::array();
      {
        std::lock_guard<std::mutex> lk(state_mu);
        for (const auto& id : served_v1_models) {
          data.push_back({{"id", id}});
        }
        for (const auto& [alias, _] : dynamic_lora_aliases) {
          data.push_back({{"id", alias}});
        }
      }
      res.set_content(json({{"object", "list"}, {"data", std::move(data)}}).dump(),
                      "application/json");
    });

    svr_.Get("/admin/observatory/info", [this](const httplib::Request& req, httplib::Response& res) {
      if (!check_auth(req, res, /*is_admin=*/true)) return;
      json lora_arr = json::array();
      std::string mid;
      {
        std::lock_guard<std::mutex> lk(state_mu);
        mid = info_model_id;
        for (const auto& [_, val] : loaded_loras) lora_arr.push_back(val);
      }
      const json info = {
          {"model_id", mid},
          {"hidden_dim", kH},
          {"num_layers", kL},
          {"vocab_size", kV},
          {"world_size", 1},
          // Mirror Flare's 7->8 pattern (here 3 intermediate layers + Final = 4 live taps)
          {"tap_layers", {1, 3, 5}},
          {"tap_labels", {"L1", "L3", "L5", "Final"}},
          {"num_live_taps", 4},
          {"bos_id", 0},
          {"eos_ids", {1}},
          {"think_start_id", 2},
          {"think_end_id", 3},
          {"observatory_enabled", true},
          {"tap_enabled", true},
          {"probe_enabled", true},
          {"patch_enabled", true},
          {"projection_enabled", true},
          {"proj_batch_capacity", 4},
          {"probe_max_tokens", 64},
          {"logprob_token_id_capacity", 16},
          {"scored_prefill_enabled", true},
          {"vision_enabled", vision_enabled.load()},
          {"speculative_enabled", speculative_enabled.load()},
          {"max_sequence_tokens", 131072},
          {"request_capacity", 16},
          {"tap_subscribers", active_tap_streams.load()},
          {"vram_bytes", 1048576},
          {"active_requests", 0},
          {"kv_used_tokens", 512},
          {"kv_max_tokens", 65536},
          {"overlays",
           {{"loras",
             {{"supported", true},
              {"num_slots", 4},
              {"vram_bytes", 4096},
              {"loras", std::move(lora_arr)}}},
            {"steering", {{"supported", true}, {"active", false}}},
            {"lexotomy", {{"supported", true}, {"count", 0}}}}},
      };
      res.set_content(info.dump(), "application/json");
    });

    svr_.Post("/v1/chat/completions", [this](const httplib::Request& req, httplib::Response& res) {
      if (!check_auth(req, res, /*is_admin=*/false)) return;
      const json body = json::parse(req.body);
      assert(body.value("stream", false) == true);
      if (strict_aliases.load(std::memory_order_acquire)) {
        const std::string req_model = body.value("model", "");
        bool known = false;
        {
          std::lock_guard<std::mutex> lk(state_mu);
          if (std::find(served_v1_models.begin(), served_v1_models.end(), req_model) !=
              served_v1_models.end()) {
            known = true;
          } else if (dynamic_lora_aliases.find(req_model) != dynamic_lora_aliases.end()) {
            known = true;
          }
        }
        if (!known) {
          res.status = 404;
          res.set_content(R"({"error":{"message":"unknown model alias"}})", "application/json");
          return;
        }
        if (body.contains("core_parameters")) {
          res.status = 400;
          res.set_content(
              R"({"error":{"message":"core_parameters are locked on this model alias"}})",
              "application/json");
          return;
        }
      }
      {
        std::lock_guard<std::mutex> lk(state_mu);
        last_chat_req = body;
      }
      const std::string dumped = body.dump();
      const bool slow_cancel = (dumped.find("SLOW_CANCEL") != std::string::npos);

      res.set_chunked_content_provider(
          "text/event-stream",
          [slow_cancel, step = 0](std::size_t, httplib::DataSink& sink) mutable -> bool {
            if (slow_cancel) {
              if (step >= 50) {
                const std::string done = "data: [DONE]\n\n";
                sink.write(done.data(), done.size());
                sink.done();
                return false;
              }
              std::this_thread::sleep_for(std::chrono::milliseconds(30));
              const json c = {{"choices",
                               {{{"index", 0},
                                 {"delta", {{"content", "tok" + std::to_string(step) + " "}}},
                                 {"finish_reason", nullptr}}}}};
              const std::string line = "data: " + c.dump() + "\n\n";
              ++step;
              return sink.write(line.data(), line.size());
            }
            const std::vector<std::string> events = {
                "data: " + json({{"choices",
                                  {{{"index", 0},
                                    {"delta", {{"reasoning_content", "plan "}}},
                                    {"finish_reason", nullptr}}}}}).dump() + "\n\n",
                "data: " + json({{"choices",
                                  {{{"index", 0},
                                    {"delta", {{"reasoning_content", "ok"}}},
                                    {"finish_reason", nullptr}}}}}).dump() + "\n\n",
                "data: " + json({{"choices",
                                  {{{"index", 0},
                                    {"delta", {{"content", "hello "}}},
                                    {"finish_reason", nullptr}}}}}).dump() + "\n\n",
                "data: " + json({{"choices",
                                  {{{"index", 0},
                                    {"delta", {{"content", "world"}}},
                                    {"finish_reason", "stop"}}}},
                                 {"usage",
                                  {{"prompt_tokens", 12},
                                   {"completion_tokens", 4},
                                   {"prompt_tokens_details", {{"cached_tokens", 5}}}}}}).dump() +
                    "\n\n",
                "data: [DONE]\n\n",
            };
            for (const auto& ev : events) {
              if (!sink.write(ev.data(), ev.size())) return false;
            }
            sink.done();
            return false;
          });
    });

    svr_.Post("/v1/completions", [](const httplib::Request& req, httplib::Response& res) {
      const json body = json::parse(req.body);
      assert(body.value("stream", false) == true);
      res.set_chunked_content_provider(
          "text/event-stream", [](std::size_t, httplib::DataSink& sink) -> bool {
            const std::string ev =
                "data: " +
                json({{"choices", {{{"index", 0}, {"text", "raw reply"}, {"finish_reason", "stop"}}}},
                      {"usage", {{"prompt_tokens", 4}, {"completion_tokens", 2}}}})
                    .dump() +
                "\n\ndata: [DONE]\n\n";
            sink.write(ev.data(), ev.size());
            sink.done();
            return false;
          });
    });

    svr_.Post("/admin/observatory/tokenize", [this](const httplib::Request& req, httplib::Response& res) {
      ++tokenize_calls;
      const json body = json::parse(req.body);
      const std::string text = body.at("text").get<std::string>();
      const bool add_bos = body.value("add_bos", false);
      res.set_content(json({{"token_ids", tokenize_simple(text, add_bos)}}).dump(),
                      "application/json");
    });

    svr_.Post("/admin/observatory/detokenize",
              [this](const httplib::Request& req, httplib::Response& res) {
                ++detokenize_calls;
                const json body = json::parse(req.body);
                const auto ids = body.at("token_ids").get<std::vector<int32_t>>();
                const bool per_token = body.value("per_token", false);
                std::string joined;
                json pieces = json::array();
                for (int32_t id : ids) {
                  const std::string s =
                      (id >= 0 && id < kV) ? id_to_tok_[static_cast<std::size_t>(id)] : "?";
                  joined += s;
                  if (per_token) pieces.push_back(s);
                }
                res.set_content(json({{"text", joined}, {"pieces", std::move(pieces)}}).dump(),
                                "application/json");
              });

    svr_.Post("/admin/observatory/render_chat",
              [this](const httplib::Request& req, httplib::Response& res) {
                ++render_chat_calls;
                const json body = json::parse(req.body);
                std::string combined;
                for (const auto& m : body.at("messages")) {
                  if (m.contains("content") && m["content"].is_string()) {
                    combined += m["content"].get<std::string>() + " ";
                  }
                }
                const auto ids = tokenize_simple(combined, true);
                res.set_content(
                    json({{"token_ids", ids}, {"text", combined}, {"in_thinking", false}}).dump(),
                    "application/json");
              });

    svr_.Post("/admin/observatory/decisions",
              [this](const httplib::Request& req, httplib::Response& res) {
                ++decisions_calls;
                const json body = json::parse(req.body);
                const auto prefix = body.value("prefix_ids", std::vector<int32_t>{});
                // Detect null-context call ("N/A" hashed differently from real input; also shorter)
                std::string decoded;
                for (int32_t id : prefix) {
                  if (id >= 0 && id < kV) decoded += id_to_tok_[static_cast<std::size_t>(id)];
                }
                if (prefix.size() <= 14) ++decisions_null_calls;

                json q_out = json::array();
                for (const auto& q : body.at("questions")) {
                  const auto opts = q.at("option_token_ids");
                  std::vector<float> logits(opts.size(), -3.0f);
                  if (!logits.empty()) logits[0] = (prefix.size() <= 14) ? -0.8f : -0.1f;
                  if (logits.size() > 1) logits[1] = (prefix.size() <= 14) ? -0.6f : -2.5f;
                  q_out.push_back({
                      {"option_logits", logits},
                      {"full_logsumexp", 0.0f},
                      {"suffix_tokens", q.value("suffix_ids", std::vector<int32_t>{}).size()},
                  });
                }
                res.set_content(json({{"questions", std::move(q_out)},
                                      {"prefix_tokens", prefix.size()},
                                      {"reused_prefix_tokens", prefix.size() / 2},
                                      {"questions_ms", 1.25}})
                                    .dump(),
                                "application/json");
              });

    svr_.Post("/admin/observatory/nll", [](const httplib::Request& req, httplib::Response& res) {
      const json body = json::parse(req.body);
      const auto ids = body.at("token_ids").get<std::vector<int32_t>>();
      const int start_pos = body.value("start_pos", 1);
      const int scored = std::max(0, static_cast<int>(ids.size()) - start_pos);
      res.set_content(json({{"nll", 1.75}, {"scored_tokens", scored}}).dump(), "application/json");
    });

    svr_.Post("/admin/observatory/extract",
              [this](const httplib::Request& req, httplib::Response& res) {
                ++extract_calls;
                const json body = json::parse(req.body);
                const auto layers = body.at("layers").get<std::vector<int>>();
                const std::string pool = body.value("pool", "mean");
                const std::string readout = body.value("readout", "final");
                const int pos_start = body.value("pos_start", 0);

                std::vector<std::vector<int32_t>> lists;
                if (body.contains("token_id_lists")) {
                  lists = body.at("token_id_lists").get<std::vector<std::vector<int32_t>>>();
                } else {
                  for (const auto& p : body.at("prompts").get<std::vector<std::string>>()) {
                    lists.push_back(tokenize_simple(p, true));
                  }
                }

                // Follow Flare observatory post_extract wire layout:
                // - pool == "all_tokens": token-major `[T, num_layers, hidden_dim]` with
                //   `token_ids` and `token_texts` populated in header_json!
                // - pooled modes: `[num_prompts, num_layers, hidden_dim]`.
                std::vector<int> token_counts;
                std::vector<int32_t> all_tids;
                std::vector<std::string> all_texts;
                std::vector<float> out;
                for (std::size_t pi = 0; pi < lists.size(); ++pi) {
                  const int win_len =
                      std::max(1, static_cast<int>(lists[pi].size()) - pos_start);
                  token_counts.push_back(win_len);
                  if (pool == "all_tokens") {
                    for (int t = 0; t < win_len; ++t) {
                      const int32_t tid = lists[pi][static_cast<std::size_t>(pos_start + t)];
                      all_tids.push_back(tid);
                      all_texts.push_back(
                          (tid >= 0 && tid < kV) ? id_to_tok_[static_cast<std::size_t>(tid)] : "?");
                      for (int l : layers) {
                        const int peak_d = (l + t) % kH;
                        for (int d = 0; d < kH; ++d) {
                          // Unique deterministic tag + clear peak at dim `(l + t) % kH`
                          // so LogitLens proves exact token-major (not transposed) indexing!
                          const float base_tag = static_cast<float>(l * 100 + t * 10 + d);
                          out.push_back((d == peak_d) ? (base_tag + 5000.0f) : base_tag);
                        }
                      }
                    }
                  } else {
                    for (int l : layers) {
                      for (int d = 0; d < kH; ++d) {
                        out.push_back(static_cast<float>(pi * 100 + l * 10 + d) * 0.1f);
                      }
                    }
                  }
                }

                json hdr = {
                    {"num_prompts", lists.size()},
                    {"layers", layers},
                    {"pool", pool},
                    {"readout", readout},
                    {"hidden_dim", kH},
                    {"token_counts", token_counts},
                    {"f32_count", out.size()},
                };
                if (pool == "all_tokens") {
                  hdr["token_ids"] = all_tids;
                  hdr["token_texts"] = all_texts;
                }
                res.set_content(build_framed_binary(hdr, out), "application/octet-stream");
              });

    svr_.Post("/admin/observatory/project_logits",
              [this](const httplib::Request& req, httplib::Response& res) {
                ++project_calls;
                const std::size_t row_bytes = kH * sizeof(float);
                assert(req.body.size() > 0 && req.body.size() % row_bytes == 0);
                const std::size_t count = req.body.size() / row_bytes;
                const auto* x = reinterpret_cast<const float*>(req.body.data());

                std::vector<float> logits(count * kV, 0.0f);
                for (std::size_t r = 0; r < count; ++r) {
                  for (int v = 0; v < kV; ++v) {
                    // Deterministic linear readout: token v aligns with dim (v % kH)
                    const int d = v % kH;
                    const float sign = (v < kH) ? 1.0f : -0.5f;
                    logits[r * kV + static_cast<std::size_t>(v)] =
                        sign * x[r * kH + static_cast<std::size_t>(d)];
                  }
                }
                res.set_header("X-Obs-Count", std::to_string(count));
                res.set_header("X-Obs-Vocab", std::to_string(kV));
                res.set_content(reinterpret_cast<const char*>(logits.data()),
                                logits.size() * sizeof(float), "application/octet-stream");
              });

    svr_.Post("/admin/observatory/patched_forward",
              [](const httplib::Request& req, httplib::Response& res) {
                const json body = json::parse(req.body);
                assert(body.value("suppress_steering", false) == true);
                const auto tids = body.at("token_ids").get<std::vector<int32_t>>();
                const int T = static_cast<int>(tids.size());
                const int p_layer = body.value("patch_layer", -1);
                const int p_end = body.value("patch_layer_end", p_layer);
                const int p_pos = body.value("patch_pos", -1);
                const std::string p_mode = body.value("patch_mode", "none");
                const float scale = body.value("scale", 1.0f);
                const auto cap_layers = body.at("capture_layers").get<std::vector<int>>();
                const bool ret_logits = body.value("return_logits", false);
                const int l_pos =
                    body.value("logits_pos", -1) < 0 ? (T - 1) : body.value("logits_pos", T - 1);
                std::vector<float> delta;
                if (body.contains("delta_vec") && body["delta_vec"].is_array()) {
                  delta = body["delta_vec"].get<std::vector<float>>();
                }

                // Known analytical diagonal Jacobian J = diag(3.0, 2.0, 1.0, 0.5, ...)
                auto diag_gain = [](int d) -> float {
                  if (d == 0) return 3.0f;
                  if (d == 1) return 2.0f;
                  if (d == 2) return 1.0f;
                  return 0.25f;
                };

                auto eval_res = [&](int layer, int t) -> std::vector<float> {
                  std::vector<float> h(kH, 0.0f);
                  for (int d = 0; d < kH; ++d) {
                    h[static_cast<std::size_t>(d)] =
                        0.1f * static_cast<float>((t + 1) + d * 0.25f);
                  }
                  if (p_mode != "none" && p_layer >= 0 && layer >= p_layer &&
                      static_cast<int>(delta.size()) == kH && t >= p_pos && p_pos >= 0) {
                    const int active_layers = std::max(1, std::min(layer, p_end) - p_layer + 1);
                    const float causal_decay = 1.0f / static_cast<float>(1 + (t - p_pos));
                    if (p_mode == "additive") {
                      for (int d = 0; d < kH; ++d) {
                        h[static_cast<std::size_t>(d)] +=
                            scale * static_cast<float>(active_layers) * causal_decay *
                            diag_gain(d) * delta[static_cast<std::size_t>(d)];
                      }
                    } else if (p_mode == "directional_ablate") {
                      double dot = 0.0;
                      for (int d = 0; d < kH; ++d) {
                        dot += static_cast<double>(h[static_cast<std::size_t>(d)]) *
                               delta[static_cast<std::size_t>(d)];
                      }
                      if (dot > 0.0) {
                        for (int d = 0; d < kH; ++d) {
                          h[static_cast<std::size_t>(d)] -=
                              static_cast<float>(scale * dot) * delta[static_cast<std::size_t>(d)];
                        }
                      }
                    }
                  }
                  return h;
                };

                std::vector<float> residuals;
                residuals.reserve(cap_layers.size() * static_cast<std::size_t>(T) * kH);
                for (int l : cap_layers) {
                  for (int t = 0; t < T; ++t) {
                    const auto h = eval_res(l, t);
                    residuals.insert(residuals.end(), h.begin(), h.end());
                  }
                }

                std::vector<float> logits;
                if (ret_logits) {
                  const auto h = eval_res(kL - 1, l_pos);
                  logits.resize(kV, 0.0f);
                  for (int v = 0; v < kV; ++v) {
                    const float sign = (v < kH) ? 1.0f : -0.5f;
                    logits[static_cast<std::size_t>(v)] =
                        sign * h[static_cast<std::size_t>(v % kH)];
                  }
                }

                const json hdr = {
                    {"hidden_dim", kH},
                    {"vocab_size", kV},
                    {"num_tokens", T},
                    {"captured_layers", cap_layers},
                    {"readout", "final"},
                    {"return_logits", ret_logits},
                    {"logits_pos", l_pos},
                    {"residuals_f32_count", residuals.size()},
                    {"logits_f32_count", logits.size()},
                };
                res.set_content(build_framed_binary(hdr, residuals, logits),
                                "application/octet-stream");
              });

    svr_.Post("/admin/observatory/patchscope",
              [](const httplib::Request& req, httplib::Response& res) {
                const json body = json::parse(req.body);
                assert(body.at("residual").size() == kH);
                assert(body.value("suppress_steering", false) == true);
                assert(std::fabs(body.value("patch_scale", 0.0f) - 1.4f) < 1e-4f);
                res.set_content(json({{"token_ids", {29, 31}},
                                      {"text", "  Domestic feline.\n-> ignored"},
                                      {"latency_ms", 4.2}})
                                    .dump(),
                                "application/json");
              });

    svr_.Post("/admin/steering", [this](const httplib::Request& req, httplib::Response& res) {
      if (!check_auth(req, res, /*is_admin=*/true)) return;
      ++steering_calls;
      const json body = json::parse(req.body);
      // Verify exact overlays.rs schema keys (no unknown keys!)
      for (const auto& [k, _] : body.items()) {
        assert(k == "ablations" || k == "additives" || k == "clear");
      }
      {
        std::lock_guard<std::mutex> lk(state_mu);
        last_steering_req = body;
      }
      res.set_content(json({{"supported", true}, {"active", !body.value("clear", false)}}).dump(),
                      "application/json");
    });

    svr_.Post("/admin/lexotomy", [this](const httplib::Request& req, httplib::Response& res) {
      if (!check_auth(req, res, /*is_admin=*/true)) return;
      ++lexotomy_calls;
      const json body = json::parse(req.body);
      for (const auto& [k, _] : body.items()) {
        assert(k == "entries" || k == "biases" || k == "clear");
      }
      {
        std::lock_guard<std::mutex> lk(state_mu);
        last_lexotomy_req = body;
      }
      res.set_content(json({{"supported", true}, {"count", body.value("entries", json::array()).size()}})
                          .dump(),
                      "application/json");
    });

    svr_.Post("/admin/observatory/branch_steer",
              [this](const httplib::Request& req, httplib::Response& res) {
                const json body = json::parse(req.body);
                {
                  std::lock_guard<std::mutex> lk(state_mu);
                  last_branch_req = body;
                }
                const int bpos = static_cast<int>(body.at("prefix_ids").size());
                // Encode 2 tokens x 4 taps x 16 dims BF16 = 128 BF16 values = 256 bytes
                std::vector<uint8_t> bf_bytes(2 * 4 * kH * 2);
                for (std::size_t i = 0; i < 2 * 4 * kH; ++i) {
                  const uint16_t b = f32_to_bf16(static_cast<float>(i % 8) * 0.25f);
                  bf_bytes[2 * i] = static_cast<uint8_t>(b & 0xFFu);
                  bf_bytes[2 * i + 1] = static_cast<uint8_t>((b >> 8) & 0xFFu);
                }
                res.set_content(json({{"branch_pos", bpos},
                                      {"token_ids", {27, 28}},
                                      {"text", "branched output"},
                                      {"reasoning", "branch thought"},
                                      {"num_taps", 4},
                                      {"hidden_dim", kH},
                                      {"taps_b64", b64_encode(bf_bytes.data(), bf_bytes.size())}})
                                    .dump(),
                                "application/json");
              });

    svr_.Get("/admin/loras", [this](const httplib::Request& req, httplib::Response& res) {
      if (!check_auth(req, res, /*is_admin=*/true)) return;
      json arr = json::array();
      {
        std::lock_guard<std::mutex> lk(state_mu);
        for (const auto& [_, val] : loaded_loras) arr.push_back(val);
      }
      res.set_content(json({{"supported", true}, {"num_slots", 4}, {"loras", std::move(arr)}}).dump(),
                      "application/json");
    });

    svr_.Post("/admin/loras", [this](const httplib::Request& req, httplib::Response& res) {
      if (!check_auth(req, res, /*is_admin=*/true)) return;
      ++lora_post_calls;
      assert(req.is_multipart_form_data());
      assert(req.form.has_field("name"));
      assert(req.form.has_field("scale"));
      assert(req.form.has_file("safetensors"));
      // Ensure Flare's strict field name ("scale", never "default_scale")!
      assert(!req.form.has_field("default_scale"));

      const std::string name = req.form.get_field("name");
      const int slot = req.form.has_field("slot") ? std::stoi(req.form.get_field("slot")) : 0;
      const float scale = std::stof(req.form.get_field("scale"));
      const std::string alias = req.form.has_field("alias") ? req.form.get_field("alias") : "";
      const auto sf = req.form.get_file("safetensors");

      if (!alias.empty() && reject_alias_on_lora_post.load(std::memory_order_acquire)) {
        res.status = 400;
        res.set_content(
            R"({"error":{"message":"publishing a LoRA model alias requires lora_slot and lora_scale in ModelContract.core_parameters"}})",
            "application/json");
        return;
      }

      json summary = {
          {"name", name},
          {"slot", slot},
          {"scale", scale},
          {"alias", alias.empty() ? json(nullptr) : json(alias)},
          {"max_rank", 16},
          {"active_tensor_bytes", sf.content.size()},
          {"active_projections", {"wq_a", "wo_b", "shared_w1"}},
      };
      {
        std::lock_guard<std::mutex> lk(state_mu);
        last_lora_multipart_name = name;
        last_lora_multipart_alias = alias;
        last_lora_multipart_slot = slot;
        last_lora_multipart_scale = scale;
        last_lora_had_safetensors = !sf.content.empty();
        last_lora_had_config = req.form.has_file("adapter_config");
        loaded_loras[name] = summary;
        if (!alias.empty()) dynamic_lora_aliases[alias] = scale;
      }
      res.status = 201;
      res.set_content(summary.dump(), "application/json");
    });

    svr_.Patch(R"(/admin/loras/([^/]+))",
               [this](const httplib::Request& req, httplib::Response& res) {
                 ++lora_patch_calls;
                 const std::string name = req.matches[1];
                 const json body = json::parse(req.body);
                 assert(body.contains("scale"));
                 assert(!body.contains("default_scale"));
                 const float scale = body.at("scale").get<float>();
                 json summary;
                 {
                   std::lock_guard<std::mutex> lk(state_mu);
                   auto it = loaded_loras.find(name);
                   if (it == loaded_loras.end()) {
                     res.status = 404;
                     res.set_content(R"({"error":{"message":"not found"}})", "application/json");
                     return;
                   }
                   it->second["scale"] = scale;
                   if (it->second.contains("alias") && it->second["alias"].is_string()) {
                     dynamic_lora_aliases[it->second["alias"].get<std::string>()] = scale;
                   }
                   summary = it->second;
                 }
                 res.set_content(summary.dump(), "application/json");
               });

    svr_.Delete(R"(/admin/loras/([^/]+))",
                [this](const httplib::Request& req, httplib::Response& res) {
                  if (!check_auth(req, res, /*is_admin=*/true)) return;
                  ++lora_delete_calls;
                  const std::string name = req.matches[1];
                  {
                    std::lock_guard<std::mutex> lk(state_mu);
                    auto it = loaded_loras.find(name);
                    if (it != loaded_loras.end() && it->second.contains("alias") &&
                        it->second["alias"].is_string()) {
                      dynamic_lora_aliases.erase(it->second["alias"].get<std::string>());
                    }
                    loaded_loras.erase(name);
                  }
                  res.set_content(json({{"deleted", name}, {"slot", 0}}).dump(), "application/json");
                });

    svr_.Get("/admin/observatory/taps/stream",
             [this](const httplib::Request& req, httplib::Response& res) {
               if (!check_auth(req, res, /*is_admin=*/true)) return;
               active_tap_streams.fetch_add(1, std::memory_order_acq_rel);
               total_tap_stream_opens.fetch_add(1, std::memory_order_acq_rel);
               res.set_header("Cache-Control", "no-cache");
               res.set_chunked_content_provider(
                   "application/octet-stream",
                   [this](std::size_t, httplib::DataSink& sink) -> bool {
                     std::vector<uint8_t> frame;
                     {
                       std::unique_lock<std::mutex> lk(tap_mu_);
                       tap_cv_.wait_for(lk, std::chrono::milliseconds(40), [&]() {
                         return tap_shutdown_ || !tap_queue_.empty();
                       });
                       if (tap_shutdown_) {
                         sink.done();
                         return false;
                       }
                       if (!tap_queue_.empty()) {
                         frame = std::move(tap_queue_.front());
                         tap_queue_.pop_front();
                       }
                     }
                     if (frame.empty()) return sink.is_writable();
                     return sink.write(reinterpret_cast<const char*>(frame.data()), frame.size());
                   },
                   [this](bool) {
                     active_tap_streams.fetch_sub(1, std::memory_order_acq_rel);
                   });
             });
  }

  httplib::Server svr_;
  int port_ = 0;
  std::thread thread_;
  std::vector<std::string> id_to_tok_;
  std::map<std::string, int32_t> tok_to_id_;

  std::mutex tap_mu_;
  std::condition_variable tap_cv_;
  std::deque<std::vector<uint8_t>> tap_queue_;
  bool tap_shutdown_ = false;
};

std::filesystem::path create_test_lora(const std::filesystem::path& dir, const std::string& name) {
  const auto adir = dir / name;
  std::filesystem::create_directories(adir);
  {
    std::ofstream ofs(adir / "adapter_config.json");
    ofs << R"({"peft_type":"LORA","base_model_name_or_path":"deepseek-ai/DeepSeek-V4.1-Flash","r":16,"lora_alpha":32,"use_rslora":false})";
  }
  std::vector<float> weights(32, 0.25f);
  SafetensorsWriter sw;
  sw.add_tensor("model.layers.0.self_attn.q_a_proj.lora_A.weight", "F32", {4, 8},
                std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(weights.data()),
                                         weights.size() * sizeof(float)));
  sw.write_atomic(adir / "adapter_model.safetensors");
  return adir;
}

ProfileConfig make_flare_profile(const std::string& url) {
  ProfileConfig p;
  p.id = "deepseek";
  p.family = "flare_deepseek_v4";
  p.display_name = "DeepSeek-V4.1";
  p.model_id = "deepseek-v4.1-flash";
  p.extra["flare_url"] = url;
  p.extra["flare_admin_url"] = url;
  p.extra["flare_lora_slot"] = "0";
  return p;
}

HardwareInventory make_cpu_only_hw() {
  HardwareInventory hw;
  hw.host_ram_total_bytes = 32ULL << 30;
  hw.host_ram_avail_bytes = 24ULL << 30;
  hw.cpu_threads = 4;
  hw.primary_device = -1;
  hw.sidecar_device = -1;
  assert(!hw.has_primary_gpu());
  return hw;
}

void test_1_lifecycle_and_registry(MockFlareServer& mock) {
  register_builtin_backends();
  assert(BackendRegistry::instance().has_family("flare_deepseek_v4"));
  assert(BackendRegistry::instance().has_family("flare"));
  assert(lora_family_compatible("deepseek_v4", "flare_deepseek_v4"));
  assert(lora_family_compatible("deepseek_v4", "flare"));
  assert(!lora_family_compatible("qwen4", "flare_deepseek_v4"));

  const auto prof = make_flare_profile(mock.base_url());
  const auto hw = make_cpu_only_hw();
  auto backend = BackendRegistry::instance().create(prof);
  assert(backend != nullptr);
  assert(!backend->uses_local_gpu());

  const auto bud = backend->plan_budget(prof, hw);
  assert(bud.fits);
  assert(bud.primary_vram_required_bytes == 0);
  assert(bud.sidecar_vram_required_bytes == 0);

  double last_prog = 0.0;
  backend->load(prof, hw, [&](double f, const std::string&) { last_prog = f; });
  assert(backend->is_loaded());
  assert(last_prog >= 0.99);

  const auto mi = backend->info();
  assert(mi.num_layers == MockFlareServer::kL);
  assert(mi.hidden_dim == MockFlareServer::kH);
  assert(mi.vocab_size == MockFlareServer::kV);
  assert(mi.default_tap_layers == std::vector<int>({1, 3, 5, 7}));
  assert(mi.tap_labels == std::vector<std::string>({"L1", "L3", "L5", "Final"}));
  assert((mi.caps & kCapLora) != 0);
  assert((mi.caps & kCapVision) != 0);
  assert((mi.caps & kCapSpeculative) == 0);  // Mirrors mock.speculative_enabled == false
  assert((mi.caps & kCapJacobianLens) != 0);

  // Verify speculative_enabled=true toggles kCapSpeculative on reload
  mock.speculative_enabled.store(true);
  backend->unload();
  backend->load(prof, hw);
  assert((backend->info().caps & kCapSpeculative) != 0);

  const auto tel = backend->telemetry();
  assert(tel.loaded);
  assert(tel.primary_vram_used_bytes == 0);
  assert(tel.kv_used_tokens == 512 && tel.kv_max_tokens == 65536);

  backend->unload();
  assert(!backend->is_loaded());
  std::cout << "[PASS] 1. FlareBackend lifecycle, 0 B VRAM budget, CPU-only load/telemetry/unload\n";
}

void test_2_sse_generate_and_cancel(MockFlareServer& mock) {
  auto backend = create_flare_backend(make_flare_profile(mock.base_url()));
  backend->load(make_flare_profile(mock.base_url()), make_cpu_only_hw());

  Prompt p;
  p.messages_json = R"([{"role":"user","content":"hello world"}])";
  p.enable_thinking = true;
  p.reasoning_effort = "high";
  GenerateParams gp;
  gp.max_new_tokens = 32;
  gp.sampling.temperature = 0.6f;

  const int tok_before = mock.tokenize_calls.load();
  const int rchat_before = mock.render_chat_calls.load();
  std::string got_r, got_c;
  std::atomic<bool> cancel{false};
  const auto st = backend->generate(
      p, gp,
      [&](const TokenDelta& d) {
        got_r += d.reasoning_text;
        got_c += d.text;
        return true;
      },
      cancel);
  assert(got_r == "plan ok");
  assert(got_c == "hello world");
  assert(st.full_reasoning == "plan ok");
  assert(st.full_text == "hello world");
  assert(st.prompt_tokens == 12);
  assert(st.reused_tokens == 5);
  assert(st.generated_tokens == 4);
  assert(st.finish_reason == "stop");
  // Lazy branch_steer tokenization: generate() must make 0 /tokenize or /render_chat RPCs!
  assert(mock.tokenize_calls.load() == tok_before);
  assert(mock.render_chat_calls.load() == rchat_before);

  // Raw completion path
  Prompt raw_p;
  raw_p.raw_text = "hello";
  const auto raw_st = backend->generate(raw_p, gp, nullptr, cancel);
  assert(raw_st.full_text == "raw reply");
  assert(mock.tokenize_calls.load() == tok_before);
  assert(mock.render_chat_calls.load() == rchat_before);

  // Cooperative mid-stream cancellation
  Prompt slow_p;
  slow_p.messages_json = R"([{"role":"user","content":"SLOW_CANCEL"}])";
  std::atomic<bool> cancel2{false};
  int chunks = 0;
  const auto st2 = backend->generate(
      slow_p, gp,
      [&](const TokenDelta&) {
        if (++chunks >= 2) cancel2.store(true, std::memory_order_release);
        return !cancel2.load(std::memory_order_acquire);
      },
      cancel2);
  assert(chunks >= 2 && chunks < 20);
  assert(st2.finish_reason == "cancelled");

  // Exception thrown inside on_tokens must be captured safely out of libcurl and rethrown cleanly
  {
    std::atomic<bool> cancel_exc{false};
    bool caught = false;
    try {
      (void)backend->generate(
          p, gp,
          [](const TokenDelta&) -> bool { throw std::runtime_error("caller_stream_exception"); },
          cancel_exc);
    } catch (const std::runtime_error& ex) {
      caught = (std::string(ex.what()) == "caller_stream_exception");
    }
    assert(caught);
  }

  backend->unload();
  std::cout << "[PASS] 2. SSE streaming generate (thinking + content + usage + cancel + lazy tokenize + exc safety)\n";
}

void test_3_tokenize_decisions_nll(MockFlareServer& mock) {
  auto backend = create_flare_backend(make_flare_profile(mock.base_url()));
  backend->load(make_flare_profile(mock.base_url()), make_cpu_only_hw());

  const auto yes_ids = backend->encode_plain_text("Yes");
  assert(yes_ids.size() == 1 && yes_ids[0] == 9);
  assert(backend->decode_token_text(9) == "Yes");
  assert(backend->decode_token_text(9) == "Yes");  // cached hit

  // score_decision_batch
  DecisionBatchReq dbreq;
  dbreq.system_prompt = "Decide.";
  dbreq.input_text = "The sky is blue and clear today in the mountains.";
  dbreq.questions.push_back(DecisionBatchQuestion{"Is sky blue?", {{9, 10}, {15, 16}}});
  std::atomic<bool> cancel{false};
  const auto dbres = backend->score_decision_batch(dbreq, cancel);
  assert(!dbres.cancelled);
  assert(dbres.questions.size() == 1);
  assert(dbres.questions[0].option_logits.size() == 2);
  assert(dbres.questions[0].option_logits[0] > dbres.questions[0].option_logits[1]);
  assert(dbres.reused_prefix_tokens > 0);

  // eval_decisions
  DecisionRequest dr;
  dr.prompt.raw_text = "hello world";
  dr.choices = {{"Yes", {9}}, {"No", {15}}};
  const auto dres = backend->eval_decisions(dr);
  assert(dres.probs.size() == 2);
  assert(std::fabs(dres.probs[0] + dres.probs[1] - 1.0) < 1e-5);

  // eval_nll
  const std::vector<int32_t> seq = {0, 27, 28, 29};
  const double nll = backend->eval_nll(seq);
  assert(std::fabs(nll - 1.75) < 1e-6);

  backend->unload();
  std::cout << "[PASS] 3. Tokenize, detokenize cache, decisions batch/single, eval_nll\n";
}

void test_4_mechinterp_suite(MockFlareServer& mock) {
  auto backend = create_flare_backend(make_flare_profile(mock.base_url()));
  backend->load(make_flare_profile(mock.base_url()), make_cpu_only_hw());

  // 4a. extract_residuals (chunked > 16 prompts + progress + cancel)
  {
    const int before = mock.extract_calls.load();
    ResidualExtractReq er;
    for (int i = 0; i < 20; ++i) er.prompts.push_back("hello world");
    er.layers = {1, 7};
    er.pool = "mean";
    int prog_updates = 0;
    er.progress_cb = [&](double, const std::string&) { ++prog_updates; };
    const auto batch = backend->extract_residuals(er);
    assert(batch.num_items == 20);
    assert(batch.num_layers == 2);
    assert(batch.hidden_dim == MockFlareServer::kH);
    assert(batch.data.size() == 20u * 2u * MockFlareServer::kH);
    assert(mock.extract_calls.load() - before == 2);  // 16 + 4 chunking
    assert(prog_updates == 2);

    // Cooperative cancel before second chunk
    std::atomic<bool> cancel{false};
    er.cancel = &cancel;
    er.progress_cb = [&](double, const std::string&) { cancel.store(true); };
    bool threw = false;
    try {
      (void)backend->extract_residuals(er);
    } catch (const std::exception&) {
      threw = true;
    }
    assert(threw);
  }

  // 4b. extract_residuals with pool == "all_tokens" (token-major `[T, L, H]` + header token_texts, 0 extra detokenize RPCs, chunk_sz=1!)
  {
    const int ext_before = mock.extract_calls.load();
    const int detok_before = mock.detokenize_calls.load();
    ResidualExtractReq er;
    er.prompts = {"hello world cat", "hello dog"};
    er.layers = {2, 5};
    er.pool = "all_tokens";
    const auto batch = backend->extract_residuals(er);
    assert(mock.extract_calls.load() - ext_before == 2);  // chunk_sz == 1 for all_tokens!
    assert(batch.num_items == 7);  // (4 tokens) + (3 tokens)
    assert(batch.num_layers == 2);
    assert(batch.token_ids.size() == 7);
    assert(batch.token_texts.size() == 7);
    assert(batch.token_texts[1] == "hello" && batch.token_texts[3] == "cat");
    assert(batch.token_texts[5] == "hello" && batch.token_texts[6] == "dog");
    assert(mock.detokenize_calls.load() == detok_before);  // Zero extra /detokenize RPCs!
    // For token t=2, layer index li=1 (layer=5), dim d=3: expected tag 5*100 + 2*10 + 3 = 523
    const float got =
        batch.data[(2u * 2u + 1u) * MockFlareServer::kH + 3u];
    assert(std::fabs(got - 523.0f) < 1e-4f);
  }

  // 4c. project_residuals_to_logits (multi-chunk raw FP32 binary: 6 vecs with cap 4 => 2 RPCs)
  {
    const int before = mock.project_calls.load();
    std::vector<float> vecs(6 * MockFlareServer::kH, 0.0f);
    for (int r = 0; r < 6; ++r) vecs[r * MockFlareServer::kH + (r % MockFlareServer::kH)] = 5.0f;
    const auto lg = backend->project_residuals_to_logits(vecs, 6);
    assert(lg.size() == 6u * MockFlareServer::kV);
    assert(mock.project_calls.load() - before == 2);
    assert(std::fabs(lg[0 * MockFlareServer::kV + 0] - 5.0f) < 1e-4f);
    assert(std::fabs(lg[1 * MockFlareServer::kV + 1] - 5.0f) < 1e-4f);
  }

  // 4d. eval_patched_forward (clean + additive + multi-layer + directional_ablate + logits)
  {
    PatchedForwardReq pr;
    pr.token_ids = {0, 27, 28, 29};
    pr.capture_layers = {2, 7};
    pr.return_logits = true;
    const auto clean = backend->eval_patched_forward(pr);
    assert(clean.supported && !clean.used_multi_layer_stream);
    assert(clean.captured_residuals.size() == 2u * 4u * MockFlareServer::kH);
    assert(clean.logits.size() == MockFlareServer::kV);

    pr.patch_layer = 1;
    pr.patch_layer_end = 3;
    pr.patch_pos = 1;
    pr.delta_vec.assign(MockFlareServer::kH, 0.0f);
    pr.delta_vec[0] = 1.0f;
    pr.scale = 2.0f;
    const auto patched = backend->eval_patched_forward(pr);
    assert(patched.supported && patched.used_multi_layer_stream);
    assert(patched.logits[0] > clean.logits[0] + 1.0f);

    pr.directional_ablate = true;
    pr.scale = 1.0f;
    const auto ablated = backend->eval_patched_forward(pr);
    assert(ablated.supported);
    assert(ablated.logits[0] < clean.logits[0]);
  }

  // 4e. decode_peak (SelfIE / Patchscopes)
  {
    SelfIEReq sr;
    sr.residual.assign(MockFlareServer::kH, 0.5f);
    sr.inject_layer = 2;
    sr.max_tokens = 8;
    const auto res = backend->decode_peak(sr);
    assert(res.verbalization == "Domestic feline");
    assert(res.token_ids == std::vector<int32_t>({29, 31}));
  }

  // 4f. run_logit_lens (verify exact token-major `(layer, pos)` cell alignment, not transposed!)
  {
    LogitLensReq lr;
    lr.prompt.raw_text = "hello world cat";
    lr.layers = {1, 4, 7};
    lr.top_k = 4;
    lr.max_positions = 4;
    const auto res = backend->run_logit_lens(lr);
    assert(res.layers == std::vector<int>({1, 4, 7}));
    assert(res.prompt_token_ids.size() == 4);
    assert(res.cells.size() == 3u * res.prompt_token_ids.size());
    for (std::size_t li = 0; li < res.layers.size(); ++li) {
      for (int pi = 0; pi < 4; ++pi) {
        const auto& cell = res.cells[li * 4u + static_cast<std::size_t>(pi)];
        assert(cell.layer == res.layers[li] && cell.pos == pi);
        assert(!cell.top_k.empty() && !cell.top_k.front().text.empty());
        // Mock places +5000 peak at dim `(layer + t) % kH`, so top-1 token MUST equal `(layer + pi) % kH`!
        const int expected_top_tid = (res.layers[li] + pi) % MockFlareServer::kH;
        assert(cell.top_k.front().token_id == expected_top_tid);
      }
    }
  }

  // 4g. run_jacobian_lens — ALL 4 modes on CPU Jacobi fallback!
  {
    // LayerSpectrum: analytical diagonal Jacobian diag(3.0, 2.0, 1.0, 0.25...)
    JacobianLensReq jr;
    jr.prompt.raw_text = "hello world cat";
    jr.mode = JacobianMode::LayerSpectrum;
    jr.src_layer = 1;
    jr.dst_layer = 7;
    jr.rank = 6;
    jr.top_k = 4;
    const auto spec = backend->run_jacobian_lens(jr);
    assert(spec.modes.size() == 6);
    assert(spec.modes[0].sigma >= spec.modes[1].sigma);
    assert(spec.modes[0].sigma > 1.5f);
    assert(spec.rank_me > 1.0f);
    assert(!spec.modes[0].output_vocab.empty());

    // TokenCausal: lower-triangular matrix non-zero on j >= i, zero on j < i
    jr.mode = JacobianMode::TokenCausal;
    const auto tc = backend->run_jacobian_lens(jr);
    assert(tc.causal_dim == 4);
    assert(tc.causal_matrix[0 * 4 + 0] > 0.0f);
    assert(tc.causal_matrix[3 * 4 + 0] > 0.0f);
    assert(tc.causal_matrix[0 * 4 + 3] == 0.0f);

    // ConceptLogit (unit L2-normalization invariant across unnormalized probe scales)
    jr.mode = JacobianMode::ConceptLogit;
    SteeringSpec probe;
    probe.slug = "dim0";
    probe.label = "Dim0";
    probe.direction.assign(MockFlareServer::kH, 0.0f);
    probe.direction[0] = 1.0f;
    SteeringSpec probe_scaled = probe;
    probe_scaled.slug = "dim0_x100";
    probe_scaled.label = "Dim0_x100";
    probe_scaled.direction[0] = 100.0f;
    jr.probe_directions = {probe, probe_scaled};
    const auto cl = backend->run_jacobian_lens(jr);
    assert(cl.concept_sensitivities.size() == 2);
    assert(cl.concept_sensitivities[0].logit_l2_norm > 1.0f);
    assert(cl.concept_sensitivities[0].top_promoted[0].token_id == 0);
    assert(std::fabs(cl.concept_sensitivities[0].logit_l2_norm -
                     cl.concept_sensitivities[1].logit_l2_norm) < 1e-3f);

    // RSLensCompare (identity fallback when no pack configured)
    jr.mode = JacobianMode::RSLensCompare;
    const auto rs = backend->run_jacobian_lens(jr);
    assert(!rs.has_rs_pack);
    assert(!rs.r_lens_top.empty() && !rs.s_lens_top.empty());
  }

  // 4h. set_steering + set_sculpt_locks + set_lexotomy (rms_distributed span_scale, paired repulsion, zero-norm filter)
  {
    SteeringSpec sp;
    sp.slug = "warmth";
    sp.direction.assign(MockFlareServer::kH, 0.25f);
    sp.strength = 0.8f;
    sp.layer_start = 2;
    sp.layer_end = 3;
    sp.stream_mask = 0x3u;
    sp.rms_distributed = true;

    SteeringSpec sp_zero;
    sp_zero.slug = "zero_vec";
    sp_zero.direction.assign(MockFlareServer::kH, 0.0f);
    sp_zero.strength = 1.0f;
    sp_zero.layer_start = 0;
    sp_zero.layer_end = 1;

    SteeringSpec sp_nan;
    sp_nan.slug = "nan_vec";
    sp_nan.direction.assign(MockFlareServer::kH, 0.25f);
    sp_nan.direction[0] = std::numeric_limits<float>::quiet_NaN();
    sp_nan.strength = 1.0f;
    sp_nan.layer_start = 0;
    sp_nan.layer_end = 1;

    backend->set_steering({sp, sp_zero, sp_nan});

    SculptLockSpec lk;
    lk.id = "pin_ablate";
    lk.direction.assign(MockFlareServer::kH, 0.0f);
    lk.direction[0] = 1.0f;
    lk.strength = 1.2f;
    lk.directional_ablate = true;
    lk.layer_start = 1;
    lk.layer_end = 5;

    SculptLockSpec lk_zero;
    lk_zero.id = "pin_zero";
    lk_zero.direction.assign(MockFlareServer::kH, 0.0f);
    lk_zero.strength = 1.0f;
    lk_zero.directional_ablate = true;
    lk_zero.layer_start = 1;
    lk_zero.layer_end = 2;

    backend->set_sculpt_locks({lk, lk_zero});

    {
      std::lock_guard<std::mutex> g(mock.state_mu);
      assert(mock.last_steering_req["clear"].get<bool>() == false);
      assert(mock.last_steering_req["ablations"].size() == 1);
      assert(std::fabs(mock.last_steering_req["ablations"][0]["betas"][0].get<float>() - 1.2f) < 1e-5f);
      // 2 warmth additives (L2..L3) + 5 paired sculpt-lock negative repulsion additives (L1..L5)
      assert(mock.last_steering_req["additives"].size() == 7);
      const float expected_warmth = 0.8f / std::sqrt(2.0f);
      const float expected_repulse = -1.2f / std::sqrt(5.0f);
      for (int i = 0; i < 2; ++i) {
        assert(mock.last_steering_req["additives"][i]["mode"].get<std::string>() == "rms_matched");
        assert(std::fabs(mock.last_steering_req["additives"][i]["scale"].get<float>() - expected_warmth) < 1e-4f);
      }
      for (int i = 2; i < 7; ++i) {
        assert(mock.last_steering_req["additives"][i]["mode"].get<std::string>() == "rms_matched");
        assert(std::fabs(mock.last_steering_req["additives"][i]["scale"].get<float>() - expected_repulse) < 1e-4f);
      }
    }

    LexotomySpec lex;
    lex.token_ids = {9, 15};
    lex.biases = {1.5f, -2.0f};
    backend->set_lexotomy(lex);
    {
      std::lock_guard<std::mutex> g(mock.state_mu);
      assert(mock.last_lexotomy_req["entries"].size() == 2);
      assert(mock.last_lexotomy_req["entries"][0]["token_id"].get<int>() == 9);
    }
  }

  // 4i. branch_steer (lazy tokenization + sustained/impulse + span_scale + paired ablation repulsion + taps_b64)
  {
    const int tok_before_gen = mock.tokenize_calls.load();
    const int rchat_before_gen = mock.render_chat_calls.load();
    Prompt p;
    p.raw_text = "hello world";
    GenerateParams gp;
    std::atomic<bool> cancel{false};
    (void)backend->generate(p, gp, nullptr, cancel);
    assert(mock.tokenize_calls.load() == tok_before_gen);
    assert(mock.render_chat_calls.load() == rchat_before_gen);

    SculptLockSpec pin;
    pin.id = "boost";
    pin.direction.assign(MockFlareServer::kH, 0.1f);
    pin.strength = 0.7f;
    pin.layer_start = 2;
    pin.layer_end = 4;  // 3 layers

    SculptLockSpec ablate_pin;
    ablate_pin.id = "repel";
    ablate_pin.direction.assign(MockFlareServer::kH, 0.0f);
    ablate_pin.direction[1] = 1.0f;
    ablate_pin.strength = 1.1f;
    ablate_pin.directional_ablate = true;
    ablate_pin.layer_start = 1;
    ablate_pin.layer_end = 2;  // 2 layers

    SculptLockSpec zero_pin;
    zero_pin.id = "skip_zero";
    zero_pin.direction.assign(MockFlareServer::kH, 0.0f);
    zero_pin.strength = 0.9f;
    zero_pin.layer_start = 0;
    zero_pin.layer_end = 1;

    BranchSteerReq br;
    br.branch_pos = 2;
    br.mode = "sustained";
    br.max_tokens = 16;
    br.pins = {pin, ablate_pin, zero_pin};
    const auto bres = backend->branch_steer(br);
    assert(mock.tokenize_calls.load() > tok_before_gen);  // Materialized lazily inside branch_steer()
    assert(bres.branch_pos == 2);
    assert(bres.text == "branched output");
    assert(bres.reasoning == "branch thought");
    assert(bres.num_taps == 4 && bres.hidden_dim == MockFlareServer::kH);
    assert(bres.taps_flat.size() == 2u * 4u * MockFlareServer::kH);
    assert(std::fabs(bres.taps_flat[1] - 0.25f) < 1e-3f);
    {
      std::lock_guard<std::mutex> g(mock.state_mu);
      const auto& pins = mock.last_branch_req["pins"];
      // 1 additive (boost) + 1 ablate (repel) + 1 paired negative repulsion additive (repel); zero_pin skipped
      assert(pins.size() == 3);
      assert(pins[0]["kind"].get<std::string>() == "additive");
      assert(std::fabs(pins[0]["scale"].get<float>() - (0.7f / std::sqrt(3.0f))) < 1e-4f);
      assert(pins[1]["kind"].get<std::string>() == "ablate");
      assert(std::fabs(pins[1]["betas"][0].get<float>() - 1.1f) < 1e-4f);
      assert(pins[2]["kind"].get<std::string>() == "additive");
      assert(pins[2]["mode"].get<std::string>() == "rms_matched");
      assert(std::fabs(pins[2]["scale"].get<float>() - (-1.1f / std::sqrt(2.0f))) < 1e-4f);
    }

    br.mode = "impulse";
    const auto bres2 = backend->branch_steer(br);
    assert(bres2.token_ids.size() == 2);
    {
      std::lock_guard<std::mutex> g(mock.state_mu);
      assert(mock.last_branch_req["mode"].get<std::string>() == "impulse");
    }
  }

  backend->unload();
  std::cout << "[PASS] 4. Full Mechinterp Suite (extract, project, patched_forward, SelfIE, LogitLens, Jacobian CPU Jacobi, steering, lexotomy, branch_steer)\n";
}

void test_5_lora_extension(MockFlareServer& mock, const std::filesystem::path& tmp) {
  const auto lora_dir = create_test_lora(tmp / "loras_unit", "ds41-test-adapter");

  // 5a. Strict --model-alias server: /v1/models advertises "DeepSeek-V4.1-Flash-1214",
  // /admin/observatory/info reports internal "deepseek-v4.1-internal", and /v1/chat/completions
  // rejects unknown models (404) AND rejects any core_parameters on locked aliases (400)!
  {
    {
      std::lock_guard<std::mutex> g(mock.state_mu);
      mock.served_v1_models = {"DeepSeek-V4.1-Flash-1214"};
      mock.info_model_id = "deepseek-v4.1-internal";
    }
    mock.strict_aliases.store(true, std::memory_order_release);

    auto backend = create_flare_backend(make_flare_profile(mock.base_url()));
    backend->load(make_flare_profile(mock.base_url()), make_cpu_only_hw());
    assert(backend->info().model_id == "DeepSeek-V4.1-Flash-1214");

    Prompt p;
    p.messages_json = R"([{"role":"user","content":"hello"}])";
    std::atomic<bool> cancel{false};

    // Base generate uses served alias with NO core_parameters
    (void)backend->generate(p, GenerateParams{}, nullptr, cancel);
    {
      std::lock_guard<std::mutex> g(mock.state_mu);
      assert(mock.last_chat_req["model"].get<std::string>() == "DeepSeek-V4.1-Flash-1214");
      assert(!mock.last_chat_req.contains("core_parameters"));
    }

    auto* lre = backend->lora_ext();
    assert(lre != nullptr);
    assert(lre->lora_status().supported && !lre->lora_status().loaded);

    LoraLoadSpec spec;
    spec.path = lora_dir;
    spec.scale = 1.25f;
    const auto st1 = lre->set_lora(spec);
    assert(st1.loaded && st1.active);
    assert(st1.name == "ds41-test-adapter");
    assert(std::fabs(st1.scale - 1.25f) < 1e-4f);
    assert(st1.live_scale_supported);
    assert(st1.mode == "runtime" && st1.dtype == "bf16");
    {
      std::lock_guard<std::mutex> g(mock.state_mu);
      assert(mock.last_lora_multipart_name == "ds41-test-adapter");
      assert(mock.last_lora_multipart_alias == "autobrane-lora-slot-0");
      assert(mock.last_lora_multipart_slot == 0);
      assert(mock.last_lora_had_safetensors && mock.last_lora_had_config);
    }

    // Active LoRA generate targets dynamic alias with NO core_parameters!
    (void)backend->generate(p, GenerateParams{}, nullptr, cancel);
    {
      std::lock_guard<std::mutex> g(mock.state_mu);
      assert(mock.last_chat_req["model"].get<std::string>() == "autobrane-lora-slot-0");
      assert(!mock.last_chat_req.contains("core_parameters"));
    }

    // Live PATCH scale to 0.5 -> still targets dynamic alias with updated scale, NO core_parameters!
    const auto st_half = lre->set_lora_scale(0.5f);
    assert(st_half.loaded && st_half.active);
    assert(std::fabs(st_half.scale - 0.5f) < 1e-4f);
    assert(mock.lora_patch_calls.load() >= 1);
    (void)backend->generate(p, GenerateParams{}, nullptr, cancel);
    {
      std::lock_guard<std::mutex> g(mock.state_mu);
      assert(mock.last_chat_req["model"].get<std::string>() == "autobrane-lora-slot-0");
      assert(!mock.last_chat_req.contains("core_parameters"));
      assert(std::fabs(mock.dynamic_lora_aliases["autobrane-lora-slot-0"] - 0.5f) < 1e-4f);
    }

    // Live PATCH scale to 0.0 -> instant bypass back to base model alias, NO core_parameters!
    const auto st_zero = lre->set_lora_scale(0.0f);
    assert(st_zero.loaded && !st_zero.active);
    (void)backend->generate(p, GenerateParams{}, nullptr, cancel);
    {
      std::lock_guard<std::mutex> g(mock.state_mu);
      assert(mock.last_chat_req["model"].get<std::string>() == "DeepSeek-V4.1-Flash-1214");
      assert(!mock.last_chat_req.contains("core_parameters"));
    }

    // DELETE clear_lora -> base model alias, NO core_parameters
    const auto st_clear = lre->clear_lora();
    assert(!st_clear.loaded && !st_clear.active);
    assert(mock.lora_delete_calls.load() >= 1);
    (void)backend->generate(p, GenerateParams{}, nullptr, cancel);
    {
      std::lock_guard<std::mutex> g(mock.state_mu);
      assert(mock.last_chat_req["model"].get<std::string>() == "DeepSeek-V4.1-Flash-1214");
      assert(!mock.last_chat_req.contains("core_parameters"));
    }

    backend->unload();
    mock.strict_aliases.store(false, std::memory_order_release);
    {
      std::lock_guard<std::mutex> g(mock.state_mu);
      mock.served_v1_models = {"deepseek-v4.1-flash"};
      mock.info_model_id = "deepseek-v4.1-flash";
    }
  }

  // 5b. Non-aliased core fallback: server rejects dynamic alias on POST /admin/loras ->
  // FlareBackend retries once without alias and falls back to raw core_parameters!
  {
    mock.reject_alias_on_lora_post.store(true, std::memory_order_release);
    auto backend = create_flare_backend(make_flare_profile(mock.base_url()));
    backend->load(make_flare_profile(mock.base_url()), make_cpu_only_hw());
    auto* lre = backend->lora_ext();

    LoraLoadSpec spec;
    spec.path = lora_dir;
    spec.scale = 1.25f;
    const auto st = lre->set_lora(spec);
    assert(st.loaded && st.active);
    {
      std::lock_guard<std::mutex> g(mock.state_mu);
      assert(mock.last_lora_multipart_alias.empty());
    }

    Prompt p;
    p.messages_json = R"([{"role":"user","content":"hello"}])";
    std::atomic<bool> cancel{false};
    (void)backend->generate(p, GenerateParams{}, nullptr, cancel);
    {
      std::lock_guard<std::mutex> g(mock.state_mu);
      assert(mock.last_chat_req.contains("core_parameters"));
      assert(mock.last_chat_req["core_parameters"]["lora_slot"].get<int>() == 0);
      assert(std::fabs(mock.last_chat_req["core_parameters"]["lora_scale"].get<float>() - 1.25f) < 1e-4f);
    }

    (void)lre->clear_lora();
    backend->unload();
    mock.reject_alias_on_lora_post.store(false, std::memory_order_release);
  }

  std::cout << "[PASS] 5. LoraExtension (strict --model-alias + dynamic LoRA alias + non-alias core_parameters fallback)\n";
}

void test_6b_concurrent_tap_demand_churn(MockFlareServer& mock, const std::filesystem::path& tmp) {
  TapStreamer ts((tmp / "churn_tap.sock").string(), 0, 4);
  ts.reconfigure_host_only(MockFlareServer::kH, 4);

  auto backend = create_flare_backend(make_flare_profile(mock.base_url()));
  backend->load(make_flare_profile(mock.base_url()), make_cpu_only_hw());
  backend->set_tap_streamer(&ts);

  // 8-thread concurrent add_listener / remove_listener churn must converge cleanly to 0!
  std::vector<std::thread> workers;
  workers.reserve(8);
  for (int t = 0; t < 8; ++t) {
    workers.emplace_back([&ts]() {
      for (int i = 0; i < 25; ++i) {
        const uint64_t id = ts.add_listener([](const uint8_t*, std::size_t) {});
        std::this_thread::yield();
        ts.remove_listener(id);
      }
    });
  }
  for (auto& w : workers) w.join();
  assert(ts.listener_count() == 0);

  auto wait_streams = [&](int expected) -> bool {
    for (int i = 0; i < 80; ++i) {
      if (mock.active_tap_streams.load() == expected) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    return false;
  };
  assert(wait_streams(0));

  // Verify 0 -> 1 -> 0 remains exact after heavy churn
  const uint64_t keep_id = ts.add_listener([](const uint8_t*, std::size_t) {});
  assert(ts.listener_count() == 1);
  assert(wait_streams(1));
  ts.remove_listener(keep_id);
  assert(ts.listener_count() == 0);
  assert(wait_streams(0));

  backend->set_tap_streamer(nullptr);
  backend->unload();
  std::cout << "[PASS] 6b. 8-thread concurrent TapStreamer demand churn converges cleanly (0 -> 1 -> 0)\n";
}

void test_6_and_7_server_tap_relay_and_pmi_invalidation(MockFlareServer& mock,
                                                        const std::filesystem::path& tmp) {
  const auto lora_root = tmp / "srv_loras";
  const auto lora_dir = create_test_lora(lora_root, "ds41-srv-adapter");

  AutobraneConfig cfg = build_default_config();
  cfg.host = "127.0.0.1";
  cfg.port = 18527;
  cfg.data_dir = tmp / "srv_data";
  cfg.state_dir = tmp / "srv_state";
  cfg.lora_dir = lora_root;
  cfg.start_unloaded = true;
  cfg.unload_settle_seconds = 0.0;
  cfg.hermes.enabled = false;
  cfg.hermes.home = tmp / "srv_hermes";
  cfg.tap_socket = (tmp / "nonexistent_tap.sock").string();
  std::filesystem::create_directories(cfg.hermes.home);
  for (auto& m : cfg.models) {
    m.legacy_port = 0;
    if (m.id == "deepseek") m = make_flare_profile(mock.base_url());
  }

  AutobraneServer srv(cfg, make_cpu_only_hw());
  srv.coordinator().register_backend(
      "deepseek", create_flare_backend(make_flare_profile(mock.base_url())));
  srv.start();

  httplib::Client cli("127.0.0.1", cfg.port);
  cli.set_connection_timeout(2, 0);
  cli.set_read_timeout(5, 0);
  bool ready = false;
  for (int i = 0; i < 40; ++i) {
    if (auto r = cli.Get("/status"); r && r->status == 200) {
      ready = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  assert(ready);

  // Load FlareBackend via coordinator
  {
    auto r = cli.Post("/v1/load", R"({"model":"deepseek"})", "application/json");
    assert(r && r->status == 200);
  }

  // ── Test 6: Zero-Tax Tap Relay (0 -> 1 -> 0) + ?fps= decimation preserving ITOK & Idle ─────
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  assert(mock.active_tap_streams.load() == 0);  // ZERO subscribers => Flare tap stream NOT open!

  std::atomic<bool> stop_tap_client{false};
  std::mutex recv_mu;
  std::vector<std::vector<uint8_t>> received_frames;

  std::thread tap_client([&]() {
    flare::FlareHttpConfig tap_cfg;
    tap_cfg.base_url = "http://127.0.0.1:" + std::to_string(cfg.port);
    tap_cfg.admin_url = tap_cfg.base_url;
    tap_cfg.connect_timeout_s = 5;
    tap_cfg.default_timeout_s = 30;
    flare::FlareHttpClient fc(tap_cfg);
    fc.get_framed_stream(
        "http://127.0.0.1:" + std::to_string(cfg.port) + "/v1/taps/stream?fps=4",
        [&](const uint8_t* payload, std::size_t len) -> bool {
          std::lock_guard<std::mutex> lk(recv_mu);
          received_frames.emplace_back(payload, payload + len);
          return !stop_tap_client.load(std::memory_order_acquire);
        },
        &stop_tap_client);
  });

  // Wait for 0 -> 1 upstream open on mock Flare
  bool opened = false;
  for (int i = 0; i < 60; ++i) {
    if (mock.active_tap_streams.load() == 1) {
      opened = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  assert(opened);

  // Push rapid burst matching Flare observatory wire order: ITOK precedes ITAP (with end_pos), then Idle
  mock.push_tap_packet(make_itok_packet(TapPhase::Decode, 2, {27, 28}));
  for (uint32_t s = 1; s <= 8; ++s) {
    mock.push_tap_packet(
        make_itap_packet(TapPhase::Decode, 4, MockFlareServer::kH, s, 27, static_cast<int32_t>(s)));
  }
  mock.push_tap_packet(make_itok_packet(TapPhase::Decode, 9, {29}));
  mock.push_tap_packet(make_itap_packet(TapPhase::Idle, 4, MockFlareServer::kH, 9, -1, 9));

  // Wait for Idle packet to arrive at remote HTTP client
  bool saw_idle = false;
  for (int i = 0; i < 60; ++i) {
    {
      std::lock_guard<std::mutex> lk(recv_mu);
      for (const auto& f : received_frames) {
        if (f.size() >= sizeof(TapHeaderV1)) {
          TapHeaderV1 h{};
          std::memcpy(&h, f.data(), sizeof(h));
          if (h.magic == 0x50415449u && h.phase == static_cast<uint16_t>(TapPhase::Idle)) {
            saw_idle = true;
            break;
          }
        }
      }
    }
    if (saw_idle) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  assert(saw_idle);

  // Verify decimation: first ITAP preserved, rapid intermediate ITAPs decimated, ALL ITOKs + Idle preserved!
  {
    std::lock_guard<std::mutex> lk(recv_mu);
    int decode_itap = 0, idle_itap = 0, itok = 0;
    for (const auto& f : received_frames) {
      assert(f.size() >= 4);
      uint32_t magic = 0;
      std::memcpy(&magic, f.data(), 4);
      if (magic == 0x50415449u) {
        TapHeaderV1 h{};
        std::memcpy(&h, f.data(), sizeof(h));
        if (h.phase == static_cast<uint16_t>(TapPhase::Idle)) ++idle_itap;
        else ++decode_itap;
      } else if (magic == 0x4B4F5449u) {
        ++itok;
      }
    }
    assert(decode_itap >= 1 && decode_itap < 8);
    assert(itok == 2);
    assert(idle_itap == 1);
  }

  // Disconnect remote client => upstream Flare tap stream MUST close (1 -> 0)!
  stop_tap_client.store(true, std::memory_order_release);
  tap_client.join();
  bool closed = false;
  for (int i = 0; i < 80; ++i) {
    if (mock.active_tap_streams.load() == 0) {
      closed = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  assert(closed);
  std::cout << "[PASS] 6. Zero-tax tap relay (0->1->0) + /v1/taps/stream?fps=4 decimation (ITOK/Idle preserved)\n";

  // ── Test 7: Overlay-Aware PmiNullCache Invalidation & active_lora Metadata Tagging ─────────
  const json dec_req = {
      {"model", "deepseek"},
      {"input", "All integration checks passed with zero errors and complete coverage."},
      {"debias", "pmi"},
      {"questions", {{{"id", "ok"}, {"type", "yes_no"}, {"prompt", "Ship?"}}}},
  };
  auto run_pmi_decision = [&]() -> json {
    auto r = cli.Post("/v1/decisions", dec_req.dump(), "application/json");
    assert(r && r->status == 200);
    return json::parse(r->body);
  };

  // First call populates PMI null cache (2 RPCs: null + real); second call hits cache (1 RPC: real only!)
  const int calls0 = mock.decisions_calls.load();
  const json d1 = run_pmi_decision();
  assert(mock.decisions_calls.load() == calls0 + 2);
  assert(d1.contains("active_lora") && d1["active_lora"]["loaded"].get<bool>() == false);

  const json d2 = run_pmi_decision();
  assert(mock.decisions_calls.load() == calls0 + 3);  // Only 1 RPC => PMI null cache hit!

  // 7a. /v1/lora/load invalidates PmiNullCache + tags active_lora on /v1/decisions & /v1/autobrane/last_run
  {
    const json lreq = {{"model", "deepseek"}, {"path", lora_dir.string()}, {"scale", 0.9}, {"save_config", false}};
    auto r = cli.Post("/v1/lora/load", lreq.dump(), "application/json");
    assert(r && r->status == 200);
  }
  {
    const int before = mock.decisions_calls.load();
    const json d3 = run_pmi_decision();
    assert(mock.decisions_calls.load() == before + 2);  // 2 RPCs => Cache invalidated!
    assert(d3["active_lora"]["loaded"].get<bool>() == true);
    assert(d3["active_lora"]["name"].get<std::string>() == "ds41-srv-adapter");
    assert(std::fabs(d3["active_lora"]["scale"].get<float>() - 0.9f) < 1e-4f);

    auto lr = cli.Get("/v1/autobrane/last_run?model=deepseek");
    assert(lr && lr->status == 200);
    const json lj = json::parse(lr->body);
    assert(lj["active_lora"]["loaded"].get<bool>() == true);
    assert(lj["active_lora"]["name"].get<std::string>() == "ds41-srv-adapter");
  }

  // 7b. /v1/lora/scale invalidates PmiNullCache
  {
    auto r = cli.Post("/v1/lora/scale", R"({"model":"deepseek","scale":0.4,"save_config":false})",
                      "application/json");
    assert(r && r->status == 200);
    const int before = mock.decisions_calls.load();
    const json d = run_pmi_decision();
    assert(mock.decisions_calls.load() == before + 2);
    assert(std::fabs(d["active_lora"]["scale"].get<float>() - 0.4f) < 1e-4f);
  }

  // 7c. /v1/lora/unload invalidates PmiNullCache
  {
    auto r = cli.Post("/v1/lora/unload", R"({"model":"deepseek","save_config":false})",
                      "application/json");
    assert(r && r->status == 200);
    const int before = mock.decisions_calls.load();
    const json d = run_pmi_decision();
    assert(mock.decisions_calls.load() == before + 2);
    assert(d["active_lora"]["loaded"].get<bool>() == false);
  }

  // 7d. /v1/steering invalidates PmiNullCache
  {
    auto r = cli.Post("/v1/steering", R"({"model":"deepseek","reset":true})", "application/json");
    assert(r && r->status == 200);
    const int before = mock.decisions_calls.load();
    (void)run_pmi_decision();
    assert(mock.decisions_calls.load() == before + 2);
  }

  // 7e. /v1/autobrane/sculpt_locks invalidates PmiNullCache
  {
    auto r = cli.Post("/v1/autobrane/sculpt_locks", R"({"model":"deepseek","clear":true})",
                      "application/json");
    assert(r && r->status == 200);
    const int before = mock.decisions_calls.load();
    (void)run_pmi_decision();
    assert(mock.decisions_calls.load() == before + 2);
  }

  // 7f. /v1/lexotomy invalidates PmiNullCache
  {
    auto r = cli.Post("/v1/lexotomy", R"({"model":"deepseek","token_ids":[9],"biases":[0.5]})",
                      "application/json");
    assert(r && r->status == 200);
    const int before = mock.decisions_calls.load();
    (void)run_pmi_decision();
    assert(mock.decisions_calls.load() == before + 2);
  }

  // 7g. /v1/steering/extract with non-zero strength invalidates PmiNullCache
  {
    const json sreq = {
        {"model", "deepseek"},
        {"label", "WarmthExtract"},
        {"strength", 0.5},
        {"positive", {"hello world", "hello cat"}},
        {"negative", {"cat dog", "world dog"}},
    };
    auto r = cli.Post("/v1/steering/extract", sreq.dump(), "application/json");
    assert(r && r->status == 200);
    const int before = mock.decisions_calls.load();
    (void)run_pmi_decision();
    assert(mock.decisions_calls.load() == before + 2);
  }

  // Verify LoRA discovery marks DeepSeek-V4.1 adapters compatible with flare_deepseek_v4
  {
    auto r = cli.Get("/v1/lora?model=deepseek");
    assert(r && r->status == 200);
    const json j = json::parse(r->body);
    assert(j["available"].size() == 1);
    assert(j["available"][0]["compatible"].get<bool>() == true);
  }

  srv.stop();
  std::cout << "[PASS] 7. Overlay-aware PmiNullCache invalidation (LoRA/steering/sculpt/lexotomy) + active_lora tagging\n";
}

void test_8_split_api_and_admin_keys(MockFlareServer& mock, const std::filesystem::path& tmp) {
  // 8a. Unit checks for strict /admin/* bearer selection and zero leak onto /v1/*
  {
    flare::FlareHttpConfig hc;
    hc.base_url = "http://127.0.0.1:8000";
    hc.admin_url = "http://127.0.0.1:8000";
    hc.api_key = "serve-key";
    hc.admin_api_key = "admin-key";

    assert(flare::is_admin_endpoint_url(hc, "http://127.0.0.1:8000/admin/observatory/info"));
    assert(flare::is_admin_endpoint_url(hc, "http://127.0.0.1:8000/admin/loras?limit=4"));
    assert(flare::is_admin_endpoint_url(hc, "http://127.0.0.1:8000/admin"));
    assert(!flare::is_admin_endpoint_url(hc, "http://127.0.0.1:8000/v1/models"));
    assert(!flare::is_admin_endpoint_url(hc, "http://127.0.0.1:8000/v1/chat/completions"));
    assert(!flare::is_admin_endpoint_url(hc, "http://127.0.0.1:8000/admin-fake/info"));
    assert(!flare::is_admin_endpoint_url(hc, "http://127.0.0.1:8000/admin/../v1/models"));
    assert(!flare::is_admin_endpoint_url(hc, "http://127.0.0.1:8000/admin/%2e%2e/v1/models"));

    assert(flare::select_bearer_token(hc, "http://127.0.0.1:8000/admin/loras") == "admin-key");
    assert(flare::select_bearer_token(hc, "http://127.0.0.1:8000/v1/chat/completions") == "serve-key");
    assert(flare::select_bearer_token(hc, "http://127.0.0.1:8000/admin/../v1/models") == "serve-key");

    // Distinct admin_url: never send admin_api_key to base_url even if path is /admin/*
    hc.admin_url = "http://127.0.0.1:8001";
    assert(flare::select_bearer_token(hc, "http://127.0.0.1:8001/admin/loras") == "admin-key");
    assert(flare::select_bearer_token(hc, "http://127.0.0.1:8000/admin/loras") == "serve-key");

    // Admin-only key with empty serving key must NOT leak onto /v1/*
    hc.admin_url = "http://127.0.0.1:8000";
    hc.api_key.clear();
    assert(flare::select_bearer_token(hc, "http://127.0.0.1:8000/admin/observatory/info") == "admin-key");
    assert(flare::select_bearer_token(hc, "http://127.0.0.1:8000/v1/models").empty());

    // Unset admin_api_key falls back cleanly to api_key on /admin/*
    hc.api_key = "shared-key";
    hc.admin_api_key.clear();
    assert(flare::select_bearer_token(hc, "http://127.0.0.1:8000/admin/observatory/info") == "shared-key");
    assert(flare::select_bearer_token(hc, "http://127.0.0.1:8000/v1/models") == "shared-key");

    // Whitespace-only admin_api_key trims to empty and falls back cleanly to api_key
    hc.api_key = "shared-key";
    hc.admin_api_key = "   ";
    assert(flare::select_bearer_token(hc, "http://127.0.0.1:8000/admin/observatory/info") == "shared-key");
    assert(flare::select_bearer_token(hc, "http://127.0.0.1:8000/v1/models") == "shared-key");

    // Padded tokens trim leading/trailing ASCII whitespace; all-whitespace yields empty
    hc.api_key = "  serve-key \n";
    hc.admin_api_key = "  secret  ";
    assert(flare::select_bearer_token(hc, "http://127.0.0.1:8000/admin/loras") == "secret");
    assert(flare::select_bearer_token(hc, "http://127.0.0.1:8000/v1/models") == "serve-key");
    {
      flare::FlareHttpClient trimmed_cli(hc);
      assert(trimmed_cli.config().api_key == "serve-key");
      assert(trimmed_cli.config().admin_api_key == "secret");
    }
    hc.api_key = " \t\r\n ";
    hc.admin_api_key = "   ";
    assert(flare::select_bearer_token(hc, "http://127.0.0.1:8000/admin/loras").empty());
    assert(flare::select_bearer_token(hc, "http://127.0.0.1:8000/v1/models").empty());
  }

  // RAII guard for env vars used in end-to-end backend tests
  struct EnvGuard {
    std::string name;
    bool had_old = false;
    std::string old_val;
    explicit EnvGuard(std::string n) : name(std::move(n)) {
      if (const char* v = std::getenv(name.c_str())) {
        had_old = true;
        old_val = v;
      }
    }
    ~EnvGuard() {
      if (had_old) ::setenv(name.c_str(), old_val.c_str(), 1);
      else ::unsetenv(name.c_str());
    }
  };

  struct MockAuthReset {
    MockFlareServer& m;
    ~MockAuthReset() {
      std::lock_guard<std::mutex> lk(m.state_mu);
      m.expected_v1_auth.clear();
      m.expected_admin_auth.clear();
      m.seen_v1_auths.clear();
      m.seen_admin_auths.clear();
    }
  } auth_reset{mock};

  const auto lora_dir = create_test_lora(tmp / "split_auth_loras", "split-auth-adapter");

  // 8b. End-to-end split keys via FLARE_API_KEY + FLARE_ADMIN_API_KEY on shared base/admin URL
  {
    EnvGuard g_serve("FLARE_API_KEY");
    EnvGuard g_admin("FLARE_ADMIN_API_KEY");
    ::setenv("FLARE_API_KEY", "serve-token-xyz", 1);
    ::setenv("FLARE_ADMIN_API_KEY", "admin-token-abc", 1);

    {
      std::lock_guard<std::mutex> lk(mock.state_mu);
      mock.expected_v1_auth = "Bearer serve-token-xyz";
      mock.expected_admin_auth = "Bearer admin-token-abc";
      mock.seen_v1_auths.clear();
      mock.seen_admin_auths.clear();
    }

    auto prof = make_flare_profile(mock.base_url());
    auto backend = create_flare_backend(prof);
    backend->load(prof, make_cpu_only_hw());

    Prompt pr;
    pr.messages_json = R"([{"role":"user","content":"ping"}])";
    GenerateParams gp;
    gp.max_new_tokens = 16;
    std::string out_text;
    std::atomic<bool> cancel{false};
    (void)backend->generate(
        pr, gp,
        [&](const TokenDelta& d) {
          out_text += d.text;
          return true;
        },
        cancel);
    assert(!out_text.empty());

    auto* lora_ext = dynamic_cast<LoraExtension*>(backend.get());
    assert(lora_ext != nullptr);
    LoraLoadSpec lspec;
    lspec.path = lora_dir;
    lspec.scale = 0.75f;
    lspec.mode = LoraMode::Runtime;
    lspec.dtype = LoraStorageDtype::BF16;
    lora_ext->set_lora(lspec);
    lora_ext->clear_lora();

    // Verify get_framed_stream sends admin key on /admin/observatory/taps/stream
    flare::FlareHttpConfig stream_cfg;
    stream_cfg.base_url = mock.base_url();
    stream_cfg.admin_url = mock.base_url();
    stream_cfg.api_key = "serve-token-xyz";
    stream_cfg.admin_api_key = "admin-token-abc";
    flare::FlareHttpClient stream_cli(stream_cfg);
    std::atomic<bool> stop_stream{false};
    std::thread pusher([&]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(60));
      mock.push_tap_packet(make_itap_packet(TapPhase::Idle, 4, MockFlareServer::kH, 1, -1, 0));
    });
    const bool stream_ok = stream_cli.get_framed_stream(
        mock.base_url() + "/admin/observatory/taps/stream",
        [&](const uint8_t*, std::size_t) {
          stop_stream.store(true, std::memory_order_release);
          return false;
        },
        &stop_stream);
    pusher.join();
    assert(stream_ok);

    backend->unload();

    std::lock_guard<std::mutex> lk(mock.state_mu);
    assert(!mock.seen_v1_auths.empty());
    assert(!mock.seen_admin_auths.empty());
    for (const auto& h : mock.seen_v1_auths) {
      assert(h == "Bearer serve-token-xyz");
    }
    for (const auto& h : mock.seen_admin_auths) {
      assert(h == "Bearer admin-token-abc");
    }
  }

  // 8c. Fallback: unset FLARE_ADMIN_API_KEY falls back to FLARE_API_KEY on /admin/*
  {
    EnvGuard g_serve("FLARE_API_KEY");
    EnvGuard g_admin("FLARE_ADMIN_API_KEY");
    ::setenv("FLARE_API_KEY", "shared-token-999", 1);
    ::unsetenv("FLARE_ADMIN_API_KEY");

    {
      std::lock_guard<std::mutex> lk(mock.state_mu);
      mock.expected_v1_auth = "Bearer shared-token-999";
      mock.expected_admin_auth = "Bearer shared-token-999";
      mock.seen_v1_auths.clear();
      mock.seen_admin_auths.clear();
    }

    auto prof = make_flare_profile(mock.base_url());
    auto backend = create_flare_backend(prof);
    backend->load(prof, make_cpu_only_hw());
    backend->unload();

    std::lock_guard<std::mutex> lk(mock.state_mu);
    assert(!mock.seen_v1_auths.empty());
    assert(!mock.seen_admin_auths.empty());
    for (const auto& h : mock.seen_v1_auths) assert(h == "Bearer shared-token-999");
    for (const auto& h : mock.seen_admin_auths) assert(h == "Bearer shared-token-999");
  }

  // 8d. save_config must redact raw flare_admin_api_key while preserving flare_admin_api_key_env
  {
    AutobraneConfig cfg = build_default_config();
    auto prof = make_flare_profile(mock.base_url());
    prof.extra["flare_admin_api_key"] = "do-not-persist-secret";
    prof.extra["flare_admin_api_key_env"] = "FLARE_ADMIN_API_KEY";
    cfg.models = {prof};
    const auto cfg_path = tmp / "saved_split_keys.yaml";
    save_config(cfg, cfg_path);
    std::ifstream ifs(cfg_path);
    const std::string saved((std::istreambuf_iterator<char>(ifs)),
                            std::istreambuf_iterator<char>());
    assert(saved.find("do-not-persist-secret") == std::string::npos);
    assert(saved.find("flare_admin_api_key_env") != std::string::npos);
  }

  // 8e. Whitespace-only FLARE_ADMIN_API_KEY falls back to api_key, padded admin key trims cleanly,
  //     and load_or_create_config trims flare_admin_api_key / flare_api_key on load
  {
    EnvGuard g_serve("FLARE_API_KEY");
    EnvGuard g_admin("FLARE_ADMIN_API_KEY");
    ::setenv("FLARE_API_KEY", "  shared-token-999 \n", 1);
    ::setenv("FLARE_ADMIN_API_KEY", "   ", 1);

    {
      std::lock_guard<std::mutex> lk(mock.state_mu);
      mock.expected_v1_auth = "Bearer shared-token-999";
      mock.expected_admin_auth = "Bearer shared-token-999";
      mock.seen_v1_auths.clear();
      mock.seen_admin_auths.clear();
    }

    auto prof = make_flare_profile(mock.base_url());
    auto backend = create_flare_backend(prof);
    backend->load(prof, make_cpu_only_hw());
    backend->unload();

    {
      std::lock_guard<std::mutex> lk(mock.state_mu);
      assert(!mock.seen_v1_auths.empty());
      assert(!mock.seen_admin_auths.empty());
      for (const auto& h : mock.seen_v1_auths) assert(h == "Bearer shared-token-999");
      for (const auto& h : mock.seen_admin_auths) assert(h == "Bearer shared-token-999");
    }

    ::setenv("FLARE_ADMIN_API_KEY", "  secret  ", 1);
    {
      std::lock_guard<std::mutex> lk(mock.state_mu);
      mock.expected_v1_auth = "Bearer shared-token-999";
      mock.expected_admin_auth = "Bearer secret";
      mock.seen_v1_auths.clear();
      mock.seen_admin_auths.clear();
    }

    auto backend2 = create_flare_backend(prof);
    backend2->load(prof, make_cpu_only_hw());
    backend2->unload();

    {
      std::lock_guard<std::mutex> lk(mock.state_mu);
      assert(!mock.seen_v1_auths.empty());
      assert(!mock.seen_admin_auths.empty());
      for (const auto& h : mock.seen_v1_auths) assert(h == "Bearer shared-token-999");
      for (const auto& h : mock.seen_admin_auths) assert(h == "Bearer secret");
    }

    const auto ws_cfg_path = tmp / "ws_keys_config.yaml";
    {
      std::ofstream ofs(ws_cfg_path);
      ofs << "models:\n"
          << "  - id: deepseek_ws\n"
          << "    family: flare_deepseek_v4\n"
          << "    extra:\n"
          << "      flare_url: \"" << mock.base_url() << "\"\n"
          << "      flare_api_key: \"  serve-cfg  \"\n"
          << "      flare_admin_api_key: \"   \"\n"
          << "  - id: deepseek_pad\n"
          << "    family: flare_deepseek_v4\n"
          << "    extra:\n"
          << "      flare_url: \"" << mock.base_url() << "\"\n"
          << "      flare_admin_api_key: \"  secret  \"\n";
    }
    const AutobraneConfig loaded = load_or_create_config(ws_cfg_path);
    const ProfileConfig* m_ws = loaded.find_model("deepseek_ws");
    const ProfileConfig* m_pad = loaded.find_model("deepseek_pad");
    assert(m_ws != nullptr && m_ws->extra.at("flare_api_key") == "serve-cfg");
    assert(m_ws->extra.at("flare_admin_api_key").empty());
    assert(m_pad != nullptr && m_pad->extra.at("flare_admin_api_key") == "secret");
  }

  std::cout << "[PASS] 8. Split api_key / admin_api_key strict /admin/* routing, fallback, and config redaction\n";
}

}  // namespace

int main() {
  const auto tmp = std::filesystem::temp_directory_path() / "autobrane_test_flare";
  std::filesystem::remove_all(tmp);
  std::filesystem::create_directories(tmp);

  MockFlareServer mock;
  test_1_lifecycle_and_registry(mock);
  test_2_sse_generate_and_cancel(mock);
  test_3_tokenize_decisions_nll(mock);
  test_4_mechinterp_suite(mock);
  test_5_lora_extension(mock, tmp);
  test_6b_concurrent_tap_demand_churn(mock, tmp);
  test_6_and_7_server_tap_relay_and_pmi_invalidation(mock, tmp);
  test_8_split_api_and_admin_keys(mock, tmp);
  mock.stop();

  std::filesystem::remove_all(tmp);
  std::cout << "ALL FLARE BACKEND & REMOTE TAP TESTS PASSED\n";
  return 0;
}
