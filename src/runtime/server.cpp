#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <string_view>
#include <vector>

#include "g4x/prompt_lookup.h"
#include "loader/json_min.h"
#include "runtime/dflash_drafter.h"
#include "runtime/eagle3_drafter.h"
#include "runtime/gemma4_engine.h"
#include "runtime/mtp_drafter.h"
#include "runtime/tokenizer.h"
#include "vision/gemma4_vision.h"

namespace {

std::atomic<bool> g_stop_server{false};

void handle_signal(int) {
  g_stop_server.store(true, std::memory_order_relaxed);
}

// Replace malformed UTF-8, including overlong encodings, surrogates and
// code points above U+10FFFF. Streaming callers retain incomplete suffixes.
std::string sanitize_utf8(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = s[i];
    if (c < 0x80) {
      out.push_back(s[i++]);
      continue;
    }
    const size_t n = c < 0xC2 || c > 0xF4 ? 0 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
    size_t j = 1;
    while (j < n && i + j < s.size()) {
      const unsigned char b = s[i + j];
      if ((b & 0xC0) != 0x80) break;
      if (j == 1 && ((c == 0xE0 && b < 0xA0) || (c == 0xED && b >= 0xA0) ||
                     (c == 0xF0 && b < 0x90) || (c == 0xF4 && b >= 0x90))) break;
      ++j;
    }
    if (j == n) out.append(s.data() + i, n);
    else out += "\xEF\xBF\xBD";
    i += j;
  }
  return out;
}

std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 16);
  for (unsigned char c : sanitize_utf8(s)) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20u) {
          constexpr char hex[] = "0123456789abcdef";
          out += "\\u00";
          out += hex[c >> 4];
          out += hex[c & 15];
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

// Return prefix length of `s` that ends on a complete UTF-8 codepoint boundary.
size_t utf8_complete_len(std::string_view s) {
  size_t n = s.size();
  if (n == 0) return 0;
  // Walk back at most 3 continuation bytes (10xxxxxx)
  size_t back = 0;
  while (back < 3 && back < n && (static_cast<unsigned char>(s[n - 1 - back]) & 0xC0u) == 0x80u) {
    ++back;
  }
  if (back == n) return n;
  const size_t lead_pos = n - 1 - back;
  const unsigned char lead = static_cast<unsigned char>(s[lead_pos]);
  size_t need = 1;
  if ((lead & 0x80u) == 0x00u) need = 1;
  else if ((lead & 0xE0u) == 0xC0u) need = 2;
  else if ((lead & 0xF0u) == 0xE0u) need = 3;
  else if ((lead & 0xF8u) == 0xF0u) need = 4;
  else return n;  // invalid byte, flush as-is
  const size_t have = n - lead_pos;
  return (have < need) ? lead_pos : n;
}

bool send_all(int fd, std::string_view data) {
  const char* p = data.data();
  size_t rem = data.size();
  while (rem > 0) {
    const ssize_t w = ::send(fd, p, rem, MSG_NOSIGNAL);
    if (w <= 0) return false;
    p += w;
    rem -= static_cast<size_t>(w);
  }
  return true;
}

void send_json_response(int fd, int status, const char* status_text, std::string_view body) {
  std::string hdr = "HTTP/1.1 " + std::to_string(status) + " " + status_text +
      "\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: " +
      std::to_string(body.size()) +
      "\r\nAccess-Control-Allow-Origin: *\r\n"
      "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
      "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
      "Connection: close\r\n\r\n";
  hdr += body;
  send_all(fd, hdr);
}

struct HttpRequest {
  std::string method;
  std::string path;
  std::string body;
};

bool read_http_request(int fd, HttpRequest& req) {
  std::string buf;
  buf.reserve(4096);
  char tmp[4096];
  size_t hdr_end = std::string::npos;

  // Read until \r\n\r\n (cap header at 64 KiB)
  while (hdr_end == std::string::npos) {
    if (buf.size() > 65536) return false;
    const ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
    if (r <= 0) return false;
    buf.append(tmp, static_cast<size_t>(r));
    hdr_end = buf.find("\r\n\r\n");
  }

  // Parse request line
  const size_t line_end = buf.find("\r\n");
  if (line_end == std::string::npos) return false;
  const std::string_view line(buf.data(), line_end);
  const size_t sp1 = line.find(' ');
  if (sp1 == std::string_view::npos) return false;
  const size_t sp2 = line.find(' ', sp1 + 1);
  if (sp2 == std::string_view::npos) return false;
  req.method = std::string(line.substr(0, sp1));
  req.path = std::string(line.substr(sp1 + 1, sp2 - sp1 - 1));
  // Strip query string from path
  const size_t qm = req.path.find('?');
  if (qm != std::string::npos) req.path.resize(qm);

  // Parse Content-Length header (case-insensitive)
  size_t content_len = 0;
  size_t pos = line_end + 2;
  while (pos < hdr_end) {
    const size_t next = buf.find("\r\n", pos);
    if (next == std::string::npos || next > hdr_end) break;
    const std::string_view hline(buf.data() + pos, next - pos);
    const size_t colon = hline.find(':');
    if (colon != std::string_view::npos) {
      std::string key(hline.substr(0, colon));
      for (char& c : key) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      if (key == "content-length") {
        std::string_view val = hline.substr(colon + 1);
        while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.remove_prefix(1);
        content_len = static_cast<size_t>(std::strtoull(std::string(val).c_str(), nullptr, 10));
      }
    }
    pos = next + 2;
  }

  if (content_len > (32ULL << 20)) return false;  // 32 MiB body safety cap
  const size_t body_start = hdr_end + 4;
  req.body = buf.substr(body_start);
  while (req.body.size() < content_len) {
    const size_t want = std::min(sizeof(tmp), content_len - req.body.size());
    const ssize_t r = ::recv(fd, tmp, want, 0);
    if (r <= 0) return false;
    req.body.append(tmp, static_cast<size_t>(r));
  }
  if (req.body.size() > content_len) req.body.resize(content_len);
  return true;
}

std::string_view trim_ws(std::string_view s) {
  auto is_ws = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
  while (!s.empty() && is_ws(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
  while (!s.empty() && is_ws(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
  return s;
}

std::string strip_gemma4_thinking(std::string_view s) {
  std::string out;
  size_t pos = 0;
  const std::string_view close_tag = "<channel|>";
  const std::string_view open_tag = "<|channel>";
  while (pos < s.size()) {
    const size_t cpos = s.find(close_tag, pos);
    const std::string_view part = (cpos == std::string_view::npos) ? s.substr(pos) : s.substr(pos, cpos - pos);
    const size_t opos = part.find(open_tag);
    if (opos != std::string_view::npos) {
      out.append(part.data(), opos);
    } else {
      out.append(part.data(), part.size());
    }
    if (cpos == std::string_view::npos) break;
    pos = cpos + close_tag.size();
  }
  const std::string_view tv = trim_ws(out);
  return std::string(tv.data(), tv.size());
}

struct PromptSegment {
  enum class Kind { Text, ImageUrl };
  Kind kind;
  std::string value;
};

// Keep adjacent text together so chat template boundaries and BPE merges
// are identical to a single text prompt. Only image parts split the text.
bool render_gemma4_messages(const g4x::json_min::Value& msgs, bool enable_thinking,
                            std::vector<PromptSegment>& segments, size_t& trailing_sys_byte_off,
                            std::string& err) {
  size_t image_count = 0;
  std::string out = "<bos>";
  bool emitted_think_header = false;
  bool first_role_checked = false;

  size_t last_valid_idx = msgs.arr_val.size();
  for (size_t idx = msgs.arr_val.size(); idx > 0; --idx) {
    const auto& m = msgs.arr_val[idx - 1];
    if (m.is_object()) {
      const auto* r_v = m.find("role");
      if (r_v && r_v->is_string()) { last_valid_idx = idx - 1; break; }
    }
  }

  size_t valid_seen = 0;
  bool open_model_turn = false;
  for (size_t idx = 0; idx < msgs.arr_val.size(); ++idx) {
    const auto& m = msgs.arr_val[idx];
    if (!m.is_object()) continue;
    const auto* r_v = m.find("role");
    const auto* c_v = m.find("content");
    if (!r_v || !r_v->is_string()) continue;
    const std::string& role = r_v->str_val;

    if (!first_role_checked) {
      first_role_checked = true;
      if (enable_thinking && role != "system" && role != "developer") {
        out += "<|turn>system\n<|think|>\n<turn|>\n";
        emitted_think_header = true;
      }
    }
    if (open_model_turn && role != "assistant") {
      out += "<turn|>\n";
      open_model_turn = false;
    }
    if (!image_count && idx == last_valid_idx && valid_seen > 0 &&
        (role == "system" || role == "developer")) {
      trailing_sys_byte_off = out.size();
    }
    const bool is_leading = (valid_seen == 0);
    ++valid_seen;

    const bool leading_system = is_leading && (role == "system" || role == "developer");
    if (leading_system) {
      out += "<|turn>system\n";
      if (enable_thinking && !emitted_think_header) {
        out += "<|think|>\n";
        emitted_think_header = true;
      }
    } else if (role == "assistant") {
      if (!open_model_turn) out += "<|turn>model\n";
      open_model_turn = true;
    } else {
      out += "<|turn>" + role + "\n";
    }

    auto append_text = [&](const std::string& text) {
      if (role == "assistant") out += strip_gemma4_thinking(text);
      else out += trim_ws(text);
    };
    if (c_v && c_v->is_string()) {
      append_text(c_v->str_val);
    } else if (c_v && c_v->is_array()) {
      for (const auto& part : c_v->arr_val) {
        const auto* ty = part.find("type");
        const auto* iu = part.find("image_url");
        if (iu || (ty && ty->is_string() && (ty->str_val == "image_url" || ty->str_val == "image"))) {
          const auto* url = iu && iu->is_object() ? iu->find("url") : iu;
          if (!url || !url->is_string() || trim_ws(url->str_val).empty() ||
              url->str_val.find('\0') != std::string::npos) {
            err = "Invalid or empty image_url";
            return false;
          }
          if (++image_count > g4x::vision::kMaxImages) {
            err = "At most 8 images per request";
            return false;
          }
          if (!out.empty()) segments.push_back({PromptSegment::Kind::Text, std::move(out)});
          out.clear();
          segments.push_back({PromptSegment::Kind::ImageUrl, url->str_val});
        } else if (const auto* tv = part.find("text"); tv && tv->is_string()) {
          append_text(tv->str_val);
          if (leading_system) out += ' ';
        }
      }
    }
    if (role != "assistant") out += "<turn|>\n";
  }
  if (open_model_turn) {
    out += "<turn|>\n";
  }
  out += "<|turn>model\n";
  if (!enable_thinking) {
    out += "<|channel>thought\n<channel|>";
  }
  segments.push_back({PromptSegment::Kind::Text, std::move(out)});
  return true;
}

// Only matches touching the newly appended bytes can be new.
size_t find_stop_seq(const std::string& text, size_t previous_size,
                     const std::vector<std::string>& stops) {
  size_t best = std::string::npos;
  for (const auto& st : stops) {
    if (st.empty()) continue;
    const size_t start = previous_size >= st.size() ? previous_size - st.size() + 1 : 0;
    const size_t p = text.find(st, start);
    if (p != std::string::npos && (best == std::string::npos || p < best)) {
      best = p;
    }
  }
  return best;
}

}  // namespace

int main(int argc, char** argv) {
  g4x::EngineConfig cfg;
  if (const char* env = std::getenv("G4X_MODEL_DIR"); env && *env) cfg.model_dir = env;
  std::string mtp_path;
  std::string dflash_dir;
  std::string eagle3_dir;
  bool rebuild_eagle3_q4 = false;
  int dflash_block = 16;
  bool dflash_adaptive = true;
  bool rebuild_dflash_q4 = false;
  std::string host = "127.0.0.1";
  std::string model_name = "gemma-4-26b-a4b-it-heretic-fitq-4.5bpw";
  int port = 8080;
  int spec_k = 5;
  float spec_pmin = 0.55f;
  bool user_spec_k = false;
  bool user_spec_pmin = false;
  int tree_nodes = 8;
  int tree_depth = 6;
  int tree_mode = -1;  // -1=default linear, 1=opt-in --tree, 0=auto
  bool mtp_full_vocab = false;
  std::string mtp_shortlist_path;
  const char* file_images_env = std::getenv("G4X_ALLOW_FILE_IMAGES");
  bool allow_file_images = file_images_env && std::strcmp(file_images_env, "1") == 0;
  bool use_prompt_lookup = false;  // Opt-in via --prompt-lookup

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) cfg.model_dir = argv[++i];
    else if (a == "--mtp" && i + 1 < argc) mtp_path = argv[++i];
    else if (a == "--dflash" && i + 1 < argc) dflash_dir = argv[++i];
    else if (a == "--eagle3" && i + 1 < argc) eagle3_dir = argv[++i];
    else if (a == "--rebuild-eagle3-q4") rebuild_eagle3_q4 = true;
    else if (a == "--dflash-block" && i + 1 < argc) dflash_block = std::atoi(argv[++i]);
    else if (a == "--dflash-adaptive") dflash_adaptive = true;
    else if (a == "--no-dflash-adaptive") dflash_adaptive = false;
    else if (a == "--rebuild-dflash-q4") rebuild_dflash_q4 = true;
    else if (a == "--host" && i + 1 < argc) host = argv[++i];
    else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
    else if (a == "--ctx" && i + 1 < argc) cfg.max_ctx = std::atoi(argv[++i]);
    else if (a == "--vram-budget" && i + 1 < argc) cfg.vram_budget_mib = std::atoi(argv[++i]);
    else if (a == "--spec-k" && i + 1 < argc) { spec_k = std::atoi(argv[++i]); user_spec_k = true; }
    else if (a == "--spec-pmin" && i + 1 < argc) { spec_pmin = std::atof(argv[++i]); user_spec_pmin = true; }
    else if (a == "--tree-nodes" && i + 1 < argc) tree_nodes = std::atoi(argv[++i]);
    else if (a == "--tree-depth" && i + 1 < argc) tree_depth = std::atoi(argv[++i]);
    else if (a == "--tree") tree_mode = 1;
    else if (a == "--no-tree") tree_mode = -1;
    else if (a == "--moe-topk" && i + 1 < argc) cfg.moe_topk = std::atoi(argv[++i]);
    else if (a == "--moe-wthr" && i + 1 < argc) cfg.moe_wthr = std::atof(argv[++i]);
    else if (a == "--mtp-full-vocab") mtp_full_vocab = true;
    else if (a == "--mtp-shortlist" && i + 1 < argc) mtp_shortlist_path = argv[++i];
    else if (a == "--lm-shortlist" && i + 1 < argc) cfg.lm_shortlist_path = argv[++i];
    else if (a == "--no-verify-graph") cfg.verify_cuda_graph = false;
    else if (a == "--vram-q2") cfg.vram_q2 = true;
    else if (a == "--vram-mixed" && i + 1 < argc) cfg.vram_mixed_exact = std::atoi(argv[++i]);
    else if (a == "--pcie-frac" && i + 1 < argc) cfg.pcie_frac = std::atof(argv[++i]);
    else if (a == "--expert-profile" && i + 1 < argc) cfg.expert_profile_path = argv[++i];
    else if (a == "--expert-profile-ro") cfg.expert_profile_readonly = true;
    else if (a == "--no-pin-ram") cfg.pin_ram_experts = false;
    else if (a == "--allow-file-images") allow_file_images = true;
    else if (a == "--prompt-lookup") use_prompt_lookup = true;
    else if (a == "--no-prompt-lookup") use_prompt_lookup = false;
    else if (a == "--model-name" && i + 1 < argc) model_name = argv[++i];
    else if (a == "--dense-q8") { cfg.dense_q4 = false; cfg.dense_q4_mask = 0; cfg.dense_q6_mask = 0; }
    else if (a == "--dense-q4-mask" && i + 1 < argc) { cfg.dense_q4_mask = std::atoi(argv[++i]); cfg.dense_q4 = ((cfg.dense_q4_mask | cfg.dense_q6_mask) != 0); }
    else if (a == "--dense-q6-mask" && i + 1 < argc) { cfg.dense_q6_mask = std::atoi(argv[++i]); cfg.dense_q4 = ((cfg.dense_q4_mask | cfg.dense_q6_mask) != 0); }
    else if (a == "--rebuild-q4") cfg.rebuild_q4_cache = true;
    else if (a == "--all-cpu") cfg.all_cpu_experts = true;
    else if (a == "--exact") cfg.exact_f32 = true;
    else if (a == "--kv-fp16") cfg.kv_fp16 = true;
    else if (a == "--kv-tq") cfg.kv_tq = true;
    else if (a == "--cold-q2") cfg.cold_q2 = true;
    else if (a == "--cold-q2-thr" && i + 1 < argc) cfg.cold_q2_hobbit_thr = std::atof(argv[++i]);
    else if (a == "--case-skip" && i + 1 < argc) cfg.case_skip_thr = std::atof(argv[++i]);
    else if (a == "--moe-spec-budget" && i + 1 < argc) cfg.moe_spec_budget = std::atoi(argv[++i]);
    else if (a == "--rebuild-cold-q2") { cfg.cold_q2 = true; cfg.rebuild_cold_q2 = true; }
    else if (a == "--auto-balance") cfg.auto_balance = true;
    else if (a == "--help" || a == "-h") {
      std::printf(
          "Usage: g4x-serve [options]\n"
          "  --model <dir>            FITQ 1.0 model directory\n"
          "  --mtp <gguf>             Optional Gemma 4 MTP assistant drafter GGUF\n"
          "  --dflash <dir>           Optional Gemma 4 DFlash block-diffusion drafter dir\n"
          "  --dflash-block <K>       DFlash block size 2..16 (default 16, adaptive 3..K on; use --no-dflash-adaptive to disable)\n"
          "  --dflash-adaptive        Enable EMA adaptive DFlash block size (3..K, default on)\n"
          "  --rebuild-dflash-q4      Force rebuild of DFlash Q4_0_MR sidecar\n"
          "  --eagle3 <dir>           Optional Gemma 4 1-layer EAGLE-3 drafter dir\n"
          "  --rebuild-eagle3-q4      Force rebuild of EAGLE-3 Q4_0 sidecar (.g4x_e3q4)\n"
          "  --host <ip>              Bind address (default 127.0.0.1)\n"
          "  --port <port>            Listen port (default 8080)\n"
          "  --ctx <tokens>           Max context length (default 16384)\n"
          "  --vram-budget <MiB>      VRAM budget cap (default 7650)\n"
          "  --spec-k <N>             MTP max draft length (default 5, 6 with --vram-q2)\n"
          "  --spec-pmin <F>          MTP cumulative confidence threshold (default 0.55, 0.45 with --vram-q2)\n"
          "  --tree                   Enable opt-in Skinny Tree-MTP drafting (higher tok/st on stochastic chat)\n"
          "  --no-tree                Force linear Conditional WHILE+IF MTP drafting\n"
          "  --tree-nodes <N>         Max Tree-MTP nodes (default 8)\n"
          "  --tree-depth <D>         Max Tree-MTP depth (default 6)\n"
          "  --mtp-full-vocab         Disable FR-Spec 32K KO+EN MTP shortlist (use full 262K vocab)\n"
          "  --mtp-shortlist <path>   Build FR-Spec 32K shortlist from G4X_SHORTLIST_V1 or UTF-8 corpus\n"
          "  --lm-shortlist <path>    Opt-in target LM head vocab shortlist (G4X_SHORTLIST_V1, e.g. 80K; frees ~272 MiB VRAM)\n"
          "  --no-verify-graph        Disable target verify pre-MoE CUDA Graph capture (R in 2..8)\n"
          "  --vram-q2                Store all VRAM-resident MoE experts as GPU-native Q2_LM (2.25 bpw)\n"
          "  --vram-mixed <N>         HOBBIT-VRAM: keep top N hottest experts exact 4.5bpw, rest Q2_LM\n"
          "  --moe-topk <K>           Opt-in middle-layer MoE top-K pruning (4..8, default 8=off, L0/L29 full)\n"
          "  --moe-wthr <F>           Opt-in middle-layer MoE cum-weight pruning threshold (default 0=off)\n"
          "  --pcie-frac <F>          Decode cold-miss PCIe DMA offload fraction (default 0.0)\n"
          "  --expert-profile <path>  Load/save learned VRAM expert hit profile\n"
          "  --expert-profile-ro      Load expert profile read-only (do not overwrite on exit)\n"
          "  --dense-q8               Use original Plain8 (8.00 bpw) dense weights instead of Q4 sidecar\n"
          "  --kv-tq                  Enable Google TurboQuant KV cache (3b LM+1b QJL K, 4b LM V)\n"
          "  --cold-q2                Enable Q2_LM (2.25 bpw) cold-RAM CPU experts (hot VRAM stays 4.5bpw)\n"
          "  --cold-q2-thr <F>        HOBBIT rel-weight threshold for exact 4.5bpw fallback (default 0.45, 0=all Q2)\n"
          "  --case-skip <F>          Opt-in CASE (arXiv:2612.18209) cold-expert skip threshold (default 0=off)\n"
          "  --moe-spec-budget <N>    Opt-in MoE-Spec (arXiv:2602.16052) cold-expert cap/verify layer (default 0=off)\n"
          "  --auto-balance           Enable FreeToken Roofline dynamic CPU/GPU cold-expert split\n"
          "  --rebuild-cold-q2        Force rebuild of model.fitq.g4x_cold_q2 sidecar\n"
          "  --rebuild-q4             Force rebuild of model.fitq.g4x_q4 sidecar\n"
          "  --no-pin-ram             Disable contiguous pinned RAM expert arena\n"
          "  --allow-file-images      Allow local file:// image URLs (trusted clients only)\n"
          "  --exact                  Exact FP32 reference path (no Vision or MTP)\n"
          "  --kv-fp16                FP16 KV cache (no Vision or MTP)\n"
          "  --prompt-lookup          Enable opt-in context prompt-lookup auxiliary drafter\n"
          "  --model-name <id>        Reported OpenAI model id\n");
      return 0;
    }
  }
  if (cfg.model_dir.empty()) {
    std::fprintf(stderr, "Error: --model <dir> (or G4X_MODEL_DIR) is required.\n");
    return 1;
  }
  if (cfg.max_ctx < 3) {
    std::fprintf(stderr, "Error: --ctx must allow a prompt and generation.\n");
    return 1;
  }
  if (!mtp_path.empty() && (cfg.kv_fp16 || cfg.exact_f32)) {
    std::fprintf(stderr, "Error: --mtp is incompatible with --kv-fp16 or --exact.\n");
    return 1;
  }
  if (!dflash_dir.empty()) cfg.mtp_vram_reserve_mib = g4x::DFlashDrafter::vram_reserve_mib(cfg.max_ctx);
  else if (!eagle3_dir.empty()) cfg.mtp_vram_reserve_mib = 165;
  else if (!mtp_path.empty()) cfg.mtp_vram_reserve_mib = mtp_full_vocab ? 240 : 115;
  if (cfg.vram_q2 && !user_spec_k) spec_k = 6;
  if (cfg.vram_q2 && !user_spec_pmin) spec_pmin = 0.45f;

  ::signal(SIGPIPE, SIG_IGN);
  ::signal(SIGINT, handle_signal);
  ::signal(SIGTERM, handle_signal);

  g4x::Tokenizer tok;
  std::string err;
  if (!tok.load((cfg.model_dir + "/tokenizer.json").c_str(), &err)) {
    std::fprintf(stderr, "[g4x-serve] Tokenizer load failed: %s\n", err.c_str());
    return 1;
  }

  g4x::Gemma4Engine engine;
  if (!engine.load(cfg, &err)) {
    std::fprintf(stderr, "[g4x-serve] Engine load failed: %s\n", err.c_str());
    return 1;
  }

  g4x::MtpDrafter mtp;
  g4x::DFlashDrafter dflash;
  g4x::Eagle3Drafter eagle3;
  const int32_t* cur_prefill_toks = nullptr;
  if (!eagle3_dir.empty()) {
    if (!eagle3.load(eagle3_dir, cfg.max_ctx, rebuild_eagle3_q4, &err)) {
      std::fprintf(stderr, "[g4x-serve] EAGLE-3 drafter load failed: %s\n", err.c_str());
      return 1;
    }
    engine.enable_dflash_tap(eagle3.target_layer_ids(), [&](const float* h_tap, int n_rows, int p0) {
      if (cur_prefill_toks) eagle3.inject_prefill_from_host(engine, cur_prefill_toks + p0, h_tap, n_rows, p0);
    });
  } else if (!dflash_dir.empty()) {
    if (!dflash.load(dflash_dir, cfg.max_ctx, rebuild_dflash_q4, &err)) {
      std::fprintf(stderr, "[g4x-serve] DFlash drafter load failed: %s\n", err.c_str());
      return 1;
    }
    engine.enable_dflash_tap(dflash.target_layer_ids(), [&](const float* h_tap, int n_rows, int p0) {
      dflash.inject_from_host(engine, h_tap, n_rows, p0);
    });
  } else if (!mtp_path.empty()) {
    std::vector<int32_t> shortlist;
    const std::vector<int32_t>* sl_ptr = nullptr;
    if (!mtp_full_vocab) {
      shortlist = mtp_shortlist_path.empty()
          ? tok.build_ko_en_shortlist(32768)
          : tok.build_corpus_shortlist(mtp_shortlist_path, 32768);
      sl_ptr = &shortlist;
    }
    if (!mtp.load(mtp_path.c_str(), &err, sl_ptr)) {
      std::fprintf(stderr, "[g4x-serve] MTP drafter load failed: %s\n", err.c_str());
      return 1;
    }
  }

  // Create listening TCP socket
  const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (lfd < 0) {
    std::perror("[g4x-serve] socket");
    return 1;
  }
  int yes = 1;
  ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) <= 0) {
    std::fprintf(stderr, "[g4x-serve] Invalid host IP: %s\n", host.c_str());
    ::close(lfd);
    return 1;
  }
  if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    std::perror("[g4x-serve] bind");
    ::close(lfd);
    return 1;
  }
  if (::listen(lfd, 16) < 0) {
    std::perror("[g4x-serve] listen");
    ::close(lfd);
    return 1;
  }

  std::printf("[g4x-serve] Listening on http://%s:%d | model=%s | ctx=%d | mtp=%s | eagle3=%s\n",
              host.c_str(), port, model_name.c_str(), cfg.max_ctx,
              mtp.is_loaded() ? "ON" : "OFF",
              eagle3.is_loaded() ? "ON" : "OFF");
  std::fflush(stdout);

  // Persistent KV prefix cache state across multi-turn requests (plus zero-VRAM SWA ring checkpoint)
  std::vector<int32_t> cached_tokens;
  size_t kv_written_max = 0;
  size_t swa_valid_min = 0;
  auto note_kv_written = [&](size_t end_pos) {
    if (end_pos > kv_written_max) kv_written_max = end_pos;
    if (kv_written_max > static_cast<size_t>(g4x::spec::kSwaKvCap)) {
      swa_valid_min = std::max(swa_valid_min, kv_written_max - static_cast<size_t>(g4x::spec::kSwaKvCap));
    }
  };
  g4x::Gemma4Engine::SwaKvSnapshot swa_ckpt;
  std::vector<int32_t> swa_ckpt_tokens;
  uint64_t req_seq = 0;

  while (!g_stop_server.load(std::memory_order_relaxed)) {
    pollfd pfd{};
    pfd.fd = lfd;
    pfd.events = POLLIN;
    const int pr = ::poll(&pfd, 1, 200);
    if (pr <= 0) continue;

    sockaddr_in caddr{};
    socklen_t clen = sizeof(caddr);
    const int cfd = ::accept(lfd, reinterpret_cast<sockaddr*>(&caddr), &clen);
    if (cfd < 0) continue;
    ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
    timeval tv{30, 0};
    ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    HttpRequest req;
    if (!read_http_request(cfd, req)) {
      ::close(cfd);
      continue;
    }

    if (req.method == "OPTIONS") {
      send_json_response(cfd, 204, "No Content", "");
      ::close(cfd);
      continue;
    }

    if (req.method == "GET" && req.path == "/health") {
      const std::string body = "{\"status\":\"ok\",\"engine\":\"g4x\",\"model\":\"" +
          json_escape(model_name) + "\",\"max_ctx\":" + std::to_string(cfg.max_ctx) +
          ",\"vram_experts\":" + std::to_string(engine.stats().vram_experts) +
          ",\"total_experts\":" + std::to_string(engine.stats().total_experts) +
          ",\"mtp\":" + (mtp.is_loaded() ? "true" : "false") +
          ",\"eagle3\":" + (eagle3.is_loaded() ? "true" : "false") +
          ",\"cached_tokens\":" + std::to_string(cached_tokens.size()) + "}";
      send_json_response(cfd, 200, "OK", body);
      ::close(cfd);
      continue;
    }

    if (req.method == "GET" && req.path == "/v1/models") {
      const long long now_ts = static_cast<long long>(std::time(nullptr));
      const std::string body = "{\"object\":\"list\",\"data\":[{\"id\":\"" +
          json_escape(model_name) + "\",\"object\":\"model\",\"created\":" +
          std::to_string(now_ts) + ",\"owned_by\":\"g4x\"}]}";
      send_json_response(cfd, 200, "OK", body);
      ::close(cfd);
      continue;
    }

    if (req.method == "POST" && req.path == "/v1/chat/completions") {
      g4x::json_min::Value root;
      std::string jerr;
      g4x::json_min::Parser parser(req.body);
      if (!parser.parse(root, &jerr) || !root.is_object()) {
        send_json_response(cfd, 400, "Bad Request",
                           "{\"error\":{\"message\":\"Invalid JSON: " + json_escape(jerr) + "\"}}");
        ::close(cfd);
        continue;
      }

      const auto* msgs = root.find("messages");
      if (!msgs || !msgs->is_array() || msgs->arr_val.empty()) {
        send_json_response(cfd, 400, "Bad Request",
                           "{\"error\":{\"message\":\"Missing non-empty messages array\"}}");
        ::close(cfd);
        continue;
      }

      int max_tokens = 512;
      if (const auto* v = root.find("max_tokens"); v && v->is_number())
        max_tokens = static_cast<int>(std::clamp(v->as_double(), 1.0, static_cast<double>(cfg.max_ctx)));
      else if (const auto* v2 = root.find("max_completion_tokens"); v2 && v2->is_number())
        max_tokens = static_cast<int>(std::clamp(v2->as_double(), 1.0, static_cast<double>(cfg.max_ctx)));

      g4x::SamplingParams sp;
      if (const auto* v = root.find("temperature"); v && v->is_number())
        sp.temperature = static_cast<float>(v->as_double());
      if (const auto* v = root.find("top_p"); v && v->is_number())
        sp.top_p = static_cast<float>(v->as_double());
      if (const auto* v = root.find("top_k"); v && v->is_number())
        sp.top_k = static_cast<int>(v->as_double());
      if (const auto* v = root.find("min_p"); v && v->is_number())
        sp.min_p = static_cast<float>(v->as_double());
      if (const auto* v = root.find("repeat_penalty"); v && v->is_number())
        sp.repeat_penalty = static_cast<float>(v->as_double());
      else if (const auto* v2 = root.find("repetition_penalty"); v2 && v2->is_number())
        sp.repeat_penalty = static_cast<float>(v2->as_double());
      if (const auto* v = root.find("presence_penalty"); v && v->is_number())
        sp.presence_penalty = static_cast<float>(v->as_double());
      if (const auto* v = root.find("frequency_penalty"); v && v->is_number())
        sp.frequency_penalty = static_cast<float>(v->as_double());
      if (const auto* v = root.find("penalty_last_n"); v && v->is_number())
        sp.repeat_last_n = std::max(0, static_cast<int>(v->as_double()));
      else if (const auto* v2 = root.find("repeat_last_n"); v2 && v2->is_number())
        sp.repeat_last_n = std::max(0, static_cast<int>(v2->as_double()));

      bool stream = false;
      if (const auto* v = root.find("stream"); v && v->is_bool()) stream = v->bool_val;
      bool enable_thinking = false;
      if (const auto* v = root.find("enable_thinking"); v && v->is_bool()) enable_thinking = v->bool_val;
      if (const auto* kw = root.find("chat_template_kwargs"); kw && kw->is_object()) {
        if (const auto* et = kw->find("enable_thinking"); et && et->is_bool())
          enable_thinking = et->bool_val;
      }

      uint64_t rng = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
      if (const auto* v = root.find("seed"); v && v->is_number())
        rng = static_cast<uint64_t>(v->int_val);

      std::vector<std::string> stop_seqs;
      if (const auto* v = root.find("stop")) {
        if (v->is_string() && !v->str_val.empty()) stop_seqs.push_back(v->str_val);
        else if (v->is_array()) {
          for (const auto& sv : v->arr_val) {
            if (sv.is_string() && !sv.str_val.empty()) stop_seqs.push_back(sv.str_val);
          }
        }
      }

      std::vector<PromptSegment> segments;
      size_t trailing_sys_byte_off = 0;
      std::string img_err_msg;
      bool img_err = !render_gemma4_messages(*msgs, enable_thinking, segments,
                                            trailing_sys_byte_off, img_err_msg);
      std::vector<int32_t> prompt_ids;
      size_t stable_prefix_len = 0;
      std::vector<std::vector<float>> img_embs;
      img_embs.reserve(8);
      std::vector<g4x::Gemma4Engine::ImageSpan> img_spans;
      auto append_tokens = [&](std::string_view text) {
        const auto ids = tok.encode(text, false);
        prompt_ids.insert(prompt_ids.end(), ids.begin(), ids.end());
      };
      for (const auto& seg : segments) {
        if (img_err) break;
        if (seg.kind == PromptSegment::Kind::Text) {
          std::string_view text = seg.value;
          if (segments.size() == 1 && trailing_sys_byte_off > 0) {
            append_tokens(text.substr(0, trailing_sys_byte_off));
            stable_prefix_len = prompt_ids.size();
            text.remove_prefix(trailing_sys_byte_off);
          }
          append_tokens(text);
          continue;
        }

        if (img_embs.size() >= 8) {
          img_err_msg = "Too many images in a single request (max 8)";
          img_err = true;
          break;
        }
        const std::string& url = seg.value;
        int n_soft = 0, pw = 0, ph = 0;
        double vms = 0.0;
        auto& emb = img_embs.emplace_back();
        bool ok = false;
        if (cfg.exact_f32 || cfg.kv_fp16) {
          img_err_msg = "Vision is incompatible with --exact or --kv-fp16";
        } else if (url.rfind("data:", 0) == 0) {
          const size_t comma = url.find(',');
          std::vector<uint8_t> raw;
          if (comma == std::string::npos || comma < 12 || url.compare(comma - 7, 7, ";base64") ||
              !g4x::vision::decode_base64(url.substr(comma + 1), raw)) {
            img_err_msg = "Malformed base64 image URL";
          } else {
            ok = engine.encode_image_bytes(raw.data(), raw.size(), emb, n_soft, pw, ph, vms, &img_err_msg);
          }
        } else if (allow_file_images && url.rfind("file://", 0) == 0 && url.size() > 7) {
          ok = engine.encode_image_file(url.substr(7), emb, n_soft, pw, ph, vms, &img_err_msg);
        } else {
          img_err_msg = "Unsupported or disabled image_url (use a base64 data URL)";
        }
        if (!ok) {
          img_err = true;
          break;
        }
        std::printf("[g4x-serve] Vision encoded %dx%d -> %d soft tokens in %.1f ms\n", pw, ph, n_soft, vms);
        prompt_ids.push_back(g4x::vision::kBoiTokenId);
        const int start_idx = static_cast<int>(prompt_ids.size());
        prompt_ids.insert(prompt_ids.end(), n_soft, g4x::vision::kImageTokenId);
        prompt_ids.push_back(g4x::vision::kEoiTokenId);
        img_spans.push_back({start_idx, n_soft, emb.data()});
      }
      if (img_err) {
        send_json_response(cfd, 400, "Bad Request",
                           "{\"error\":{\"message\":\"Vision error: " + json_escape(img_err_msg) + "\"}}");
        ::close(cfd);
        continue;
      }
      if (prompt_ids.empty() || prompt_ids.size() >= static_cast<size_t>(cfg.max_ctx - 1)) {
        send_json_response(cfd, 400, "Bad Request",
                           "{\"error\":{\"message\":\"Prompt exceeds max_ctx\"}}");
        ::close(cfd);
        continue;
      }
      max_tokens = std::clamp(max_tokens, 1, cfg.max_ctx - static_cast<int>(prompt_ids.size()) - 1);

      // SWA-safe KV prefix cache reuse (with zero-VRAM SWA ring checkpoint restore for trailing system turns)
      size_t lcp = 0;
      bool restored_ckpt = false;
      const bool cacheable = img_spans.empty() && !dflash.is_loaded() && !eagle3.is_loaded();
      if (cacheable) {
        const size_t lim = std::min(cached_tokens.size(), prompt_ids.size());
        while (lcp < lim && cached_tokens[lcp] == prompt_ids[lcp]) ++lcp;
        if (lcp > 0) {
          const size_t need_min = (lcp > static_cast<size_t>(g4x::spec::kSwaWindow))
                                      ? (lcp - static_cast<size_t>(g4x::spec::kSwaWindow))
                                      : 0;
          const bool swa_safe = (need_min >= swa_valid_min) &&
                                ((kv_written_max <= static_cast<size_t>(g4x::spec::kSwaKvCap)) ||
                                 (need_min >= kv_written_max - static_cast<size_t>(g4x::spec::kSwaKvCap)));
          if (!swa_safe) lcp = 0;
        }
        if (lcp >= prompt_ids.size()) lcp = prompt_ids.size() - 1;

        // If SWA ring wrapped past `lcp`, check if our host-RAM SWA checkpoint matches a longer stable prefix!
        if (swa_ckpt.pos > 0 && static_cast<size_t>(swa_ckpt.pos) == swa_ckpt_tokens.size() &&
            swa_ckpt_tokens.size() < prompt_ids.size() && swa_ckpt_tokens.size() > lcp) {
          if (std::equal(swa_ckpt_tokens.begin(), swa_ckpt_tokens.end(), prompt_ids.begin())) {
            if (engine.restore_swa_kv_snapshot(swa_ckpt)) {
              lcp = swa_ckpt_tokens.size();
              kv_written_max = lcp;
              swa_valid_min = (lcp > static_cast<size_t>(g4x::spec::kSwaWindow))
                                  ? (lcp - static_cast<size_t>(g4x::spec::kSwaWindow))
                                  : 0;
              restored_ckpt = true;
            }
          }
        }
      }
      if (lcp == 0) {
        engine.reset_kv();
        if (eagle3.is_loaded()) { eagle3.reset_kv(); eagle3.reset_stochastic_ema(); }
        if (dflash.is_loaded()) dflash.reset_kv();
        if (mtp.is_loaded()) mtp.reset_stochastic_ema();
        kv_written_max = 0;
        swa_valid_min = 0;
        swa_ckpt.pos = 0;
        swa_ckpt_tokens.clear();
      } else if (lcp < static_cast<size_t>(swa_ckpt.pos)) {
        // Upcoming prefill will overwrite Global KV positions >= lcp, so invalidate any deeper checkpoint.
        swa_ckpt.pos = 0;
        swa_ckpt_tokens.clear();
      }

      const auto tp0 = std::chrono::steady_clock::now();
      int32_t next_tok = 0;
      const int n_eval = static_cast<int>(prompt_ids.size() - lcp);
      cur_prefill_toks = prompt_ids.data();
      const bool stochastic = sp.is_stochastic();
      int32_t* pp_tok_ptr = stochastic ? nullptr : &next_tok;
      bool pp_ok = false;
      const bool want_ckpt = cacheable &&
                             stable_prefix_len >= 512 && stable_prefix_len < prompt_ids.size() &&
                             (prompt_ids.size() - stable_prefix_len) >= 128 && lcp < stable_prefix_len;
      if (!img_spans.empty()) {
        pp_ok = engine.prefill_multimodal(prompt_ids.data(), static_cast<int>(prompt_ids.size()), 0,
                                          img_spans, pp_tok_ptr, nullptr, &err);
      } else if (want_ckpt) {
        const int n_pre = static_cast<int>(stable_prefix_len - lcp);
        const int n_suf = static_cast<int>(prompt_ids.size() - stable_prefix_len);
        pp_ok = engine.prefill_tokens(prompt_ids.data() + lcp, n_pre, static_cast<int>(lcp),
                                      nullptr, nullptr, &err, /*compute_last_logits=*/false);
        if (pp_ok && engine.save_swa_kv_snapshot(static_cast<int>(stable_prefix_len), swa_ckpt)) {
          swa_ckpt_tokens.assign(prompt_ids.begin(),
                                 prompt_ids.begin() + static_cast<ptrdiff_t>(stable_prefix_len));
        }
        if (pp_ok) {
          pp_ok = engine.prefill_tokens(prompt_ids.data() + stable_prefix_len, n_suf,
                                        static_cast<int>(stable_prefix_len),
                                        pp_tok_ptr, nullptr, &err, /*compute_last_logits=*/true);
        }
      } else {
        pp_ok = engine.prefill_tokens(prompt_ids.data() + lcp, n_eval, static_cast<int>(lcp),
                                      pp_tok_ptr, nullptr, &err);
      }
      cur_prefill_toks = nullptr;
      if (!pp_ok) {
        cached_tokens.clear();
        kv_written_max = 0;
        swa_valid_min = 0;
        swa_ckpt.pos = 0;
        swa_ckpt_tokens.clear();
        send_json_response(cfd, 500, "Internal Server Error",
                           "{\"error\":{\"message\":\"Prefill failed: " + json_escape(err) + "\"}}");
        ::close(cfd);
        continue;
      }
      if (cacheable) {
        cached_tokens = prompt_ids;
      } else {
        cached_tokens.clear();  // don't cache raw <|image|> placeholder tokens across turns
        swa_ckpt.pos = 0;
        swa_ckpt_tokens.clear();
      }
      note_kv_written(prompt_ids.size());
      if (stochastic) {
        next_tok = engine.sample_last_logits(sp, rng, prompt_ids);
      }
      const double pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

      const std::string comp_id = "chatcmpl-g4x-" + std::to_string(++req_seq);
      const long long created_ts = static_cast<long long>(std::time(nullptr));
      const std::string esc_model = json_escape(model_name);

      bool client_alive = true;
      bool decode_err = false;
      if (stream) {
        const std::string sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n";
        const std::string role_chunk =
            "data: {\"id\":\"" + comp_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
            std::to_string(created_ts) + ",\"model\":\"" + esc_model +
            "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},"
            "\"finish_reason\":null}]}\n\n";
        client_alive = send_all(cfd, sse_hdr) && send_all(cfd, role_chunk);
      }

      const auto td0 = std::chrono::steady_clock::now();
      std::vector<int32_t> gen_ids;
      std::vector<int32_t> all_ids = prompt_ids;
      gen_ids.reserve(static_cast<size_t>(max_tokens));
      all_ids.reserve(prompt_ids.size() + static_cast<size_t>(max_tokens));

      std::string full_text;
      size_t emitted_bytes = 0;
      const char* finish_reason = "length";
      int64_t total_drafted = 0, total_accepted = 0;

      auto emit_token = [&](int32_t tid) -> bool {
        if (tok.is_stop_id(tid)) {
          finish_reason = "stop";
          return false;
        }
        gen_ids.push_back(tid);
        all_ids.push_back(tid);
        const std::string piece = tok.decode_token(tid);
        const size_t prev_size = full_text.size();
        full_text += piece;

        if (!stop_seqs.empty()) {
          const size_t cut = find_stop_seq(full_text, prev_size, stop_seqs);
          if (cut != std::string::npos) {
            full_text.resize(cut);
            finish_reason = "stop";
            if (stream && cut > emitted_bytes && client_alive) {
              std::string tail = full_text.substr(emitted_bytes);
              emitted_bytes = cut;
              std::string chunk =
                  "data: {\"id\":\"" + comp_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                  std::to_string(created_ts) + ",\"model\":\"" + esc_model +
                  "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json_escape(tail) +
                  "\"},\"finish_reason\":null}]}\n\n";
              client_alive = send_all(cfd, chunk);
            }
            return false;
          }
        }

        if (stream && client_alive) {
          // Hold back up to max_stop_len - 1 bytes if custom stops exist, plus incomplete UTF-8 sequences
          size_t hold = 0;
          for (const auto& st : stop_seqs) hold = std::max(hold, st.size() > 1 ? st.size() - 1 : 0);
          if (full_text.size() > emitted_bytes + hold) {
            const size_t avail = full_text.size() - hold - emitted_bytes;
            const std::string_view window(full_text.data() + emitted_bytes, avail);
            const size_t ok_len = utf8_complete_len(window);
            if (ok_len > 0) {
              const std::string_view delta = window.substr(0, ok_len);
              emitted_bytes += ok_len;
              std::string chunk =
                  "data: {\"id\":\"" + comp_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                  std::to_string(created_ts) + ",\"model\":\"" + esc_model +
                  "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json_escape(delta) +
                  "\"},\"finish_reason\":null}]}\n\n";
              client_alive = send_all(cfd, chunk);
            }
          }
        }
        return client_alive && static_cast<int>(gen_ids.size()) < max_tokens;
      };

      int pos = static_cast<int>(prompt_ids.size());
      const bool use_eagle3 = eagle3.is_loaded();
      const bool use_dflash = !use_eagle3 && dflash.is_loaded();
      const bool use_mtp = !use_eagle3 && !use_dflash && mtp.is_loaded();

      if (use_eagle3) {
        std::vector<int32_t> drafts, verify_in, verify_pred;
        std::vector<g4x::SparseDist> q_dists;
        while (static_cast<int>(gen_ids.size()) < max_tokens && client_alive) {
          if (!emit_token(next_tok)) break;
          const int rem = max_tokens - static_cast<int>(gen_ids.size());
          if (rem <= 0) break;
          const int max_k = std::min({spec_k, g4x::spec::kMaxVerifyRows - 1, rem});
          if (stochastic) {
            const int n_dft = eagle3.draft_tokens_stochastic(
                engine, next_tok, pos, max_k, sp, rng, all_ids,
                tok.eos_id(), tok.turn_end_id(), drafts, q_dists, nullptr);
            total_drafted += n_dft;
            const int R = 1 + n_dft;
            verify_in.resize(static_cast<size_t>(R));
            verify_in[0] = next_tok;
            for (int i = 0; i < n_dft; ++i) verify_in[static_cast<size_t>(1 + i)] = drafts[static_cast<size_t>(i)];
            g4x::StochasticVerifyResult vr;
            if (!engine.step_batch_verify_stochastic(
                    verify_in.data(), R, pos, drafts.data(), q_dists.data(), sp, rng, all_ids, vr, &err)) {
              decode_err = true;
              cached_tokens.clear(); kv_written_max = 0; swa_valid_min = 0; swa_ckpt.pos = 0; swa_ckpt_tokens.clear(); break;
            }
            bool keep_going = true;
            for (int a = 0; a < vr.accepted; ++a) {
              if (!emit_token(drafts[static_cast<size_t>(a)])) { keep_going = false; break; }
            }
            total_accepted += vr.accepted;
            eagle3.observe_stochastic_accepted(vr.accepted, n_dft);
            engine.set_apex_uncertainty(1.0f - std::min(1.0f, static_cast<float>(vr.accepted) / std::max(1, n_dft)));
            eagle3.inject_verified_from_device(engine, drafts.data(), engine.d_dflash_tap(), vr.accepted, pos);
            pos += (vr.accepted + 1);
            if (!keep_going) break;
            next_tok = vr.next_token;
            continue;
          }

          const int n_dft = eagle3.draft_tokens(engine, next_tok, pos, max_k, spec_pmin, drafts, nullptr);
          total_drafted += n_dft;
          const int R = 1 + n_dft;
          verify_in.resize(static_cast<size_t>(R));
          verify_in[0] = next_tok;
          for (int i = 0; i < n_dft; ++i) verify_in[static_cast<size_t>(1 + i)] = drafts[static_cast<size_t>(i)];
          verify_pred.resize(static_cast<size_t>(R));
          if (!engine.step_batch(verify_in.data(), R, pos, R, verify_pred.data(), nullptr, &err)) {
            decode_err = true;
            cached_tokens.clear(); kv_written_max = 0; swa_valid_min = 0; swa_ckpt.pos = 0; swa_ckpt_tokens.clear(); break;
          }
          int acc = 0;
          bool keep_going = true;
          while (acc < n_dft && verify_pred[static_cast<size_t>(acc)] == drafts[static_cast<size_t>(acc)]) {
            const int32_t dtok = drafts[static_cast<size_t>(acc)];
            ++acc;
            if (!emit_token(dtok)) { keep_going = false; break; }
          }
          total_accepted += acc;
          eagle3.inject_verified_from_device(engine, drafts.data(), engine.d_dflash_tap(), acc, pos);
          pos += (acc + 1);
          if (!keep_going) break;
          next_tok = verify_pred[static_cast<size_t>(acc)];
        }
      } else if (use_dflash) {
        std::vector<int32_t> drafts, verify_in, verify_pred;
        std::vector<g4x::SparseDist> q_dists;
        g4x::DFlashBlockController df_ctrl(dflash_block, 3);
        while (static_cast<int>(gen_ids.size()) < max_tokens && client_alive) {
          if (!emit_token(next_tok)) break;
          const int rem = max_tokens - static_cast<int>(gen_ids.size());
          if (rem <= 0) break;
          const int K = dflash_adaptive ? df_ctrl.next_block(rem)
                                        : std::min({dflash_block, g4x::spec::kMaxVerifyRows, rem + 1});

          if (stochastic) {
            const int n_dft = dflash.draft_tokens_stochastic(
                engine, next_tok, pos, K, sp, rng, all_ids,
                tok.eos_id(), tok.turn_end_id(), drafts, q_dists, nullptr);
            total_drafted += n_dft;
            const int R = 1 + n_dft;
            verify_in.resize(static_cast<size_t>(R));
            verify_in[0] = next_tok;
            for (int i = 0; i < n_dft; ++i) verify_in[static_cast<size_t>(1 + i)] = drafts[static_cast<size_t>(i)];
            g4x::StochasticVerifyResult vr;
            if (!engine.step_batch_verify_stochastic(
                    verify_in.data(), R, pos, drafts.data(), q_dists.data(), sp, rng, all_ids, vr, &err)) {
              decode_err = true;
              cached_tokens.clear(); kv_written_max = 0; swa_valid_min = 0; swa_ckpt.pos = 0; swa_ckpt_tokens.clear(); break;
            }
            bool keep_going = true;
            for (int a = 0; a < vr.accepted; ++a) {
              if (!emit_token(drafts[static_cast<size_t>(a)])) { keep_going = false; break; }
            }
            total_accepted += vr.accepted;
            engine.set_apex_uncertainty(1.0f - std::min(1.0f, static_cast<float>(vr.accepted) / std::max(1, n_dft)));
            if (dflash_adaptive) df_ctrl.observe(vr.accepted);
            dflash.inject_from_device(engine, engine.d_dflash_tap(), vr.accepted + 1, pos);
            pos += (vr.accepted + 1);
            if (!keep_going) break;
            next_tok = vr.next_token;
            continue;
          }

          const int n_dft = dflash.draft_tokens(engine, next_tok, pos, K, drafts, nullptr);
          total_drafted += n_dft;
          const int R = 1 + n_dft;
          verify_in.resize(static_cast<size_t>(R));
          verify_in[0] = next_tok;
          for (int i = 0; i < n_dft; ++i) verify_in[static_cast<size_t>(1 + i)] = drafts[static_cast<size_t>(i)];
          verify_pred.resize(static_cast<size_t>(R));
          if (!engine.step_batch(verify_in.data(), R, pos, R, verify_pred.data(), nullptr, &err)) {
            decode_err = true;
            cached_tokens.clear(); kv_written_max = 0; swa_valid_min = 0; swa_ckpt.pos = 0; swa_ckpt_tokens.clear(); break;
          }
          int acc = 0;
          bool keep_going = true;
          while (acc < n_dft && verify_pred[static_cast<size_t>(acc)] == drafts[static_cast<size_t>(acc)]) {
            const int32_t dtok = drafts[static_cast<size_t>(acc)];
            ++acc;
            if (!emit_token(dtok)) { keep_going = false; break; }
          }
          total_accepted += acc;
          if (dflash_adaptive) df_ctrl.observe(acc);
          dflash.inject_from_device(engine, engine.d_dflash_tap(), acc + 1, pos);
          pos += (acc + 1);
          if (!keep_going) break;
          next_tok = verify_pred[static_cast<size_t>(acc)];
        }
      } else if (!use_mtp) {
        while (static_cast<int>(gen_ids.size()) < max_tokens && client_alive) {
          if (!emit_token(next_tok)) break;
          const int32_t fed_tok = next_tok;
          if (!engine.step_token(fed_tok, pos++, true, &next_tok, nullptr, &err,
                                 stochastic ? &sp : nullptr, stochastic ? &rng : nullptr,
                                 stochastic ? &all_ids : nullptr)) {
            decode_err = true;
            cached_tokens.clear();
            kv_written_max = 0;
            swa_valid_min = 0;
            swa_ckpt.pos = 0;
            swa_ckpt_tokens.clear();
            break;
          }
          if (cacheable) cached_tokens.push_back(fed_tok);
          note_kv_written(static_cast<size_t>(pos));
        }
      } else {
        int tap_row_idx = 0;
        int pl_cooldown = 0;
        std::vector<int32_t> drafts;
        std::vector<g4x::SparseDist> q_dists;
        std::vector<int32_t> verify_in;
        std::vector<int32_t> verify_pred;
        while (static_cast<int>(gen_ids.size()) < max_tokens && client_alive) {
          if (!emit_token(next_tok)) break;
          const int rem = max_tokens - static_cast<int>(gen_ids.size());
          if (rem <= 0) break;
          const int max_k = std::min({spec_k, g4x::spec::kMaxVerifyRows - 1, rem});
          const float* tap_ptr = engine.d_tap_rows() + static_cast<size_t>(tap_row_idx) * g4x::spec::kHiddenSize;

          if (!cfg.kv_fp16 && !cfg.exact_f32 && (tree_mode == 1 || (tree_mode == 0 && stochastic)) &&
              tree_nodes > 1 && !(!stochastic && use_prompt_lookup && pl_cooldown == 0)) {
            const int eff_nodes = std::min({tree_nodes, g4x::spec::kMaxVerifyRows, rem + 1});
            if (eff_nodes >= 2) {
              g4x::SpecTree tree;
              std::vector<int32_t> acc_toks;
              int32_t bonus_tok = 0;
              int tap_row = 0;
              bool ok = false;
              if (stochastic) {
                ok = mtp.draft_tree_stochastic(engine, next_tok, tap_ptr, pos, eff_nodes, tree_depth,
                                               sp, rng, all_ids, tok.eos_id(), tok.turn_end_id(),
                                               tree, q_dists, nullptr) &&
                     engine.step_tree_stochastic(tree, q_dists, pos, sp, rng, all_ids,
                                                 acc_toks, bonus_tok, tap_row, &err);
              } else {
                ok = mtp.draft_tree(engine, next_tok, tap_ptr, pos, eff_nodes, tree_depth, tree, nullptr) &&
                     engine.step_tree_greedy(tree, pos, acc_toks, bonus_tok, tap_row, &err);
              }
              if (!ok) {
                decode_err = true;
                cached_tokens.clear();
                kv_written_max = 0;
                swa_valid_min = 0;
                swa_ckpt.pos = 0;
                swa_ckpt_tokens.clear();
                break;
              }
              total_drafted += (tree.n_nodes - 1);
              note_kv_written(static_cast<size_t>(pos + tree.n_nodes));
              if (cacheable) cached_tokens.push_back(next_tok);
              bool keep_going = true;
              for (int32_t dtok : acc_toks) {
                if (cacheable) cached_tokens.push_back(dtok);
                if (!emit_token(dtok)) { keep_going = false; break; }
              }
              total_accepted += static_cast<int64_t>(acc_toks.size());
              pos += static_cast<int>(acc_toks.size()) + 1;
              if (!keep_going) break;
              next_tok = bonus_tok;
              tap_row_idx = tap_row;
              continue;
            }
          }

          if (stochastic) {
            const int n_dft = mtp.draft_tokens_stochastic(
                engine, next_tok, tap_ptr, pos, max_k, sp, rng, all_ids,
                tok.eos_id(), tok.turn_end_id(), drafts, q_dists, nullptr);
            total_drafted += n_dft;

            const int R = 1 + n_dft;
            verify_in.resize(static_cast<size_t>(R));
            verify_in[0] = next_tok;
            for (int i = 0; i < n_dft; ++i) verify_in[static_cast<size_t>(1 + i)] = drafts[static_cast<size_t>(i)];
            g4x::StochasticVerifyResult vr;
            if (!engine.step_batch_verify_stochastic(
                    verify_in.data(), R, pos, drafts.data(), q_dists.data(), sp, rng, all_ids, vr, &err)) {
              decode_err = true;
              cached_tokens.clear();
              kv_written_max = 0;
              swa_valid_min = 0;
              swa_ckpt.pos = 0;
              swa_ckpt_tokens.clear();
              break;
            }
            note_kv_written(static_cast<size_t>(pos + R));
            if (cacheable) cached_tokens.push_back(verify_in[0]);

            bool keep_going = true;
            for (int a = 0; a < vr.accepted; ++a) {
              const int32_t dtok = drafts[static_cast<size_t>(a)];
              if (cacheable) cached_tokens.push_back(dtok);
              if (!emit_token(dtok)) {
                keep_going = false;
                break;
              }
            }
            total_accepted += vr.accepted;
            mtp.observe_stochastic_accepted(vr.accepted, n_dft);
            engine.set_apex_uncertainty(1.0f - std::min(1.0f, static_cast<float>(vr.accepted) / std::max(1, n_dft)));
            pos += (vr.accepted + 1);
            if (!keep_going) break;
            next_tok = vr.next_token;
            tap_row_idx = vr.accepted;
            continue;
          }

          bool used_pl = false;
          int n_dft = 0;
          if (use_prompt_lookup && pl_cooldown == 0) {
            const int pl_k = std::min(g4x::spec::kMaxVerifyRows - 1, rem);
            n_dft = g4x::try_prompt_lookup(all_ids, pl_k, tok.eos_id(), tok.turn_end_id(), drafts);
            if (n_dft >= 2) used_pl = true;
            else n_dft = 0;
          }
          if (!used_pl) {
            n_dft = mtp.draft_tokens(engine, next_tok, tap_ptr, pos, max_k, spec_pmin, drafts, nullptr);
          }
          total_drafted += n_dft;

          const int R = 1 + n_dft;
          verify_in.resize(static_cast<size_t>(R));
          verify_in[0] = next_tok;
          for (int i = 0; i < n_dft; ++i) verify_in[static_cast<size_t>(1 + i)] = drafts[static_cast<size_t>(i)];
          verify_pred.resize(static_cast<size_t>(R));
          if (!engine.step_batch(verify_in.data(), R, pos, R, verify_pred.data(), nullptr, &err)) {
            decode_err = true;
            cached_tokens.clear();
            kv_written_max = 0;
            swa_valid_min = 0;
            swa_ckpt.pos = 0;
            swa_ckpt_tokens.clear();
            break;
          }
          note_kv_written(static_cast<size_t>(pos + R));
          if (cacheable) cached_tokens.push_back(verify_in[0]);

          int acc = 0;
          bool keep_going = true;
          while (acc < n_dft && verify_pred[static_cast<size_t>(acc)] == drafts[static_cast<size_t>(acc)]) {
            const int32_t dtok = drafts[static_cast<size_t>(acc)];
            ++acc;
            if (cacheable) cached_tokens.push_back(dtok);
            if (!emit_token(dtok)) {
              keep_going = false;
              break;
            }
          }
          if (used_pl) pl_cooldown = (acc == 0) ? 4 : 0;
          else if (pl_cooldown > 0) --pl_cooldown;
          total_accepted += acc;
          pos += (acc + 1);
          if (!keep_going) break;
          next_tok = verify_pred[static_cast<size_t>(acc)];
          tap_row_idx = acc;
        }
      }

      const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

      if (stream) {
        if (client_alive && !decode_err && full_text.size() > emitted_bytes) {
          const std::string_view raw_rem(full_text.data() + emitted_bytes, full_text.size() - emitted_bytes);
          const size_t ok_len = utf8_complete_len(raw_rem);
          if (ok_len > 0) {
            const std::string_view rem_txt = raw_rem.substr(0, ok_len);
            std::string chunk =
                "data: {\"id\":\"" + comp_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created_ts) + ",\"model\":\"" + esc_model +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json_escape(rem_txt) +
                "\"},\"finish_reason\":null}]}\n\n";
            client_alive = send_all(cfd, chunk);
          }
        }
        if (client_alive && decode_err) {
          std::string err_chunk =
              "data: {\"error\":{\"message\":\"Decode failed: " +
              json_escape(err.empty() ? std::string("engine error") : err) +
              "\"}}\n\ndata: [DONE]\n\n";
          send_all(cfd, err_chunk);
        } else if (client_alive) {
          const double pp_tps = (pp_ms > 0.0) ? (n_eval * 1000.0 / pp_ms) : 0.0;
          const double dec_tps = (dec_ms > 0.0) ? (gen_ids.size() * 1000.0 / dec_ms) : 0.0;
          char num_buf[512];
          std::snprintf(
              num_buf, sizeof(num_buf),
              "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%zu,\"total_tokens\":%zu,"
              "\"prompt_tokens_details\":{\"cached_tokens\":%zu}},"
              "\"timings\":{\"prompt_ms\":%.1f,\"prompt_eval_tokens\":%d,\"cache_n\":%zu,"
              "\"prompt_per_second\":%.1f,\"predicted_ms\":%.1f,\"predicted_per_second\":%.2f}}",
              prompt_ids.size(), gen_ids.size(), prompt_ids.size() + gen_ids.size(), lcp,
              pp_ms, n_eval, lcp, pp_tps, dec_ms, dec_tps);
          std::string fin =
              "data: {\"id\":\"" + comp_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
              std::to_string(created_ts) + ",\"model\":\"" + esc_model +
              "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + finish_reason + "\"}]," +
              num_buf + "\n\ndata: [DONE]\n\n";
          send_all(cfd, fin);
        }
      } else if (decode_err) {
        send_json_response(cfd, 500, "Internal Server Error",
                           "{\"error\":{\"message\":\"Decode failed: " +
                           json_escape(err.empty() ? std::string("engine error") : err) + "\"}}");
      } else {
        const double pp_tps = (pp_ms > 0.0) ? (n_eval * 1000.0 / pp_ms) : 0.0;
        const double dec_tps = (dec_ms > 0.0) ? (gen_ids.size() * 1000.0 / dec_ms) : 0.0;
        std::string body;
        body.reserve(full_text.size() + esc_model.size() + 1024);
        body += "{\"id\":\"" + comp_id + "\",\"object\":\"chat.completion\",\"created\":" +
                std::to_string(created_ts) + ",\"model\":\"" + esc_model +
                "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"";
        const size_t valid_utf8_len = utf8_complete_len(full_text);
        body += json_escape(std::string_view(full_text.data(), valid_utf8_len));
        char tail[512];
        std::snprintf(
            tail, sizeof(tail),
            "\"},\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%zu,\"total_tokens\":%zu,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%zu}},"
            "\"timings\":{\"prompt_ms\":%.1f,\"prompt_eval_tokens\":%d,\"cache_n\":%zu,\"kv_prefix_hit\":%zu,"
            "\"prompt_per_second\":%.1f,\"predicted_ms\":%.1f,\"predicted_per_second\":%.2f,"
            "\"mtp_accepted\":%lld,\"mtp_drafted\":%lld}}",
            finish_reason, prompt_ids.size(), gen_ids.size(), prompt_ids.size() + gen_ids.size(), lcp,
            pp_ms, n_eval, lcp, lcp, pp_tps, dec_ms, dec_tps,
            static_cast<long long>(total_accepted), static_cast<long long>(total_drafted));
        body += tail;
        send_json_response(cfd, 200, "OK", body);
      }

      const double dec_tps = (dec_ms > 0.0) ? (gen_ids.size() * 1000.0 / dec_ms) : 0.0;
      std::printf("[g4x-serve] #%llu %s pt=%zu (hit=%zu%s eval=%d %.1fms) gen=%zu (%.2f tok/s) %s\n",
                  static_cast<unsigned long long>(req_seq),
                  stream ? "SSE" : "JSON", prompt_ids.size(), lcp,
                  restored_ckpt ? ":ckpt" : "", n_eval, pp_ms,
                  gen_ids.size(), dec_tps, use_mtp ? "MTP" : (stochastic ? "SAMPLE" : "GREEDY"));
      std::fflush(stdout);
      ::close(cfd);
      continue;
    }

    send_json_response(cfd, 404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}");
    ::close(cfd);
  }

  std::printf("\n[g4x-serve] Shutting down cleanly and releasing VRAM...\n");
  ::close(lfd);
  mtp.unload();
  engine.unload();
  return 0;
}
