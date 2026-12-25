#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "g4x/prompt_lookup.h"
#include "runtime/dflash_drafter.h"
#include "runtime/eagle3_drafter.h"
#include "runtime/gemma4_engine.h"
#include "runtime/mtp_drafter.h"
#include "runtime/tokenizer.h"

struct BenchPrompt {
  const char* name;
  const char* text;
  int gen_tokens;
};

int main(int argc, char** argv) {
  g4x::EngineConfig cfg;
  if (const char* env = std::getenv("G4X_MODEL_DIR"); env && *env) cfg.model_dir = env;
  cfg.profile = false;
  std::string mtp_path;
  std::string dflash_dir;
  std::string eagle3_dir;
  bool rebuild_eagle3_q4 = false;
  int dflash_block = 16;
  bool dflash_adaptive = true;
  bool adaptive_pmin = false;
  bool rebuild_dflash_q4 = false;
  bool check_dflash_parity = false;
  std::string calibrate_profile_path;
  bool calibrate_rp = false;
  int spec_k = 5;
  float spec_pmin = 0.55f;
  bool user_spec_k = false;
  bool user_spec_pmin = false;
  int tree_nodes = 8;
  int tree_depth = 6;
  int tree_mode = -1;  // bench_e2e is greedy: default linear (-1), opt-in --tree (1)
  bool mtp_full_vocab = false;
  std::string mtp_shortlist_path;
  int gen_limit = 128;
  bool check_mtp_parity = false;
  bool use_prompt_lookup = false;  // Opt-in via --prompt-lookup (beats MTP only on copy-heavy edits)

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
    else if (a == "--adaptive-pmin") adaptive_pmin = true;
    else if (a == "--calibrate-profile" && i + 1 < argc) calibrate_profile_path = argv[++i];
    else if (a == "--calibrate-rp-profile" && i + 1 < argc) { calibrate_profile_path = argv[++i]; calibrate_rp = true; }
    else if (a == "--rebuild-dflash-q4") rebuild_dflash_q4 = true;
    else if (a == "--check-dflash-parity") check_dflash_parity = true;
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
    else if (a == "--prompt-lookup") use_prompt_lookup = true;
    else if (a == "--no-prompt-lookup") use_prompt_lookup = false;
    else if (a == "--check-mtp-parity") check_mtp_parity = true;
    else if (a == "--max-tokens" && i + 1 < argc) gen_limit = std::atoi(argv[++i]);
    else if (a == "--ctx" && i + 1 < argc) cfg.max_ctx = std::atoi(argv[++i]);
    else if (a == "--vram-budget" && i + 1 < argc) cfg.vram_budget_mib = std::atoi(argv[++i]);
    else if (a == "--exact") cfg.exact_f32 = true;
    else if (a == "--dense-q8") { cfg.dense_q4 = false; cfg.dense_q4_mask = 0; cfg.dense_q6_mask = 0; }
    else if (a == "--dense-q4-mask" && i + 1 < argc) { cfg.dense_q4_mask = std::atoi(argv[++i]); cfg.dense_q4 = ((cfg.dense_q4_mask | cfg.dense_q6_mask) != 0); }
    else if (a == "--dense-q6-mask" && i + 1 < argc) { cfg.dense_q6_mask = std::atoi(argv[++i]); cfg.dense_q4 = ((cfg.dense_q4_mask | cfg.dense_q6_mask) != 0); }
    else if (a == "--rebuild-q4") cfg.rebuild_q4_cache = true;
    else if (a == "--kv-fp16") cfg.kv_fp16 = true;
    else if (a == "--kv-tq") cfg.kv_tq = true;
    else if (a == "--cold-q2") cfg.cold_q2 = true;
    else if (a == "--cold-q2-thr" && i + 1 < argc) cfg.cold_q2_hobbit_thr = std::atof(argv[++i]);
    else if (a == "--case-skip" && i + 1 < argc) cfg.case_skip_thr = std::atof(argv[++i]);
    else if (a == "--moe-spec-budget" && i + 1 < argc) cfg.moe_spec_budget = std::atoi(argv[++i]);
    else if (a == "--rebuild-cold-q2") { cfg.cold_q2 = true; cfg.rebuild_cold_q2 = true; }
    else if (a == "--auto-balance") cfg.auto_balance = true;
    else if (a == "--all-cpu") cfg.all_cpu_experts = true;
    else if (a == "--profile") cfg.profile = true;
  }
  if (cfg.model_dir.empty()) {
    std::fprintf(stderr, "Error: --model <dir> (or G4X_MODEL_DIR) is required.\n");
    return 1;
  }
  if (!calibrate_profile_path.empty()) {
    cfg.expert_profile_path = calibrate_profile_path;
    cfg.expert_profile_readonly = false;
    cfg.reset_expert_profile = true;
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

  g4x::Tokenizer tok;
  std::string err;
  if (!tok.load((cfg.model_dir + "/tokenizer.json").c_str(), &err)) {
    std::fprintf(stderr, "Tokenizer error: %s\n", err.c_str());
    return 1;
  }
  g4x::Gemma4Engine engine;
  if (!engine.load(cfg, &err)) {
    std::fprintf(stderr, "Engine error: %s\n", err.c_str());
    return 1;
  }
  g4x::MtpDrafter mtp;
  g4x::DFlashDrafter dflash;
  g4x::Eagle3Drafter eagle3;
  const int32_t* cur_prefill_toks = nullptr;
  if (!eagle3_dir.empty()) {
    if (!eagle3.load(eagle3_dir, cfg.max_ctx, rebuild_eagle3_q4, &err)) {
      std::fprintf(stderr, "EAGLE-3 error: %s\n", err.c_str());
      return 1;
    }
    engine.enable_dflash_tap(eagle3.target_layer_ids(), [&](const float* h_tap, int n_rows, int p0) {
      if (cur_prefill_toks) eagle3.inject_prefill_from_host(engine, cur_prefill_toks + p0, h_tap, n_rows, p0);
    });
  } else if (!dflash_dir.empty()) {
    if (!dflash.load(dflash_dir, cfg.max_ctx, rebuild_dflash_q4, &err)) {
      std::fprintf(stderr, "DFlash error: %s\n", err.c_str());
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
      std::fprintf(stderr, "MTP error: %s\n", err.c_str());
      return 1;
    }
  }

  if (!calibrate_profile_path.empty()) {
    static const char* kCalibPrompts[] = {
        // 16 diverse Korean chat-first prompts (daily polite chat, empathy, culture/history, science,
        // summary, translation, KO Python/C++/SQL coding & debugging, essay, cooking, travel, meeting notes)
        "안녕하세요! 오늘 하루가 유난히 길고 피곤했는데, 기분 전환에 좋은 짧은 대화와 위로 한마디 부탁드려요.",
        "주말에 서울 근교로 당일치기 힐링 여행 가기 좋은 곳 3곳을 교통과 추천 코스와 함께 존댓말로 소개해 주세요.",
        "친구가 회사 프로젝트 때문에 스트레스를 많이 받고 있어요. 부담 주지 않으면서 따뜻하게 공감해 주는 카톡 문장 3가지를 써 주세요.",
        "조선 시대 세종대왕의 한글 창제 배경과 과학 기술 업적을 시대순으로 자세히 정리해 주세요.",
        "양자 얽힘과 양자 컴퓨터의 큐비트가 기존 고전 컴퓨터와 어떻게 다른지 쉽게 설명해 주세요.",
        "금리 인상이 부동산 시장, 환율, 가계 부채 및 소비 심리에 미치는 연쇄 효과를 분석해 주세요.",
        "칸트의 정언명령과 공리주의의 윤리적 판단 기준을 일상적인 사례로 비교해 주세요.",
        "늦가을 해질녘 한옥 마을 골목을 산책하는 장면을 감각적인 수필 문체로 묘사해 주세요.",
        "오늘 저녁에 혼자 간단하게 만들 수 있는 따뜻한 한식 메뉴 3가지와 조리 팁을 알려주세요.",
        "다음 글을 세 문장으로 핵심만 요약해 주세요: 인공지능 추론 가속 기술은 메모리 대역폭 병목을 줄이는 방향으로 발전하고 있으며, 양자화와 추측 디코딩, 하이브리드 오프로딩이 핵심 축입니다.",
        "다음 영어 문장을 자연스러운 한국어 기술 문서 문체로 번역하고 주요 용어를 정리해 주세요: Speculative decoding amortizes expert weight reads across multiple candidate tokens per verification step.",
        "아래 회의 메모를 액션 아이템과 담당자별 할 일 목록으로 깔끔하게 정리해 주세요: 금요일까지 한국어 QA 데이터셋 50건 검수(민수), 주말 전 GPU 벤치마크 재측정(지훈), 월요일 배포 공지 초안 작성(서연).",
        "대규모 트래픽을 처리하는 실시간 채팅 서비스의 백엔드 아키텍처와 캐시 전략을 한국어로 설계해 주세요.",
        "파이썬으로 LRU 캐시 클래스를 OrderedDict와 타입 힌트, 한국어 주석을 포함해 구현해 주세요.",
        "C++20으로 스레드 안전한 고정 크기 링 버퍼를 구현하고 각 함수 역할을 한국어 주석으로 설명해 주세요.",
        "이커머스 주문 테이블에서 최근 30일 재구매율이 높은 상위 10개 상품을 구하는 SQL 쿼리를 작성하고 한국어로 해설해 주세요.",
        // 4 balanced English code / tech prompts
        "Implement a thread-safe bounded blocking queue in C++20 with std::mutex and std::condition_variable.",
        "Write a clean Python FastAPI endpoint with Pydantic validation for uploading and summarizing a document.",
        "Explain the difference between sliding-window attention and global FlashAttention-2 in transformer inference.",
        "Compare B-tree and LSM-tree storage engines in terms of write amplification, read latency, and compaction.",
    };
    static const char* kCalibRpPrompts[] = {
        "비 내리는 늦은 밤, 카페 구석 자리에 앉아 창밖을 바라보던 세빈이 조심스럽게 고개를 돌려 나를 바라본다. 그녀의 눈빛과 표정, 그리고 첫 대사를 생생한 한국어 소설체와 대사로 이어 써 줘.",
        "해 질 녘 조용한 성당 복도에서 마리가 두 손을 모은 채 수줍게 고개를 갸웃하며 나를 바라본다. *행동 지문*과 따옴표 대사를 섞어 자연스러운 한국어 캐릭터 롤플레이 답변을 써 줘.",
        "안개가 자욱한 고대 유적의 입구 앞에서 동료 기사가 검자루에 손을 얹고 낮게 속삭인다. 긴장감 넘치는 분위기 묘사와 이어지는 대화 장면을 한국어 소설체로 작성해 줘.",
        "도서관 열람실 막차 시간이 다 된 밤, 옆자리에 앉아 졸고 있던 선배의 어깨에 담요를 덮어주자 그녀가 놀라며 눈을 뜬다. 달달하고 잔잔한 캠퍼스 로맨스 장면을 대사와 심리 묘사로 이어 써 줘.",
        "네온사인이 번지는 비 오는 사이버펑크 뒷골목에서 정보상 소녀가 낡은 단말기를 꺼내 들며 거래 조건을 제시한다. 거칠지만 재치 있는 대사와 장면 묘사를 한국어 소설체로 써 줘.",
        "왕궁 연회장의 발코니로 빠져나온 공녀가 샴페인 잔을 손에 쥔 채 차가운 달빛 아래서 나에게 비밀스러운 제안을 건넨다. 우아한 존댓말 대사와 긴장감 있는 지문을 작성해 줘.",
        "여름 방학 바닷가 시골 마을의 방파제 끝, 노을이 지는 수평선을 바라보며 소꿉친구가 오랫동안 숨겨왔던 진심을 꺼낸다. 감성적인 한국어 소설 문체로 장면을 이어 써 줘.",
        "어두운 지하 던전의 보스 방 문 앞에서 마법사 동료가 지팡이를 꽉 쥐며 마지막 작전을 브리핑한다. 생생한 행동 묘사, 마법 영창, 그리고 대화를 자연스럽게 써 줘.",
        "주말 아침, 작은 자취방 부엌에서 앞치마를 두른 캐릭터가 서툴게 아침 식사를 준비하다가 나를 발견하고 당황한다. 일상적이고 유쾌한 티키타카 대화 장면을 써 줘.",
        "폭설이 몰아치는 산장 안에서 정전이 일어나자, 촛불 하나에 의지해 마주 앉은 탐정과 조수가 사건의 유일한 단서를 추리하기 시작한다. 미스터리 소설 문체로 이어 써 줘.",
        "캐릭터 상태창 형식([( 이름 | 기분: ... | 호감도: ... | 장소: ... )])을 맨 아래에 포함해, 오랜만에 재회한 전우와 선술집에서 술잔을 기울이는 한국어 롤플레이 답변을 작성해 줘.",
        "학교 옥상 철망 너머로 저녁노을이 번질 때, 평소 무뚝뚝하던 동아리 부장이 조용히 캔커피를 내밀며 위로의 말을 건넨다. 섬세한 표정 변화와 대사를 한국어로 묘사해 줘.",
        "깊은 밤 병원 비상계단에서 빗소리를 들으며 잠시 숨을 고르는 의사 캐릭터에게 말을 건네자, 그녀가 피곤한 미소를 지으며 답한다. 차분하고 현실적인 한국어 드라마 문체로 써 줘.",
        "고전 무협 세계관의 객잔 2층 창가에서 흑의의 검객이 찻잔을 내려놓으며 암습자들의 기척을 눈치챈다. 절제된 무협지 문체와 날카로운 대사로 장면을 전개해 줘.",
        "놀이공원 폐장 직전, 회전목마 불빛 아래서 캐릭터가 내 옷소매를 살짝 잡아당기며 아직 돌아가고 싶지 않다고 속삭인다. 설레는 분위기의 행동 지문과 대사를 한국어로 써 줘.",
        "우주 정거장의 관측실 창밖으로 푸른 행성이 천천히 회전하는 가운데, 인공지능 오퍼레이터가 예상치 못한 감정을 털어놓는다. SF 소설 문체와 대사로 이어 써 줘.",
        "장마철 낡은 서점 구석에서 희귀한 고서를 찾다가 손끝이 스친 두 사람의 어색하지만 따뜻한 대화를 세밀한 감각 묘사와 함께 한국어 소설체로 작성해 줘.",
        "전쟁이 끝난 폐허의 광장에서 지휘관과 부관이 잿더미 너머로 떠오르는 새벽빛을 바라보며 앞으로의 다짐을 나눈다. 묵직하고 여운 남는 한국어 서사로 써 줘.",
        "오랜만에 휴가를 받아 온천 여관에 도착한 캐릭터가 유카타 소매를 정리하며 들뜬 목소리로 저녁 일정을 이야기한다. 생동감 있는 반말·존댓말 대사와 행동 묘사를 써 줘.",
        "안녕하세요! 오늘 있었던 일들을 차분히 정리하면서, 자연스러운 한국어와 간단한 영어 표현을 섞어 따뜻한 공감과 조언을 들려주세요.",
    };
    const char* const* cal_prompts = calibrate_rp ? kCalibRpPrompts : kCalibPrompts;
    const int n_cal = calibrate_rp
                          ? static_cast<int>(sizeof(kCalibRpPrompts) / sizeof(kCalibRpPrompts[0]))
                          : static_cast<int>(sizeof(kCalibPrompts) / sizeof(kCalibPrompts[0]));
    std::printf("=== g4x Expert Profile Calibration (%s, %d prompts, 128 gen tok each) -> %s ===\n",
                calibrate_rp ? "Korean RP" : "Korean Chat", n_cal, calibrate_profile_path.c_str());
    const auto tc0 = std::chrono::steady_clock::now();
    int64_t total_gen = 0;
    for (int i = 0; i < n_cal; ++i) {
      engine.reset_kv();
      const std::string full = std::string("<bos><|turn>user\n") + cal_prompts[i] +
                               "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
      const auto ids = tok.encode(full, false);
      int32_t next_tok = 0;
      if (!engine.prefill_tokens(ids.data(), static_cast<int>(ids.size()), 0, &next_tok, nullptr, &err)) {
        std::fprintf(stderr, "Calib prefill error #%d: %s\n", i, err.c_str());
        return 1;
      }
      int pos = static_cast<int>(ids.size());
      int gen_n = 0;
      if (mtp.is_loaded()) {
        int tap_row_idx = 0;
        std::vector<int32_t> drafts, verify_in, verify_pred;
        while (gen_n < 128) {
          if (next_tok == tok.eos_id() || next_tok == tok.turn_end_id()) break;
          ++gen_n;
          if (gen_n >= 128) break;
          const int max_k = std::min({spec_k, g4x::spec::kMaxVerifyRows - 1, 128 - gen_n});
          const float* tap_ptr = engine.d_tap_rows() + static_cast<size_t>(tap_row_idx) * g4x::spec::kHiddenSize;
          const int n_dft = mtp.draft_tokens(engine, next_tok, tap_ptr, pos, max_k, spec_pmin, drafts, nullptr);
          const int R = 1 + n_dft;
          verify_in.resize(static_cast<size_t>(R));
          verify_in[0] = next_tok;
          for (int k = 0; k < n_dft; ++k) verify_in[static_cast<size_t>(1 + k)] = drafts[static_cast<size_t>(k)];
          verify_pred.resize(static_cast<size_t>(R));
          if (!engine.step_batch(verify_in.data(), R, pos, R, verify_pred.data(), nullptr, &err)) {
            std::fprintf(stderr, "Calib verify error #%d: %s\n", i, err.c_str());
            return 1;
          }
          int acc = 0;
          bool hit_eos = false;
          while (acc < n_dft && verify_pred[static_cast<size_t>(acc)] == drafts[static_cast<size_t>(acc)]) {
            const int32_t tid = drafts[static_cast<size_t>(acc)];
            if (tid == tok.eos_id() || tid == tok.turn_end_id()) { hit_eos = true; break; }
            ++gen_n;
            ++acc;
            if (gen_n >= 128) break;
          }
          if (hit_eos || gen_n >= 128) break;
          next_tok = verify_pred[static_cast<size_t>(acc)];
          tap_row_idx = acc;
          pos += (acc + 1);
        }
      } else {
        for (int g = 0; g < 128; ++g) {
          if (next_tok == tok.eos_id() || next_tok == tok.turn_end_id()) break;
          ++gen_n;
          if (!engine.step_token(next_tok, pos++, true, &next_tok, nullptr, &err)) {
            std::fprintf(stderr, "Calib step error #%d: %s\n", i, err.c_str());
            return 1;
          }
        }
      }
      total_gen += gen_n;
      std::printf("[cal %2d/%2d] pt=%zu gen=%d\n", i + 1, n_cal, ids.size(), gen_n);
    }
    const double cal_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
    if (!engine.save_expert_profile(calibrate_profile_path)) {
      std::fprintf(stderr, "Failed to save expert profile to %s\n", calibrate_profile_path.c_str());
      return 1;
    }
    std::printf("=== Calibration done in %.2fs | total_gen=%lld tok | saved=%s ===\n",
                cal_s, static_cast<long long>(total_gen), calibrate_profile_path.c_str());
    return 0;
  }

  const BenchPrompt suite[] = {
      {"en_struct", "Count from 1 to 60 separated by single spaces only.", gen_limit},
      {"en_code", "Write a clean Python function binary_search(nums, target) -> int with docstring.", gen_limit},
      {"ko_code", "파이썬으로 퀵정렬 함수를 구현하고 시간복잡도를 한 줄로 설명해줘.", gen_limit},
      {"ko_prose", "대한민국의 수도 서울과 한강이 도시 발전에 미친 영향을 간결하게 설명해줘.", gen_limit},
      {"en_prose", "Explain why memory bandwidth dominates autoregressive LLM decoding in one clear paragraph.", gen_limit},
  };

  std::vector<double> dec_tps_list;
  std::vector<std::vector<int32_t>> mtp_gens;
  double total_hit = 0, total_exp = 0;

  std::printf("=== g4x E2E Benchmark (Gemma 4 26B-A4B heretic-FITQ-4.5bpw, T=0 greedy, %s) ===\n",
              cfg.exact_f32 ? "EXACT-F32" : "FAST-A8");

  for (const auto& bp : suite) {
    engine.reset_kv();
    engine.reset_profile();
    if (dflash.is_loaded()) dflash.reset_kv();
    if (eagle3.is_loaded()) eagle3.reset_kv();
    const std::string full = std::string("<bos><|turn>user\n") + bp.text + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
    const auto ids = tok.encode(full, false);

    const auto tp0 = std::chrono::steady_clock::now();
    int32_t next_tok = 0;
    cur_prefill_toks = ids.data();
    if (!engine.prefill_tokens(ids.data(), static_cast<int>(ids.size()), 0, &next_tok, nullptr, &err)) {
      cur_prefill_toks = nullptr;
      std::fprintf(stderr, "Prefill error on %s: %s\n", bp.name, err.c_str());
      return 1;
    }
    cur_prefill_toks = nullptr;
    const double pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

    engine.reset_profile();
    const auto td0 = std::chrono::steady_clock::now();
    std::vector<int32_t> gen;
    int pos = static_cast<int>(ids.size());
    int64_t total_drafted = 0, total_accepted = 0, total_steps = 0;
    double total_draft_ms = 0.0;

    if (eagle3.is_loaded()) {
      std::vector<int32_t> drafts, verify_in, verify_pred;
      while (static_cast<int>(gen.size()) < bp.gen_tokens) {
        if (next_tok == tok.eos_id() || next_tok == tok.turn_end_id()) break;
        gen.push_back(next_tok);
        if (static_cast<int>(gen.size()) >= bp.gen_tokens) break;
        const int rem = bp.gen_tokens - static_cast<int>(gen.size());
        const int max_k = std::min({spec_k, g4x::spec::kMaxVerifyRows - 1, rem});
        const int n_dft = eagle3.draft_tokens(engine, next_tok, pos, max_k, spec_pmin, drafts, &total_draft_ms);
        total_drafted += n_dft;
        const int R = 1 + n_dft;
        verify_in.resize(static_cast<size_t>(R));
        verify_in[0] = next_tok;
        for (int i = 0; i < n_dft; ++i) verify_in[static_cast<size_t>(1 + i)] = drafts[static_cast<size_t>(i)];
        verify_pred.resize(static_cast<size_t>(R));
        if (!engine.step_batch(verify_in.data(), R, pos, R, verify_pred.data(), nullptr, &err)) {
          std::fprintf(stderr, "EAGLE-3 verify error on %s: %s\n", bp.name, err.c_str());
          return 1;
        }
        ++total_steps;
        int acc = 0;
        bool hit_eos = false;
        while (acc < n_dft && verify_pred[static_cast<size_t>(acc)] == drafts[static_cast<size_t>(acc)]) {
          const int32_t tok_id = drafts[static_cast<size_t>(acc)];
          if (tok_id == tok.eos_id() || tok_id == tok.turn_end_id()) { hit_eos = true; break; }
          gen.push_back(tok_id);
          ++acc;
          if (static_cast<int>(gen.size()) >= bp.gen_tokens) break;
        }
        total_accepted += acc;
        eagle3.inject_verified_from_device(engine, drafts.data(), engine.d_dflash_tap(), acc, pos);
        if (hit_eos || static_cast<int>(gen.size()) >= bp.gen_tokens) break;
        next_tok = verify_pred[static_cast<size_t>(acc)];
        pos += (acc + 1);
      }
    } else if (dflash.is_loaded()) {
      std::vector<int32_t> drafts, verify_in, verify_pred;
      g4x::DFlashBlockController df_ctrl(dflash_block, 3);
      while (static_cast<int>(gen.size()) < bp.gen_tokens) {
        if (next_tok == tok.eos_id() || next_tok == tok.turn_end_id()) break;
        gen.push_back(next_tok);
        if (static_cast<int>(gen.size()) >= bp.gen_tokens) break;

        const int rem = bp.gen_tokens - static_cast<int>(gen.size());
        const int K = dflash_adaptive ? df_ctrl.next_block(rem)
                                      : std::min({dflash_block, g4x::spec::kMaxVerifyRows, rem + 1});
        const int n_dft = dflash.draft_tokens(engine, next_tok, pos, K, drafts, &total_draft_ms);
        total_drafted += n_dft;

        const int R = 1 + n_dft;
        verify_in.resize(static_cast<size_t>(R));
        verify_in[0] = next_tok;
        for (int i = 0; i < n_dft; ++i) verify_in[static_cast<size_t>(1 + i)] = drafts[static_cast<size_t>(i)];
        verify_pred.resize(static_cast<size_t>(R));

        if (!engine.step_batch(verify_in.data(), R, pos, R, verify_pred.data(), nullptr, &err)) {
          std::fprintf(stderr, "DFlash verify error on %s: %s\n", bp.name, err.c_str());
          return 1;
        }
        ++total_steps;

        int acc = 0;
        bool hit_eos = false;
        while (acc < n_dft && verify_pred[static_cast<size_t>(acc)] == drafts[static_cast<size_t>(acc)]) {
          const int32_t tok_id = drafts[static_cast<size_t>(acc)];
          if (tok_id == tok.eos_id() || tok_id == tok.turn_end_id()) { hit_eos = true; break; }
          gen.push_back(tok_id);
          ++acc;
          if (static_cast<int>(gen.size()) >= bp.gen_tokens) break;
        }
        total_accepted += acc;
        if (dflash_adaptive) df_ctrl.observe(acc);
        dflash.inject_from_device(engine, engine.d_dflash_tap(), acc + 1, pos);
        if (hit_eos || static_cast<int>(gen.size()) >= bp.gen_tokens) break;

        next_tok = verify_pred[static_cast<size_t>(acc)];
        pos += (acc + 1);
      }
    } else if (!mtp.is_loaded()) {
      for (int g = 0; g < bp.gen_tokens; ++g) {
        if (next_tok == tok.eos_id() || next_tok == tok.turn_end_id()) break;
        gen.push_back(next_tok);
        if (!engine.step_token(next_tok, pos++, true, &next_tok, nullptr, &err)) {
          std::fprintf(stderr, "Decode error on %s: %s\n", bp.name, err.c_str());
          return 1;
        }
      }
    } else {
      // Lossless Greedy Speculative Decoding Loop with Gemma 4 MTP Assistant Drafter!
      // After prefill, `next_tok` is the 1st generated token (anchor at `pos`), and
      // `engine.d_tap_rows()` holds the post-final-norm hidden state from `pos - 1`!
      int tap_row_idx = 0;
      int pl_cooldown = 0;
      float ema_mtp_acc = 2.5f;
      std::vector<int32_t> history = ids;
      std::vector<int32_t> drafts;
      std::vector<int32_t> verify_in;
      std::vector<int32_t> verify_pred;
      while (static_cast<int>(gen.size()) < bp.gen_tokens) {
        if (next_tok == tok.eos_id() || next_tok == tok.turn_end_id()) break;
        gen.push_back(next_tok);
        history.push_back(next_tok);
        if (static_cast<int>(gen.size()) >= bp.gen_tokens) break;

        const int rem = bp.gen_tokens - static_cast<int>(gen.size());
        const float* tap_ptr = engine.d_tap_rows() + static_cast<size_t>(tap_row_idx) * g4x::spec::kHiddenSize;
        if (tree_mode == 1 && tree_nodes > 1 && !(use_prompt_lookup && pl_cooldown == 0)) {
          const int eff_nodes = std::min({tree_nodes, g4x::spec::kMaxVerifyRows, rem + 1});
          if (eff_nodes >= 2) {
            g4x::SpecTree tree;
            std::vector<int32_t> acc_toks;
            int32_t bonus_tok = 0;
            int tap_row = 0;
            if (!mtp.draft_tree(engine, next_tok, tap_ptr, pos, eff_nodes, tree_depth, tree, &total_draft_ms)) {
              std::fprintf(stderr, "Tree draft error on %s\n", bp.name);
              return 1;
            }
            total_drafted += (tree.n_nodes - 1);
            if (!engine.step_tree_greedy(tree, pos, acc_toks, bonus_tok, tap_row, &err)) {
              std::fprintf(stderr, "Tree verify error on %s: %s\n", bp.name, err.c_str());
              return 1;
            }
            ++total_steps;
            bool hit_eos = false;
            for (int32_t tid : acc_toks) {
              if (tid == tok.eos_id() || tid == tok.turn_end_id()) { hit_eos = true; break; }
              gen.push_back(tid);
              history.push_back(tid);
              if (static_cast<int>(gen.size()) >= bp.gen_tokens) break;
            }
            total_accepted += static_cast<int64_t>(acc_toks.size());
            if (hit_eos || static_cast<int>(gen.size()) >= bp.gen_tokens) break;
            next_tok = bonus_tok;
            tap_row_idx = tap_row;
            pos += static_cast<int>(acc_toks.size()) + 1;
            continue;
          }
        }
        const int max_k = std::min({spec_k, g4x::spec::kMaxVerifyRows - 1, rem});
        bool used_pl = false;
        int n_dft = 0;
        if (use_prompt_lookup && pl_cooldown == 0) {
          const int pl_k = std::min(g4x::spec::kMaxVerifyRows - 1, rem);
          n_dft = g4x::try_prompt_lookup(history, pl_k, tok.eos_id(), tok.turn_end_id(), drafts);
          if (n_dft >= 2) used_pl = true;
          else n_dft = 0;
        }
        if (!used_pl) {
          float cur_pmin = spec_pmin;
          if (adaptive_pmin) {
            cur_pmin = (ema_mtp_acc < 1.6f) ? 0.70f : ((ema_mtp_acc < 2.8f) ? 0.65f : 0.55f);
          }
          n_dft = mtp.draft_tokens(engine, next_tok, tap_ptr, pos, max_k, cur_pmin, drafts, &total_draft_ms);
        }
        total_drafted += n_dft;

        const int R = 1 + n_dft;
        verify_in.resize(static_cast<size_t>(R));
        verify_in[0] = next_tok;
        for (int i = 0; i < n_dft; ++i) verify_in[static_cast<size_t>(1 + i)] = drafts[static_cast<size_t>(i)];
        verify_pred.resize(static_cast<size_t>(R));

        if (!engine.step_batch(verify_in.data(), R, pos, R, verify_pred.data(), nullptr, &err)) {
          std::fprintf(stderr, "Verify error on %s: %s\n", bp.name, err.c_str());
          return 1;
        }
        ++total_steps;

        // Match drafted tokens against exact target greedy predictions!
        int acc = 0;
        bool hit_eos = false;
        while (acc < n_dft && verify_pred[static_cast<size_t>(acc)] == drafts[static_cast<size_t>(acc)]) {
          const int32_t tok_id = drafts[static_cast<size_t>(acc)];
          if (tok_id == tok.eos_id() || tok_id == tok.turn_end_id()) {
            hit_eos = true;
            break;
          }
          gen.push_back(tok_id);
          history.push_back(tok_id);
          ++acc;
          if (static_cast<int>(gen.size()) >= bp.gen_tokens) break;
        }
        if (used_pl) {
          pl_cooldown = (acc == 0) ? 4 : 0;
        } else if (pl_cooldown > 0) {
          --pl_cooldown;
        }
        total_accepted += acc;
        if (!used_pl) ema_mtp_acc = 0.70f * ema_mtp_acc + 0.30f * static_cast<float>(acc);
        if (hit_eos || static_cast<int>(gen.size()) >= bp.gen_tokens) break;

        // Bonus token = verify_pred[acc], its post-final-norm hidden state is at tap row `acc`!
        next_tok = verify_pred[static_cast<size_t>(acc)];
        tap_row_idx = acc;
        pos += (acc + 1);
      }
    }
    const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    const double dec_tps = gen.empty() ? 0.0 : (gen.size() * 1000.0 / dec_ms);
    dec_tps_list.push_back(dec_tps);
    if (check_mtp_parity || check_dflash_parity) mtp_gens.push_back(gen);

    const auto& p = engine.stats().prof;
    total_hit += static_cast<double>(p.exp_hits);
    total_exp += static_cast<double>(p.exp_hits + p.exp_misses);
    const double hit_pct = (p.exp_hits + p.exp_misses) ? (100.0 * p.exp_hits / (p.exp_hits + p.exp_misses)) : 0.0;

    std::string preview = tok.decode(gen);
    for (char& c : preview) if (c == '\n' || c == '\r') c = ' ';
    if (preview.size() > 96) {
      size_t cut = 96;
      while (cut > 0 && (static_cast<unsigned char>(preview[cut]) & 0xC0u) == 0x80u) --cut;
      preview.resize(cut);
    }

    if (eagle3.is_loaded() || dflash.is_loaded() || mtp.is_loaded()) {
      const char* tag = eagle3.is_loaded() ? "E3" : (dflash.is_loaded() ? "DF" : "MTP");
      const double acc_pct = total_drafted > 0 ? (100.0 * total_accepted / total_drafted) : 0.0;
      const double tok_per_step = total_steps > 0 ? (static_cast<double>(gen.size()) / total_steps) : 0.0;
      const double d = total_steps > 0 ? static_cast<double>(total_steps) : 1.0;
      if (cfg.profile) {
        std::printf(
            "[%-9s] pt=%2zu gen=%3zu | DEC=%6.2f tok/s | hit=%5.1f%% | "
            "%s(acc=%5.1f%% st=%lld tok/st=%.2f dft=%.1fms=%.2fms/d) | "
            "ver/st(ap=%.1f kv=%.1f r=%.1f mlp=%.1f ge=%.1f ce=%.1f cb=%.1f lm=%.1f)\n",
            bp.name, ids.size(), gen.size(), dec_tps, hit_pct,
            tag, acc_pct, (long long)total_steps, tok_per_step, total_draft_ms,
            total_drafted > 0 ? (total_draft_ms / total_drafted) : 0.0,
            p.attn_proj_ms / d, p.attn_kv_ms / d, p.router_ms / d, p.shared_mlp_ms / d,
            p.gpu_exp_ms / d, p.cpu_exp_wall_ms / d, p.combine_ms / d, p.lm_head_ms / d);
      } else {
        std::printf(
            "[%-9s] pt=%2zu gen=%3zu | TTFT=%6.1fms | DEC=%6.2f tok/s | hit=%5.1f%% | "
            "%s(acc=%5.1f%% tok/st=%.2f dft=%.1fms)%s | %s\n",
            bp.name, ids.size(), gen.size(), pp_ms, dec_tps, hit_pct,
            tag, acc_pct, tok_per_step, total_draft_ms,
            (p.case_skipped > 0 || p.moespec_dropped > 0)
                ? (" opt(c=" + std::to_string(p.case_skipped) + "/" + std::to_string(p.case_checked) +
                   ",m=" + std::to_string(p.moespec_dropped) + ")").c_str()
                : "",
            preview.c_str());
      }
    } else {
      const double d = p.tokens > 0 ? static_cast<double>(p.tokens) : 1.0;
      std::printf(
          "[%-9s] pt=%2zu gen=%3zu | TTFT=%6.1fms | DEC=%6.2f tok/s | hit=%5.1f%% | "
          "prof(ap=%.1f kv=%.1f r=%.1f mlp=%.1f ge=%.1f ce=%.1f cb=%.1f lm=%.1f) | %s\n",
          bp.name, ids.size(), gen.size(), pp_ms, dec_tps, hit_pct,
          p.attn_proj_ms / d, p.attn_kv_ms / d, p.router_ms / d, p.shared_mlp_ms / d,
          p.gpu_exp_ms / d, p.cpu_exp_wall_ms / d, p.combine_ms / d, p.lm_head_ms / d,
          preview.c_str());
    }
  }

  std::sort(dec_tps_list.begin(), dec_tps_list.end());
  const double med5 = dec_tps_list[dec_tps_list.size() / 2];
  double mean5 = 0.0;
  for (double v : dec_tps_list) mean5 += v;
  mean5 /= static_cast<double>(dec_tps_list.size());
  std::printf("=== SUMMARY: Med5=%.2f tok/s | Mean5=%.2f tok/s | AvgHit=%.1f%% | VRAM_exp=%d/%d | free_after=%zu MiB ===\n",
              med5, mean5, total_exp ? 100.0 * total_hit / total_exp : 0.0,
              engine.stats().vram_experts, engine.stats().total_experts,
              engine.stats().free_vram_after_load_mib);

  if ((check_mtp_parity && mtp.is_loaded()) || (check_dflash_parity && dflash.is_loaded())) {
    const char* ptag = dflash.is_loaded() ? "DFLASH" : "MTP";
    engine.set_dflash_prefill_cb(nullptr);
    int exact_prompts = 0;
    size_t idx = 0;
    for (const auto& bp : suite) {
      engine.reset_kv();
      const std::string full = std::string("<bos><|turn>user\n") + bp.text + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
      const auto ids = tok.encode(full, false);
      int32_t nt = 0;
      if (!engine.prefill_tokens(ids.data(), static_cast<int>(ids.size()), 0, &nt, nullptr, &err)) return 1;
      std::vector<int32_t> ref_gen;
      int pos = static_cast<int>(ids.size());
      for (int g = 0; g < bp.gen_tokens; ++g) {
        if (nt == tok.eos_id() || nt == tok.turn_end_id()) break;
        ref_gen.push_back(nt);
        if (!engine.step_token(nt, pos++, true, &nt, nullptr, &err)) return 1;
      }
      const auto& mg = mtp_gens[idx++];
      int match = 0;
      const int lim = static_cast<int>(std::min(mg.size(), ref_gen.size()));
      while (match < lim && mg[match] == ref_gen[match]) ++match;
      const bool ok = (mg == ref_gen);
      if (ok) ++exact_prompts;
      std::printf("[%s PARITY %-9s] prefix_match=%d/%zu (dft=%zu ref=%zu) %s\n",
                  ptag, bp.name, match, ref_gen.size(), mg.size(), ref_gen.size(), ok ? "EXACT" : "DIFF");
    }
    std::printf("=== %s PARITY: %d/%zu EXACT ===\n", ptag, exact_prompts, idx);
    if (static_cast<size_t>(exact_prompts) != idx) return 1;
  }
  return 0;
}
