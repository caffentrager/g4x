#!/usr/bin/env python3
"""
g4x — Stage A: On-Policy Korean RP/Chat + Replay Trajectory Generator (v2 MTP)

Generates authentic on-policy responses directly from `google/gemma-4-26B-A4B-it`
using vLLM on an H100/H200/B200 (>=80GB VRAM) so Stage B (`distill_ko_mtp.py`)
distills the teacher's OWN Korean RP style, particles, formatting, and logit
distribution rather than off-policy human text.

Mixture (~80% Korean RP/Chat + ~20% English Replay):
  - Korean RP prompts extracted from `huggingface-KREW/korean-role-playing`
    (general-roleplay-data, gf-persona-data, exa-data, youtube-couple-data)
  - CharxCord-style Korean RP multi-genre prompts (*행동 지문*, 따옴표 대사, 상태창,
    멀티턴 이어쓰기, 페르소나/로어북 조건)
  - Korean general/instruction prompts (`maywell/ko_Ultrafeedback_binarized`,
    `FreedomIntelligence/evol-instruct-korean`)
  - Optional user custom prompts JSONL (`--custom-prompts-jsonl`)
  - English replay (`HuggingFaceH4/ultrachat_200k`)

Sampling split:
  - 30% greedy (`temperature=0.0`) for sharp greedy code/QA/RP acceptance
  - 70% stochastic (`temperature=0.80, top_p=0.95, min_p=0.05`) matching
    interactive CharxCord Korean RP sampling!

Supports `--dry-run` (CPU-only) to verify prompt extraction & formatting locally
without loading vLLM or GPU weights.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import Any


KO_RP_PROMPT_SOURCES = [
    ("huggingface-KREW/korean-role-playing", "general-roleplay-data", "train", 3800, "text"),
    ("huggingface-KREW/korean-role-playing", "gf-persona-data", "train", 2000, "text"),
    ("huggingface-KREW/korean-role-playing", "exa-data", "train", 1300, "text"),
    ("huggingface-KREW/korean-role-playing", "youtube-couple-data", "train", 250, "text"),
    ("developer-lunark/korean-character-roleplay-sft", "default", "train", 1800, "messages"),
]

KO_GEN_PROMPT_SOURCES = [
    ("maywell/ko_Ultrafeedback_binarized", "default", "train", 1800, "prompt_chosen"),
    ("FreedomIntelligence/evol-instruct-korean", "default", "train", 1400, "conversations"),
    ("davidkim205/kollm-converations", "default", "train", 1000, "conversations"),
    ("huggingface-KREW/KoCulture-Dialogues", "default", "train", 600, "qa"),
]

# CharxCord-style synthetic Korean RP seed combinations (persona x scene x style)
_RP_CHARS = [
    ("이세빈", "24세, 바닷가 마을 골동품 카페 '달빛서랍' 주인. 차분하고 섬세하며 은근히 장난기가 있음."),
    ("이오치 마리", "수줍고 다정하지만 진심 앞에서는 솔직해지는 성당의 소녀. 존댓말과 부드러운 어조."),
    ("카엘", "오랜 전장을 함께 누빈 과묵하고 신뢰할 수 있는 기사 동료. 절제된 반말과 묵직한 어조."),
    ("서하린", "도서관 막차 시간마다 마주치는 국문과 선배. 다정하고 살짝 허당기 있는 매력."),
    ("레이나", "네온사인이 번지는 뒷골목의 천재 정보상. 거칠지만 재치 있고 의리 있는 성격."),
    ("아리아", "달빛이 내리는 왕궁 연회장의 공녀. 우아한 존댓말 뒤에 날카로운 지략을 감춤."),
    ("유나", "여름 방학 바닷가 시골 마을의 소꿉친구. 밝고 장난기 많지만 가끔 진지한 속내를 보임."),
    ("엘레나", "고대 유적과 마법을 연구하는 궁정 마법사. 호기심 많고 논리적이지만 동료애가 깊음."),
]

_RP_SCENES = [
    "비 내리는 늦은 밤, 낮은 재즈 선율이 흐르는 카페 구석 자리에서 창밖을 바라보다 조심스럽게 고개를 돌린다.",
    "해 질 녘 스테인드글라스 노을이 드리운 조용한 복도에서 두 손을 모은 채 수줍게 고개를 갸웃하며 나를 바라본다.",
    "안개가 자욱한 고대 유적 입구 앞에서 검자루에 손을 얹고 어둠 너머의 기척을 살피며 낮게 속삭인다.",
    "막차 시간이 다 된 도서관 열람실, 어깨에 담요가 덮이자 깜짝 놀라 고개를 들며 눈을 맞춘다.",
    "빗물이 고인 사이버펑크 뒷골목, 홀로그램 단말기를 꺼내 들며 비밀 거래 조건을 제시한다.",
    "폭설로 고립된 산장의 촛불 아래, 바닥에 흩어진 오래된 편지와 열쇠를 가리키며 추리를 이어간다.",
    "폐장 직전의 놀이공원 회전목마 불빛 아래, 살짝 옷소매를 잡아당기며 아직 돌아가고 싶지 않다고 말한다.",
    "장마철 낡은 헌책방 구석에서 희귀한 고서를 동시에 집으려다 손끝이 스치며 어색하게 미소 짓는다.",
]

_RP_USER_LINES = [
    "\"괜찮아요? 아까부터 계속 창밖만 보고 있길래 걱정돼서요.\"",
    "\"여기서 기다리고 있었어? 생각보다 많이 늦어서 미안해.\"",
    "\"잠깐, 저 안개 너머에서 방금 무슨 소리 들리지 않았어?\"",
    "\"이 열쇠, 아까 그 서랍장에서 찾은 거 맞아? 뭔가 숨기고 있는 것 같은데.\"",
    "\"오늘 하루 정말 길었지. 잠깐만 아무 생각 말고 여기 앉아서 쉬자.\"",
    "\"그 제안, 정말 진심이야? 네가 먼저 그런 말을 꺼낼 줄은 몰랐는데.\"",
]

_RP_STYLE_DIRECTIVES = [
    "생생한 한국어 현대 소설체 묘사와 따옴표 대사를 섞어 2~3문단으로 이어 써 줘.",
    "*행동 지문*과 \"따옴표 대사\"를 자연스럽게 섞어 몰입감 있는 한국어 캐릭터 롤플레이 답변을 써 줘.",
    "캐릭터의 미세한 시선·표정·감정 변화와 대사를 한국어 소설 문체로 작성하고, 맨 끝에 [( 이름 | 기분: ... | 장소: ... | 행동: ... )] 형식의 상태창을 붙여 줘.",
    "자연스러운 한국어 구어체 대사와 감각적인 배경 묘사를 중심으로 다음 장면을 전개해 줘.",
]


def _extract_prompt_messages(row: dict[str, Any], fmt: str) -> list[dict[str, str]]:
    """Extract only prompt/context turns ending with a `user` turn (drop final off-policy assistant reply)."""
    msgs: list[dict[str, str]] = []
    role_map = {
        "system": "system",
        "developer": "system",
        "user": "user",
        "human": "user",
        "assistant": "assistant",
        "gpt": "assistant",
        "model": "assistant",
        "bot": "assistant",
    }

    def _consume_list(items: list[Any]) -> None:
        for m in items:
            if not isinstance(m, dict):
                continue
            raw_role = str(m.get("role") or m.get("from") or "").strip().lower()
            role = role_map.get(raw_role)
            content = m.get("content") if "content" in m else m.get("value")
            if isinstance(content, list):
                content = "\n".join(
                    str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text"
                )
            if role and isinstance(content, str) and content.strip():
                msgs.append({"role": role, "content": content.strip()})

    if fmt == "text":
        raw = row.get("text")
        if isinstance(raw, list):
            _consume_list(raw)
        elif isinstance(raw, str):
            for part in raw.split("<|im_start|>")[1:]:
                part = part.split("<|im_end|>")[0]
                if "\n" not in part:
                    continue
                role, content = part.split("\n", 1)
                role = role_map.get(role.strip().lower(), "")
                content = content.strip()
                if role and content:
                    msgs.append({"role": role, "content": content})
    elif fmt == "prompt_chosen":
        prompt = str(row.get("prompt") or "").strip()
        if prompt:
            msgs = [{"role": "user", "content": prompt}]
        elif isinstance(row.get("chosen"), list):
            _consume_list(row["chosen"])
    elif fmt == "qa":
        q = str(row.get("question") or "").strip()
        if q:
            msgs = [{"role": "user", "content": q}]
    elif fmt in ("conversations", "messages"):
        conv = row.get(fmt) or row.get("messages") or row.get("conversations") or []
        if isinstance(conv, list):
            _consume_list(conv)

    # Trim trailing assistant messages so the prompt ends on a user turn for Gemma 4 to answer on-policy.
    while msgs and msgs[-1]["role"] == "assistant":
        msgs.pop()
    # Keep at most the system prompt + last 5 turns so prompts fit comfortably within max_prompt_tokens.
    if len(msgs) > 7:
        if msgs[0]["role"] == "system":
            msgs = [msgs[0]] + msgs[-6:]
        else:
            msgs = msgs[-6:]
    # Ensure alternating roles, never starts on assistant after truncation, & ends with user
    cleaned: list[dict[str, str]] = []
    for m in msgs:
        if cleaned and cleaned[-1]["role"] == m["role"]:
            cleaned[-1]["content"] += "\n\n" + m["content"]
        else:
            cleaned.append(dict(m))
    start_idx = 1 if (cleaned and cleaned[0]["role"] == "system") else 0
    while len(cleaned) > start_idx and cleaned[start_idx]["role"] == "assistant":
        cleaned.pop(start_idx)
    if not cleaned or cleaned[-1]["role"] != "user":
        return []
    return cleaned


def build_charxcord_synthetic_prompts(count: int, seed: int) -> list[tuple[str, list[dict[str, str]]]]:
    rng = random.Random(seed + 1337)
    out: list[tuple[str, list[dict[str, str]]]] = []
    for _ in range(count):
        name, desc = rng.choice(_RP_CHARS)
        scene = rng.choice(_RP_SCENES)
        user_line = rng.choice(_RP_USER_LINES)
        style = rng.choice(_RP_STYLE_DIRECTIVES)
        sys_msg = (
            f"당신은 '{name}' 캐릭터로 한국어 롤플레이를 수행합니다.\n"
            f"[캐릭터 설정] {desc}\n"
            f"[지시] {style} 메타 설명이나 옵션 나열 없이 바로 장면과 대사로 답하세요."
        )
        user_msg = f"[현재 상황] {scene}\n\n나: {user_line}"
        out.append(("ko_rp_charx", [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]))
    return out


def render_gemma4_prompt(msgs: list[dict[str, str]]) -> str:
    """Render Gemma 4 canonical chat prompt matching `chat_template.jinja` (`enable_thinking=False`)."""
    parts = ["<bos>"]
    sys_chunks: list[str] = []
    conv: list[dict[str, str]] = []
    for m in msgs:
        if m["role"] == "system":
            sys_chunks.append(m["content"])
        else:
            conv.append(m)
    if sys_chunks:
        parts.append("<|turn>system\n" + "\n\n".join(sys_chunks) + "<turn|>\n")
    for m in conv:
        r = "model" if m["role"] == "assistant" else "user"
        parts.append(f"<|turn>{r}\n{m['content']}<turn|>\n")
    parts.append("<|turn>model\n<|channel>thought\n<channel|>")
    return "".join(parts)


def collect_prompts(args: argparse.Namespace) -> list[tuple[str, list[dict[str, str]], str]]:
    from datasets import load_dataset

    rng = random.Random(args.seed)
    collected: list[tuple[str, list[dict[str, str]]]] = []

    # 1. Optional custom prompts JSONL
    if args.custom_prompts_jsonl and os.path.exists(args.custom_prompts_jsonl):
        n_custom = 0
        with open(args.custom_prompts_jsonl, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                msgs = _extract_prompt_messages(obj, "messages")
                if msgs:
                    collected.append(("ko_rp_custom", msgs))
                    n_custom += 1
        print(f"[Prompts] Loaded {n_custom} custom prompts from {args.custom_prompts_jsonl}")

    # 2. CharxCord-style synthetic RP prompts
    n_syn = max(0, int(round(args.charx_synth * args.data_scale)))
    if n_syn > 0:
        collected.extend(build_charxcord_synthetic_prompts(n_syn, args.seed))
        print(f"[Prompts] Generated {n_syn} CharxCord-style Korean RP prompts")

    # 3. Curated HF Korean RP & General Chat prompt sources
    scale = max(0.01, args.data_scale)
    for tag, sources in [("ko_rp", KO_RP_PROMPT_SOURCES), ("ko_gen", KO_GEN_PROMPT_SOURCES)]:
        for ds_id, cfg_name, split, base_limit, fmt in sources:
            limit = max(1, int(round(base_limit * scale)))
            try:
                ds = load_dataset(ds_id, cfg_name, split=split, streaming=True)
                cnt = 0
                for row in ds:
                    msgs = _extract_prompt_messages(row, fmt)
                    if not msgs:
                        continue
                    joined = " ".join(m["content"] for m in msgs)
                    if not any("가" <= ch <= "힣" for ch in joined):
                        continue
                    collected.append((tag, msgs))
                    cnt += 1
                    if cnt >= limit:
                        break
                print(f"[Prompts] Loaded {cnt:5d} from {ds_id} ({cfg_name})")
            except Exception as ex:
                print(f"[Prompts] Skipping {ds_id} ({cfg_name}): {ex}")

    # 4. English replay (~20% of total)
    ko_cnt = sum(1 for t, _ in collected if t.startswith("ko"))
    en_limit = max(10, int(round(ko_cnt * 0.25)))
    try:
        ds_en = load_dataset("HuggingFaceH4/ultrachat_200k", "default", split="train_sft", streaming=True)
        cnt = 0
        for row in ds_en:
            msgs = _extract_prompt_messages(row, "messages")
            if msgs:
                collected.append(("en_replay", msgs))
                cnt += 1
            if cnt >= en_limit:
                break
        print(f"[Prompts] Loaded {cnt:5d} from HuggingFaceH4/ultrachat_200k (English replay)")
    except Exception as ex:
        print(f"[Prompts] Skipping English replay: {ex}")

    rng.shuffle(collected)
    if args.max_prompts > 0 and len(collected) > args.max_prompts:
        collected = collected[: args.max_prompts]

    rendered = [(tag, msgs, render_gemma4_prompt(msgs)) for tag, msgs in collected]
    ko_final = sum(1 for t, _, _ in rendered if t.startswith("ko"))
    print(
        f"[Prompts] Total ready: {len(rendered)} "
        f"(KO={ko_final} [{100.0*ko_final/max(1,len(rendered)):.1f}%], EN={len(rendered)-ko_final})"
    )
    return rendered


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage A: On-policy Korean RP trajectory generator for Gemma 4 MTP v2")
    p.add_argument("--model-id", default="google/gemma-4-26B-A4B-it", help="Teacher HuggingFace model ID")
    p.add_argument("--out-jsonl", required=True, help="Output JSONL path for on-policy trajectories")
    p.add_argument("--custom-prompts-jsonl", default="", help="Optional JSONL with custom CharxCord messages")
    p.add_argument("--data-scale", type=float, default=1.0, help="Dataset scale multiplier (1.0 -> ~16K prompts)")
    p.add_argument("--max-prompts", type=int, default=16000, help="Hard cap on total prompts to generate")
    p.add_argument("--charx-synth", type=int, default=1200, help="Synthetic CharxCord RP prompt count (scaled)")
    p.add_argument("--max-new-tokens", type=int, default=384, help="Max assistant tokens per on-policy rollout")
    p.add_argument("--max-model-len", type=int, default=2048, help="vLLM max_model_len")
    p.add_argument("--greedy-frac", type=float, default=0.30, help="Fraction generated greedily (rest T=0.80)")
    p.add_argument("--stoch-temp", type=float, default=0.80, help="Stochastic rollout temperature")
    p.add_argument("--stoch-top-p", type=float, default=0.95, help="Stochastic rollout top_p")
    p.add_argument("--stoch-min-p", type=float, default=0.05, help="Stochastic rollout min_p")
    p.add_argument("--chunk-size", type=int, default=1000, help="Flush to disk every N generated prompts")
    p.add_argument("--tp", type=int, default=1, help="vLLM tensor parallel size")
    p.add_argument("--gpu-mem-util", type=float, default=0.92, help="vLLM gpu_memory_utilization")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true", help="Validate prompt collection & formatting only (no GPU)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out_jsonl)), exist_ok=True)
    prompts = collect_prompts(args)
    if args.dry_run:
        sample_out = args.out_jsonl + ".dryrun_sample.json"
        with open(sample_out, "w", encoding="utf-8") as f:
            json.dump(
                [{"source": t, "messages": m, "prompt_preview": p[:400]} for t, m, p in prompts[:5]],
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"[DryRun] Verified {len(prompts)} prompts. Wrote preview -> {sample_out}")
        return

    # Resume support: track highest saved prompt_idx (or fallback to line count)
    done_idx = 0
    if os.path.exists(args.out_jsonl):
        lines_seen = 0
        max_pidx = -1
        with open(args.out_jsonl, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                lines_seen += 1
                try:
                    obj = json.loads(line)
                    if isinstance(obj.get("prompt_idx"), int):
                        max_pidx = max(max_pidx, obj["prompt_idx"])
                except ValueError:
                    pass
        done_idx = (max_pidx + 1) if max_pidx >= 0 else lines_seen
        print(f"[Resume] Found {lines_seen} existing rows in {args.out_jsonl}; resuming from prompt {done_idx}/{len(prompts)}")

    if done_idx >= len(prompts):
        print("[Done] All prompts already generated.")
        return

    from vllm import LLM, SamplingParams, TokensPrompt

    t0 = time.time()
    print(f"[vLLM] Loading {args.model_id} (tp={args.tp}, max_model_len={args.max_model_len})...")
    llm = LLM(
        model=args.model_id,
        dtype="bfloat16",
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        enable_chunked_prefill=True,
        trust_remote_code=True,
    )
    vtok = llm.get_tokenizer()
    max_prompt_tokens = max(128, args.max_model_len - args.max_new_tokens - 16)
    print(f"[vLLM] Loaded in {time.time() - t0:.1f}s (max_prompt_tokens={max_prompt_tokens})")

    sp_greedy = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_new_tokens,
        stop=["<turn|>", "<eos>"],
    )
    sp_stoch = SamplingParams(
        temperature=args.stoch_temp,
        top_p=args.stoch_top_p,
        min_p=args.stoch_min_p,
        max_tokens=args.max_new_tokens,
        stop=["<turn|>", "<eos>"],
    )

    gen_t0 = time.time()
    total_gen_toks = 0
    written = 0
    with open(args.out_jsonl, "a", encoding="utf-8") as outf:
        for start in range(done_idx, len(prompts), args.chunk_size):
            batch = prompts[start : start + args.chunk_size]
            batch_inputs: list[TokensPrompt] = []
            batch_prompt_ids: list[list[int]] = []
            for _, _, p_str in batch:
                # Tokenize with add_special_tokens=False because render_gemma4_prompt already starts with <bos>
                p_ids = vtok.encode(p_str, add_special_tokens=False)
                if len(p_ids) > max_prompt_tokens:
                    # Preserve leading <bos>/system prefix + recent turn tail including generation header
                    head = min(64, max_prompt_tokens // 4)
                    p_ids = p_ids[:head] + p_ids[-(max_prompt_tokens - head) :]
                batch_prompt_ids.append(p_ids)
                batch_inputs.append(TokensPrompt(prompt_token_ids=p_ids))
            batch_sp = [
                sp_greedy if ((start + i) % 10 < int(round(args.greedy_frac * 10))) else sp_stoch
                for i in range(len(batch))
            ]
            outputs = llm.generate(batch_inputs, batch_sp, use_tqdm=True)
            for i, ((tag, msgs, prompt_str), p_ids, out) in enumerate(zip(batch, batch_prompt_ids, outputs)):
                if not out.outputs:
                    continue
                resp = out.outputs[0].text.strip()
                if len(resp) < 16:
                    continue
                n_tok = len(out.outputs[0].token_ids)
                total_gen_toks += n_tok
                rec = {
                    "prompt_idx": start + i,
                    "source": tag,
                    "messages": msgs + [{"role": "assistant", "content": resp}],
                    "prompt_text": prompt_str,
                    "prompt_token_ids": p_ids,
                    "response_text": resp,
                    "gen_tokens": n_tok,
                }
                outf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
            outf.flush()
            dt = max(1e-6, time.time() - gen_t0)
            print(
                f"[Gen] {min(start + len(batch), len(prompts))}/{len(prompts)} "
                f"| written={written} | {total_gen_toks/dt:.1f} gen tok/s | elapsed={dt/60:.1f}m"
            )

    print(f"[Done] Saved {done_idx + written} on-policy trajectories -> {args.out_jsonl}")


if __name__ == "__main__":
    main()
