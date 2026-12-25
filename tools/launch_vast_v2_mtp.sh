#!/usr/bin/env bash
# ==============================================================================
# g4x — v2 On-Policy Korean RP MTP Distillation Vast.ai Launcher (SAFE DRY-RUN DEFAULT)
#
# Usage:
#   ./tools/launch_vast_v2_mtp.sh                # Dry-run: shows balance, PyTorch 2.7+ H100/H200 offers & cost estimate ($0 spend)
#   ./tools/launch_vast_v2_mtp.sh --execute      # Prints exact manual confirmation checklist & launch commands
#
# Estimated Budget (PyTorch 2.7+ native grouped_mm + vLLM batched on-policy gen):
#   - Stage A (vLLM 15K-16K on-policy Gemma 4 Korean RP rollouts): ~25-35 min
#   - Stage B (Assistant-masked K=4 KL distill, 6000 steps, frozen output scales): ~35-45 min
#   - Total H100 NVL 94GB (~$2.0-$2.5/hr): ~$2.50 - $4.00 (fits inside existing $4.94 Vast.ai balance!)
# ==============================================================================
set -euo pipefail

MODE="dry-run"
MAX_DPH="${MAX_DPH:-3.00}"
MAX_PROMPTS="${MAX_PROMPTS:-15000}"
MAX_STEPS="${MAX_STEPS:-6000}"
DOCKER_IMAGE="${DOCKER_IMAGE:-vllm/vllm-openai:latest}"

for arg in "$@"; do
  case "$arg" in
    --execute) MODE="execute" ;;
    --dry-run) MODE="dry-run" ;;
    *) echo "Unknown arg: $arg (use --dry-run or --execute)" >&2; exit 1 ;;
  esac
done

echo "============================================================"
echo " g4x v2 On-Policy Korean RP MTP Launcher (mode: ${MODE})"
echo "============================================================"
echo "1) Checking Vast.ai account balance & active instances..."
python3 - <<'PY'
import json, subprocess
try:
    u = json.loads(subprocess.check_output(["vastai", "show", "user", "--raw"], text=True))
    print(f"  Credit: ${u.get('credit', 0):.4f}  |  Balance: ${u.get('balance', 0):.4f}")
except Exception as e:
    print(f"  (vastai show user failed: {e})")
PY
vastai show instances

echo ""
echo "2) Searching H100 / H200 / B200 / RTX PRO 6000 (>=80 GiB VRAM, CUDA>=12.6, <= \$${MAX_DPH}/hr)..."
MAX_DPH="${MAX_DPH}" python3 - <<'PY'
import json, os, subprocess
max_dph = os.environ["MAX_DPH"]
raw = subprocess.check_output([
    "vastai", "search", "offers", "--raw",
    f"gpu_ram>=80 num_gpus=1 cuda_vers>=12.6 dph<={max_dph} reliability>=0.98 disk_space>=150 inet_down>=500",
    "-o", "dph+"
], text=True)
offers = json.loads(raw)
hop = [o for o in offers if any(k in (o.get("gpu_name") or "") for k in ("H100", "H200", "B200", "B300", "PRO 6000", "PRO_6000"))]
print(f"  Found {len(hop)} Hopper/Blackwell offers (out of {len(offers)} total >=80GB offers <= ${max_dph}/hr):")
print(f"  {'ID':>10} {'GPU':<22} {'VRAM':>6} {'$/hr':>7} {'CUDA':>5} {'Down':>6} {'Rel':>6}  {'Location'}")
for o in hop[:15]:
    print(f"  {o['id']:>10} {o.get('gpu_name',''):<22} {o.get('gpu_ram',0)/1024:>5.0f}G {o.get('dph_total',0):>7.3f} {o.get('cuda_max_good',0):>5.1f} {o.get('inet_down',0):>6.0f} {o.get('reliability2',0)*100:>5.1f}%  {o.get('geolocation','')}")
PY

echo ""
echo "3) Planned Remote Pipeline (Docker: ${DOCKER_IMAGE}, PyTorch 2.7+ native grouped_mm):"
cat <<REMOTE_PLAN
  [Remote Stage A — On-Policy Gemma 4 Rollouts (~25-35 min)]
    python3 tools/generate_onpolicy_ko_rp.py \\
      --model-id google/gemma-4-26B-A4B-it \\
      --out-jsonl /workspace/v2_onpolicy_ko_rp.jsonl \\
      --max-prompts ${MAX_PROMPTS} \\
      --max-new-tokens 384 --greedy-frac 0.30 --stoch-temp 0.80

  [Remote Stage B — Assistant-Masked K=4 KL Distillation (~35-45 min)]
    python3 tools/distill_ko_mtp.py \\
      --warmstart /workspace/gemma-4-26B-A4B-it-mtp-fresh-astra.gguf \\
      --onpolicy-jsonl /workspace/v2_onpolicy_ko_rp.jsonl \\
      --assistant-only-loss \\
      --freeze-output-scales \\
      --kl-weight 0.85 \\
      --seq-len 1024 --max-steps ${MAX_STEPS} --grad-accum 4 --lr 1.0e-4 \\
      --wise-ft-alphas 0.35,0.55,0.75 \\
      --out-dir /workspace/g4x_ko_mtp_v2_out

  [Cleanup & Safety]
    - Stream local ~/.cache/huggingface/token via ssh (chmod 600), NEVER embed in args/logs
    - Verify SHA-256 on downloaded Q4_0 / best / F16 / WiSE-FT GGUFs
    - Delete remote HF token & run: vastai destroy instance <INSTANCE_ID>
REMOTE_PLAN

if [[ "${MODE}" == "dry-run" ]]; then
  echo ""
  echo "[DryRun] No instance rented, \$0.00 spent. Re-run or instruct the agent when ready to launch!"
  exit 0
fi

echo ""
echo "[Guard] Direct auto-rent is intentionally gated to prevent accidental billing."
echo "Pick an OFFER_ID from the table above and run:"
echo "  vastai create instance <OFFER_ID> --image ${DOCKER_IMAGE} --disk 160 --ssh --direct"
