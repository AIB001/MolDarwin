#!/usr/bin/env bash
# Surgical Paired Ablation (#2): Soft-Risk Gen6 PRISM-RSI (`A3_soft_gen6`) vs Hard-Cutoff Gen6 (`A3_hard_gen6`)
#
# Tests the exact causal hypothesis discovered from the 96-run Wave C2 v3 matrix:
#   - Converting rigid cross-family L1 cutoffs (strain <= 4.5, contact_recall >= 0.80) into
#     soft MD-escalation / tie-breaker diagnostic guidance + adding RBFE hysteresis (> 0.8 kcal/mol)
#     caution + reducing L2 prior shrinkage (0.08 -> 0.015 so gnina_cnn ~ 0.735) eliminates
#     hard-rule over-constraint on structurally distinct blind pockets (eg5, syk, tnks2, cdk8).
#
# Runs 24 strictly paired blind evaluations (exact same opaque shuffles as Wave C2 v3):
#   - Opus-5  Seed-0 (6 targets) + Seed-1 (6 targets) = 12 runs (3 parallel workers -> ~25-30 min)
#   - Sonnet-5 Seed-0 (6 targets) + Seed-1 (6 targets) = 12 runs (2 parallel workers -> ~30-40 min)
# Zero GPU usage (runs cleanly on spare CPU/API capacity alongside 8-GPU 0.50ns RBFE!).

set -euo pipefail

MOL_LAB="${MOL_LAB_ROOT:-/data3/zx/mol-lab-vnext}"
VAULT="${MOL_LAB_VAULT_ROOT:-/data3/zx/mol-lab-vault}"
PY="${MOL_LAB}/.venv/bin/python"

export VIRTUAL_ENV="${MOL_LAB}/.venv"
export PATH="${MOL_LAB}/.venv/bin:/home/zx/.local/bin:${PATH}"
export PYTHONPATH="${MOL_LAB}/moldarwin/src:${MOL_LAB}/molorigin/src:${MOL_LAB}/molcat/src:${MOL_LAB}"
export MOL_LAB_ROOT="${MOL_LAB}"
export MOL_LAB_VAULT_ROOT="${VAULT}"
export DISABLE_AUTOUPDATER="1"

QROOT="${VAULT}/runs/exp2_soft_gen6_queue"
LOG_DIR="${QROOT}/logs"
STATUS_FILE="${QROOT}/STATUS.txt"
mkdir -p "${LOG_DIR}"

RSI_SOFT="${VAULT}/runs/tier4_prism_empowered_rsi_v3_soft"
GB_DIR="${VAULT}/runs/tier3_docked_feedback_v1/groupB"
RBFE_V3="${VAULT}/runs/tier3_rbfe_minpert_v3"

O_S0="${VAULT}/runs/tier4_prism_skill_agent_eval_v3_soft_opus5_s0"
O_S1="${VAULT}/runs/tier4_prism_skill_agent_eval_v3_soft_opus5_s1"
S_S0="${VAULT}/runs/tier4_prism_skill_agent_eval_v3_soft_sonnet5_s0"
S_S1="${VAULT}/runs/tier4_prism_skill_agent_eval_v3_soft_sonnet5_s1"

log_status() {
  local msg="[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"
  echo "${msg}" | tee -a "${STATUS_FILE}"
}

log_status "START Exp #2 Soft-Risk Gen6 Paired Ablation (PID=$$, 24 paired runs: 12 Opus-5 + 12 Sonnet-5)"

# Opus-5 Track (3 parallel workers: eg5+hif2a, shp2+tnks2, syk+cdk8 across Seed-0 then Seed-1)
(
  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_SOFT}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_V3}" \
    --out-root "${O_S0}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_soft_o0 \
    --targets eg5 hif2a --arms A3_prism_mature_gen6 --seed-offset 0 \
    --model claude-opus-5 --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 28 --timeout-s 900 --skip-delivered \
    > "${LOG_DIR}/opus_s0_w1.log" 2>&1 &
  PO1=$!
  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_SOFT}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_V3}" \
    --out-root "${O_S0}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_soft_o0 \
    --targets shp2 tnks2 --arms A3_prism_mature_gen6 --seed-offset 0 \
    --model claude-opus-5 --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 28 --timeout-s 900 --skip-delivered \
    > "${LOG_DIR}/opus_s0_w2.log" 2>&1 &
  PO2=$!
  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_SOFT}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_V3}" \
    --out-root "${O_S0}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_soft_o0 \
    --targets syk cdk8 --arms A3_prism_mature_gen6 --seed-offset 0 \
    --model claude-opus-5 --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 28 --timeout-s 900 --skip-delivered \
    > "${LOG_DIR}/opus_s0_w3.log" 2>&1 &
  PO3=$!
  wait $PO1 $PO2 $PO3 || true
  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_SOFT}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_V3}" \
    --out-root "${O_S0}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_soft_o0 \
    --targets eg5 hif2a shp2 tnks2 syk cdk8 --arms A3_prism_mature_gen6 --seed-offset 0 \
    --model claude-opus-5 --skip-delivered > "${LOG_DIR}/opus_s0_agg.log" 2>&1 || true
  log_status "DONE Opus-5 Soft-Gen6 Seed-0 (6/6)"

  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_SOFT}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_V3}" \
    --out-root "${O_S1}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_soft_o1 \
    --targets eg5 hif2a --arms A3_prism_mature_gen6 --seed-offset 1 \
    --model claude-opus-5 --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 28 --timeout-s 900 --skip-delivered \
    > "${LOG_DIR}/opus_s1_w1.log" 2>&1 &
  PO4=$!
  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_SOFT}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_V3}" \
    --out-root "${O_S1}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_soft_o1 \
    --targets shp2 tnks2 --arms A3_prism_mature_gen6 --seed-offset 1 \
    --model claude-opus-5 --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 28 --timeout-s 900 --skip-delivered \
    > "${LOG_DIR}/opus_s1_w2.log" 2>&1 &
  PO5=$!
  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_SOFT}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_V3}" \
    --out-root "${O_S1}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_soft_o1 \
    --targets syk cdk8 --arms A3_prism_mature_gen6 --seed-offset 1 \
    --model claude-opus-5 --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 28 --timeout-s 900 --skip-delivered \
    > "${LOG_DIR}/opus_s1_w3.log" 2>&1 &
  PO6=$!
  wait $PO4 $PO5 $PO6 || true
  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_SOFT}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_V3}" \
    --out-root "${O_S1}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_soft_o1 \
    --targets eg5 hif2a shp2 tnks2 syk cdk8 --arms A3_prism_mature_gen6 --seed-offset 1 \
    --model claude-opus-5 --skip-delivered > "${LOG_DIR}/opus_s1_agg.log" 2>&1 || true
  log_status "DONE Opus-5 Soft-Gen6 Seed-1 (12/12)"
) & POPUS=$!

# Sonnet-5 Track (2 parallel workers: respects active Sonnet-5 Tier-1 concurrency=2 -> total <=4 Sonnet-5)
(
  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_SOFT}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_V3}" \
    --out-root "${S_S0}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_soft_s0 \
    --targets eg5 hif2a shp2 --arms A3_prism_mature_gen6 --seed-offset 0 \
    --model claude-sonnet-5 --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 28 --timeout-s 720 --skip-delivered \
    > "${LOG_DIR}/son5_s0_w1.log" 2>&1 &
  PS1=$!
  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_SOFT}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_V3}" \
    --out-root "${S_S0}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_soft_s0 \
    --targets tnks2 syk cdk8 --arms A3_prism_mature_gen6 --seed-offset 0 \
    --model claude-sonnet-5 --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 28 --timeout-s 720 --skip-delivered \
    > "${LOG_DIR}/son5_s0_w2.log" 2>&1 &
  PS2=$!
  wait $PS1 $PS2 || true
  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_SOFT}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_V3}" \
    --out-root "${S_S0}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_soft_s0 \
    --targets eg5 hif2a shp2 tnks2 syk cdk8 --arms A3_prism_mature_gen6 --seed-offset 0 \
    --model claude-sonnet-5 --skip-delivered > "${LOG_DIR}/son5_s0_agg.log" 2>&1 || true
  log_status "DONE Sonnet-5 Soft-Gen6 Seed-0 (6/6)"

  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_SOFT}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_V3}" \
    --out-root "${S_S1}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_soft_s1 \
    --targets eg5 hif2a shp2 --arms A3_prism_mature_gen6 --seed-offset 1 \
    --model claude-sonnet-5 --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 28 --timeout-s 720 --skip-delivered \
    > "${LOG_DIR}/son5_s1_w1.log" 2>&1 &
  PS3=$!
  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_SOFT}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_V3}" \
    --out-root "${S_S1}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_soft_s1 \
    --targets tnks2 syk cdk8 --arms A3_prism_mature_gen6 --seed-offset 1 \
    --model claude-sonnet-5 --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 28 --timeout-s 720 --skip-delivered \
    > "${LOG_DIR}/son5_s1_w2.log" 2>&1 &
  PS4=$!
  wait $PS3 $PS4 || true
  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_SOFT}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_V3}" \
    --out-root "${S_S1}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_soft_s1 \
    --targets eg5 hif2a shp2 tnks2 syk cdk8 --arms A3_prism_mature_gen6 --seed-offset 1 \
    --model claude-sonnet-5 --skip-delivered > "${LOG_DIR}/son5_s1_agg.log" 2>&1 || true
  log_status "DONE Sonnet-5 Soft-Gen6 Seed-1 (12/12)"
) & PSONNET=$!

wait $POPUS $PSONNET || true
log_status "ALL 24 EXP #2 SOFT-RISK GEN6 PAIRED RUNS COMPLETE!"
