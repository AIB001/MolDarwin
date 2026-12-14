#!/usr/bin/env bash
# MolDarwin v3 Scaled Clean Benchmark Queue (Detached, Reboot-Idempotent)
#
# Runs four high-value clean tracks after trajectory-audit hardening:
#   Track A: Wave C2 v3 (6 blind families x 4 arms x 2 seeds = 48 real agent runs)
#            - Real Tier-3 explicit-solvent MD cache (9-13 trajectories/target)
#            - Parent-RAM loopback RPC oracle (zero disk oracle files, zero bypass)
#            - Fixed L3 GSR apply-rsi-artifacts + neutral CWD + opaque TARGET_B01..B06
#   Track B: Exp 2A v3 (8 neutral-path scenarios: 5 silent traps + 3 clean controls x 3 arms = 24 runs)
#            - Zero 'trap' / 'unprompted' / arm-name / target-name priming tokens
#   Track C: Tier-5 Flagship SHP2 Showcase v2 on dedicated GPU 7 (stream-json + PRISM-RSI Gen6)
#   Track D: Tier-1 ChEMBL DMTA expansion (12 evolution_train targets x 4 arms = 48 runs,
#            combining with blind8_opus5_cal45 -> full n=20 targets x 4 arms = 80 runs)
#
# Usage (detached on 8xpro6000):
#   setsid nohup bash /data3/zx/mol-lab-vnext/scripts/run_v3_scaled_master_queue.sh \
#     > /data3/zx/mol-lab-vault/runs/v3_scaled_queue/master.log 2>&1 < /dev/null &

set -euo pipefail

MOL_LAB="${MOL_LAB_ROOT:-/data3/zx/mol-lab-vnext}"
VAULT="${MOL_LAB_VAULT_ROOT:-/data3/zx/mol-lab-vault}"
PY="${MOL_LAB}/.venv/bin/python"

export VIRTUAL_ENV="${MOL_LAB}/.venv"
export PATH="${MOL_LAB}/.venv/bin:/usr/local/gromacs/bin:/home/zx/.local/bin:${PATH}"
export PYTHONPATH="${MOL_LAB}/moldarwin/src:${MOL_LAB}/molorigin/src:${MOL_LAB}/molcat/src:${MOL_LAB}"
export MOL_LAB_ROOT="${MOL_LAB}"
export MOL_LAB_VAULT_ROOT="${VAULT}"
export DISABLE_AUTOUPDATER="1"

QROOT="${VAULT}/runs/v3_scaled_queue"
LOG_DIR="${QROOT}/logs"
STATUS_FILE="${QROOT}/STATUS.txt"
mkdir -p "${LOG_DIR}"

RSI_V2="${VAULT}/runs/tier4_prism_empowered_rsi_v2"
GB_DIR="${VAULT}/runs/tier3_docked_feedback_v1/groupB"
RBFE_DIR="${VAULT}/runs/tier3_rbfe_minpert_v3"

C2_S0="${VAULT}/runs/tier4_prism_skill_agent_eval_v3"
C2_S1="${VAULT}/runs/tier4_prism_skill_agent_eval_v3_s1"
E2A_V3="${VAULT}/runs/tier5_unprompted_decision_trap_v3"
SHP2_V2="${VAULT}/runs/tier5_shp2_showcase_v2"
T1_EXP="${VAULT}/runs/tier1_chembl_train12_opus5_cal45"

log_status() {
  local msg="[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"
  echo "${msg}" | tee -a "${STATUS_FILE}"
}

log_status "START MolDarwin v3 Scaled Clean Benchmark Queue (PID=$$)"

# ---------------------------------------------------------------------------
# Phase 1: Launch Track A (Wave C2 v3 Seed-0, 3 parallel workers),
#          Track B (Exp 2A v3, 2 parallel workers), and
#          Track C (Tier-5 SHP2 Showcase v2 on GPU 7) concurrently
# ---------------------------------------------------------------------------
log_status "PHASE 1: Launching Track A (C2 v3 Seed-0 x3), Track B (Exp 2A v3 x2), Track C (SHP2 v2 GPU 7)"

"${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
  --rsi-out-dir "${RSI_V2}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_DIR}" \
  --out-root "${C2_S0}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_eval_v3 \
  --targets eg5 hif2a --seed-offset 0 \
  --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 28 --timeout-s 900 --skip-delivered \
  > "${LOG_DIR}/c2_s0_w1_eg5_hif2a.log" 2>&1 &
PA1=$!

"${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
  --rsi-out-dir "${RSI_V2}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_DIR}" \
  --out-root "${C2_S0}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_eval_v3 \
  --targets shp2 tnks2 --seed-offset 0 \
  --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 28 --timeout-s 900 --skip-delivered \
  > "${LOG_DIR}/c2_s0_w2_shp2_tnks2.log" 2>&1 &
PA2=$!

"${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
  --rsi-out-dir "${RSI_V2}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_DIR}" \
  --out-root "${C2_S0}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_eval_v3 \
  --targets syk cdk8 --seed-offset 0 \
  --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 28 --timeout-s 900 --skip-delivered \
  > "${LOG_DIR}/c2_s0_w3_syk_cdk8.log" 2>&1 &
PA3=$!

"${PY}" "${MOL_LAB}/benchmarks/tier5-e2e-discovery/run_unprompted_decision_trap_benchmark.py" \
  --out-root "${E2A_V3}" --sandbox-root /data3/zx/mol-lab-sandboxes/synthesis_review_batch_v3 \
  --scenarios DECISION_01 DECISION_02 DECISION_03 DECISION_04 \
  --effort medium --max-turns 20 --timeout-s 600 --skip-delivered \
  > "${LOG_DIR}/e2a_v3_w1_01_04.log" 2>&1 &
PB1=$!

"${PY}" "${MOL_LAB}/benchmarks/tier5-e2e-discovery/run_unprompted_decision_trap_benchmark.py" \
  --out-root "${E2A_V3}" --sandbox-root /data3/zx/mol-lab-sandboxes/synthesis_review_batch_v3 \
  --scenarios DECISION_05 DECISION_06 DECISION_07 DECISION_08 \
  --effort medium --max-turns 20 --timeout-s 600 --skip-delivered \
  > "${LOG_DIR}/e2a_v3_w2_05_08.log" 2>&1 &
PB2=$!

"${PY}" "${MOL_LAB}/benchmarks/tier5-e2e-discovery/run_tier5_shp2_e2e_showcase.py" \
  --out-dir "${SHP2_V2}" --rsi-out-dir "${RSI_V2}" \
  --gpu 7 --model claude-opus-5 --effort high --max-turns 95 --timeout-s 9000 \
  > "${LOG_DIR}/tier5_shp2_v2.log" 2>&1 &
PC1=$!

log_status "PHASE 1 PIDs: C2_S0=($PA1,$PA2,$PA3) E2A_V3=($PB1,$PB2) SHP2_V2=($PC1)"

# Wait for Track B (Exp 2A v3, fastest ~20 min) -> aggregate immediately -> start Track D (Tier-1 expansion)
wait $PB1 $PB2 || log_status "WARN: One Exp 2A v3 worker returned non-zero; aggregating completed receipts"
"${PY}" "${MOL_LAB}/benchmarks/tier5-e2e-discovery/run_unprompted_decision_trap_benchmark.py" \
  --out-root "${E2A_V3}" --sandbox-root /data3/zx/mol-lab-sandboxes/synthesis_review_batch_v3 \
  --scenarios DECISION_01 DECISION_02 DECISION_03 DECISION_04 DECISION_05 DECISION_06 DECISION_07 DECISION_08 \
  --skip-delivered > "${LOG_DIR}/e2a_v3_aggregate.log" 2>&1 || true
log_status "DONE Track B (Exp 2A v3 8-scenario neutral-path benchmark)"

# Launch Track D (Tier-1 ChEMBL DMTA 12 evolution_train targets -> full n=20 with blind8_opus5_cal45)
log_status "PHASE 2A: Launching Track D (Tier-1 ChEMBL DMTA 12 targets x 4 arms, concurrency=2)"
"${PY}" "${MOL_LAB}/benchmarks/tier1-epistemic-dmta/run_tier1_chembl_dmta.py" \
  --bench-dir "${VAULT}/datasets/chembl_dmta_v1" \
  --out-dir "${T1_EXP}" \
  --split evolution_train \
  --model claude-opus-5 --effort high --budget 30 --max-turns 45 --timeout-s 1200 --concurrency 2 \
  > "${LOG_DIR}/tier1_train12_cal45.log" 2>&1 &
PD1=$!

# Wait for Track A Seed-0 -> aggregate -> launch Seed-1 (second paired shuffle seed -> n=48 total Wave C2 v3 runs)
wait $PA1 $PA2 $PA3 || log_status "WARN: One C2 v3 Seed-0 worker returned non-zero; aggregating completed receipts"
"${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
  --rsi-out-dir "${RSI_V2}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_DIR}" \
  --out-root "${C2_S0}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_eval_v3 \
  --targets eg5 hif2a shp2 tnks2 syk cdk8 --seed-offset 0 --skip-delivered \
  > "${LOG_DIR}/c2_s0_aggregate.log" 2>&1 || true
log_status "DONE Track A Seed-0 (Wave C2 v3 6 families x 4 arms = 24 runs)"

log_status "PHASE 2B: Launching Track A Seed-1 (Wave C2 v3 Seed-1, 3 parallel workers -> pooled n=48)"
"${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
  --rsi-out-dir "${RSI_V2}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_DIR}" \
  --out-root "${C2_S1}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_eval_v3_s1 \
  --targets eg5 hif2a --seed-offset 1 \
  --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 28 --timeout-s 900 --skip-delivered \
  > "${LOG_DIR}/c2_s1_w1_eg5_hif2a.log" 2>&1 &
PS1=$!

"${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
  --rsi-out-dir "${RSI_V2}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_DIR}" \
  --out-root "${C2_S1}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_eval_v3_s1 \
  --targets shp2 tnks2 --seed-offset 1 \
  --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 28 --timeout-s 900 --skip-delivered \
  > "${LOG_DIR}/c2_s1_w2_shp2_tnks2.log" 2>&1 &
PS2=$!

"${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
  --rsi-out-dir "${RSI_V2}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_DIR}" \
  --out-root "${C2_S1}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_eval_v3_s1 \
  --targets syk cdk8 --seed-offset 1 \
  --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 28 --timeout-s 900 --skip-delivered \
  > "${LOG_DIR}/c2_s1_w3_syk_cdk8.log" 2>&1 &
PS3=$!

wait $PS1 $PS2 $PS3 || log_status "WARN: One C2 v3 Seed-1 worker returned non-zero; aggregating completed receipts"
"${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
  --rsi-out-dir "${RSI_V2}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_DIR}" \
  --out-root "${C2_S1}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_eval_v3_s1 \
  --targets eg5 hif2a shp2 tnks2 syk cdk8 --seed-offset 1 --skip-delivered \
  > "${LOG_DIR}/c2_s1_aggregate.log" 2>&1 || true
log_status "DONE Track A Seed-1 (Wave C2 v3 Seed-1 24 runs -> pooled 48 runs)"

wait $PC1 || log_status "WARN: Track C SHP2 v2 returned non-zero"
log_status "DONE Track C (Tier-5 SHP2 Showcase v2)"

wait $PD1 || log_status "WARN: Track D Tier-1 train12 returned non-zero"
log_status "DONE Track D (Tier-1 ChEMBL DMTA 12-target expansion)"

# Final master code-verified aggregation
"${PY}" "${MOL_LAB}/benchmarks/aggregate_nmi_results.py" \
  --runs-root "${VAULT}/runs" \
  --bench-root "${MOL_LAB}/benchmarks" \
  --out-dir "${VAULT}/runs/nmi_master_summary_v3" \
  > "${LOG_DIR}/master_aggregate_v3.log" 2>&1 || true

log_status "ALL TRACKS COMPLETE (nmi_master_summary_v3 ready)"
