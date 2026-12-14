#!/usr/bin/env bash
# Master Reboot-Resumable Parallel GPU + RSI Queue Orchestrator for PRISM-Empowered Physics-RSI.
# Runs strictly outside dev source tree (all outputs under /data3/zx/mol-lab-vault/runs/).
set -euo pipefail

MOL_LAB="/data3/zx/mol-lab-vnext"
VAULT="/data3/zx/mol-lab-vault"
PY="${MOL_LAB}/.venv/bin/python"
LOG_DIR="${VAULT}/runs/prism_rsi_queue_v1/logs"
mkdir -p "${LOG_DIR}"

export VIRTUAL_ENV="${MOL_LAB}/.venv"
export PATH="${MOL_LAB}/.venv/bin:/usr/local/gromacs/bin:/home/zx/.local/bin:${PATH}"
export PYTHONPATH="${MOL_LAB}/moldarwin/src:${MOL_LAB}/molorigin/src:${MOL_LAB}/molcat/src:${MOL_LAB}"
export MOL_LAB_ROOT="${MOL_LAB}"
export MOL_LAB_VAULT_ROOT="${VAULT}"
export DISABLE_AUTOUPDATER="1"

log() {
  echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $*" | tee -a "${LOG_DIR}/master_queue.log"
}

run_docked_if_needed() {
  local grp="$1"
  local tgt="$2"
  local gpu="$3"
  local out_dir="${VAULT}/runs/tier3_docked_feedback_v1/${grp}/${tgt}"
  if [ -f "${out_dir}/tier3_docked_feedback_report.json" ]; then
    log "SKIP GPU ${gpu}: ${grp}/${tgt} docked feedback already DONE"
    return 0
  fi
  local extra=""
  if [ -f "${out_dir}/docking/docking_summary.json" ]; then
    extra="--reuse-docking"
  fi
  log "LAUNCH GPU ${gpu}: ${grp}/${tgt} docked feedback (${extra:-fresh})"
  "${PY}" "${MOL_LAB}/benchmarks/tier3-physics-fep/run_tier3_docked_feedback.py" \
    --target "${tgt}" --out-dir "${out_dir}" \
    --gpu "${gpu}" --md-ns 3.0 --n-decoys 8 --round1-md-budget 8 --round2-md-budget 4 --omp-threads 6 ${extra} \
    >> "${LOG_DIR}/gpu${gpu}_${grp}_${tgt}.log" 2>&1 || log "WARN: GPU ${gpu} ${grp}/${tgt} exited non-zero"
}

run_rbfe_if_needed() {
  local tgt="$1"
  local gpu="$2"
  local out_dir="${VAULT}/runs/tier3_rbfe_minpert_v3/${tgt}"
  if [ -f "${out_dir}/tier3_rbfe_cycle_report.json" ]; then
    log "SKIP GPU ${gpu}: RBFE ${tgt} already DONE"
    return 0
  fi
  log "LAUNCH/RESUME GPU ${gpu}: 21-win RBFE ${tgt}"
  "${PY}" "${MOL_LAB}/benchmarks/tier3-physics-fep/run_tier3_rbfe_fep.py" \
    --target "${tgt}" --out-dir "${out_dir}" \
    --gpu "${gpu}" --n-windows 21 --window-ns 0.25 --omp-threads 6 \
    >> "${LOG_DIR}/gpu${gpu}_rbfe_${tgt}.log" 2>&1 || log "WARN: GPU ${gpu} RBFE ${tgt} exited non-zero"
}

log "=== RESUMING PRISM-EMPOWERED RSI MASTER QUEUE (REBOOT-IDEMPOTENT) ==="

# ---------------------------------------------------------------------------
# 8 Independent GPU Lanes (all checkpoint-resumable!)
# ---------------------------------------------------------------------------
(
  run_docked_if_needed groupB eg5 0
  run_docked_if_needed groupB syk 0
) &
PID_0=$!

(
  run_docked_if_needed groupB hif2a 1
  run_docked_if_needed groupB cdk8 1
) &
PID_1=$!

(
  run_rbfe_if_needed cdk8 2
) &
PID_2=$!

(
  run_docked_if_needed groupB tnks2 3
) &
PID_3=$!

(
  run_docked_if_needed groupA ptp1b 4
) &
PID_4=$!

(
  run_rbfe_if_needed pfkfb3 5
) &
PID_5=$!

(
  run_rbfe_if_needed p38 6
) &
PID_6=$!

(
  run_rbfe_if_needed ptp1b 7
) &
PID_7=$!

log "ALL 8 GPU LANES DISPATCHED (PIDs: ${PID_0} ${PID_1} ${PID_2} ${PID_3} ${PID_4} ${PID_5} ${PID_6} ${PID_7})"

for pid in ${PID_0} ${PID_1} ${PID_2} ${PID_3} ${PID_4} ${PID_5} ${PID_6} ${PID_7}; do
  wait "${pid}" || log "WARN: GPU lane pid=${pid} exited non-zero"
done

log "ALL 8 GPU LANES COMPLETE! STARTING WAVE C1 + C2..."

# ---------------------------------------------------------------------------
# Wave C1: Full 6-Train -> 6-Blind Multi-Round PRISM-Empowered RSI Benchmark
# ---------------------------------------------------------------------------
RSI_OUT="${VAULT}/runs/tier4_prism_empowered_rsi_v1"
log "LAUNCH Wave C1: run_prism_empowered_rsi_benchmark.py -> ${RSI_OUT}"
"${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_empowered_rsi_benchmark.py" \
  --group-a-dir "${VAULT}/runs/tier3_docked_feedback_v1/groupA" \
  --group-b-dir "${VAULT}/runs/tier3_docked_feedback_v1/groupB" \
  --rbfe-dir "${VAULT}/runs/tier3_rbfe_minpert_v3" \
  --real-legacy-audit "${VAULT}/runs/tier3_rbfe_21win_v2/tier3_rbfe_legacy_l0_quarantine_audit.json" \
  --pack-src "${MOL_LAB}/moldarwin/packs/pack-lead-optimization" \
  --out-dir "${RSI_OUT}" \
  --md-budget-per-target 6 \
  > "${LOG_DIR}/wave_c1_prism_rsi.log" 2>&1

log "COMPLETED Wave C1: ${RSI_OUT}/prism_empowered_rsi_summary.json"

# ---------------------------------------------------------------------------
# Wave C2: Real Claude Code Agent Evaluation Consuming PRISM-Compiled
# L1 SKILL.md + L2 Router + L3 Critic on Blind Group B (4-way parallel!)
# ---------------------------------------------------------------------------
AGENT_OUT="${VAULT}/runs/tier4_prism_skill_agent_eval_v1"
log "LAUNCH Wave C2: 4-way parallel Claude Code agent eval (eg5, hif2a, shp2, tnks2 x 4 arms = 16 runs)"
AGENT_PIDS=()
for tgt in eg5 hif2a shp2 tnks2; do
  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_OUT}" \
    --group-b-dir "${VAULT}/runs/tier3_docked_feedback_v1/groupB" \
    --rbfe-dir "${VAULT}/runs/tier3_rbfe_minpert_v3" \
    --out-root "${AGENT_OUT}" \
    --targets "${tgt}" \
    --arms A0_gen0_base A1_proxy_only_rsi A2_prism_early_gen2 A3_prism_mature_gen6 \
    --md-budget 6 --rbfe-budget 2 \
    --effort medium --max-turns 28 --timeout-s 900 --skip-delivered \
    > "${LOG_DIR}/wave_c2_agent_${tgt}.log" 2>&1 &
  AGENT_PIDS+=($!)
done

for apid in "${AGENT_PIDS[@]}"; do
  wait "${apid}" || log "WARN: agent eval pid=${apid} exited non-zero"
done

"${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
  --rsi-out-dir "${RSI_OUT}" \
  --group-b-dir "${VAULT}/runs/tier3_docked_feedback_v1/groupB" \
  --rbfe-dir "${VAULT}/runs/tier3_rbfe_minpert_v3" \
  --out-root "${AGENT_OUT}" \
  --targets eg5 hif2a shp2 tnks2 \
  --arms A0_gen0_base A1_proxy_only_rsi A2_prism_early_gen2 A3_prism_mature_gen6 \
  --skip-delivered \
  > "${LOG_DIR}/wave_c2_agent_aggregate.log" 2>&1 || true

log "=== ALL PRISM-EMPOWERED RSI WAVES COMPLETE ==="
