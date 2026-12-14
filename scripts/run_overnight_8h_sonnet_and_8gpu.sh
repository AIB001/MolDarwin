#!/usr/bin/env bash
# MolDarwin Overnight 8-Hour Master Suite (8x RTX PRO 6000 Saturation + Parallel claude-sonnet-5)
#
# Runs concurrently alongside the active claude-opus-5 v3 queue without contention:
#
#   PART 1 — 8x RTX PRO 6000 Production Physics (0.50 ns/window x 21-window RBFE + SHP2 Sonnet-5)
#     * GPU 0: shp2   (0.50 ns/win x 21 win x 3 edges, --parallel-legs) -> tests allosteric closure convergence
#     * GPU 1: tnks2  (0.50 ns/win x 21 win x 3 edges, --parallel-legs) -> tests 2x sampling sign stability
#     * GPU 2: hif2a  (0.50 ns/win x 21 win x 3 edges, --parallel-legs) -> buried cavity closure convergence
#     * GPU 3: eg5    (0.50 ns/win x 21 win x 3 edges, --parallel-legs) -> induced-fit motor convergence
#     * GPU 4: syk    (0.50 ns/win x 21 win x 3 edges, --parallel-legs) -> blind kinase 2x sampling
#     * GPU 5: cdk8   (0.50 ns/win x 21 win x 3 edges, --parallel-legs) -> blind kinase 2x sampling
#     * GPU 6: ptp1b  (0.50 ns/win x 21 win x 3 edges, --parallel-legs) -> charged phosphatase 2x sampling
#     * GPU 7: waits for active Opus-5 SHP2 Showcase v2 to finish, then runs:
#              (a) Tier-5 Flagship SHP2 Showcase v2 on claude-sonnet-5 (stream-json + PRISM-RSI Gen6)
#              (b) tyk2 (0.50 ns/win x 21 win x 3 edges, --parallel-legs)
#
#   PART 2 — Cross-Model Generalization Suite on claude-sonnet-5 (104 real agent runs, concurrency<=2)
#     * Track S1: Exp 2A v3 on claude-sonnet-5 (8 neutral-path scenarios x 3 arms = 24 runs, ~12 min)
#     * Track S2: Wave C2 v3 on claude-sonnet-5 (6 blind families x 4 arms x 2 seeds = 48 runs, ~2.5 h)
#     * Track S3: Tier-1 ChEMBL DMTA on claude-sonnet-5 (8 blind targets x 4 arms = 32 runs, ~1.5 h)
#     * Track S4: Automatic 1-pass retry sweep on any non-delivered Opus-5 / Sonnet-5 Wave C2 cell
#
#   FINAL: Code-verified master aggregation -> /data3/zx/mol-lab-vault/runs/nmi_master_summary_v4_overnight
#
# Usage (detached on 8xpro6000):
#   setsid nohup bash /data3/zx/mol-lab-vnext/scripts/run_overnight_8h_sonnet_and_8gpu.sh \
#     > /data3/zx/mol-lab-vault/runs/overnight_8h_queue/master.log 2>&1 < /dev/null &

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

QROOT="${VAULT}/runs/overnight_8h_queue"
LOG_DIR="${QROOT}/logs"
STATUS_FILE="${QROOT}/STATUS.txt"
mkdir -p "${LOG_DIR}"

RSI_V2="${VAULT}/runs/tier4_prism_empowered_rsi_v2"
GB_DIR="${VAULT}/runs/tier3_docked_feedback_v1/groupB"
RBFE_V3="${VAULT}/runs/tier3_rbfe_minpert_v3"
RBFE_PROD="${VAULT}/runs/tier3_rbfe_prod05ns_v4"

SONNET_MODEL="claude-sonnet-5"
E2A_S5="${VAULT}/runs/tier5_unprompted_decision_trap_v3_sonnet5"
C2_S5_0="${VAULT}/runs/tier4_prism_skill_agent_eval_v3_sonnet5"
C2_S5_1="${VAULT}/runs/tier4_prism_skill_agent_eval_v3_sonnet5_s1"
T1_S5="${VAULT}/runs/tier1_chembl_blind8_sonnet5_cal45"
SHP2_S5="${VAULT}/runs/tier5_shp2_showcase_v2_sonnet5"

log_status() {
  local msg="[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"
  echo "${msg}" | tee -a "${STATUS_FILE}"
}

run_rbfe_gpu() {
  local gpu="$1"
  local target="$2"
  local out_dir="${RBFE_PROD}/${target}"
  local log_f="${LOG_DIR}/gpu${gpu}_rbfe05_${target}.log"
  if [ -f "${out_dir}/tier3_rbfe_cycle_report.json" ]; then
    log_status "GPU ${gpu}: SKIP_DONE ${target} 0.50ns RBFE"
    return 0
  fi
  log_status "GPU ${gpu}: START ${target} 0.50ns x 21-window RBFE (--parallel-legs --omp-threads 4)"
  "${PY}" "${MOL_LAB}/benchmarks/tier3-physics-fep/run_tier3_rbfe_fep.py" \
    --target "${target}" \
    --out-dir "${out_dir}" \
    --gpu "${gpu}" \
    --window-ns 0.50 \
    --n-windows 21 \
    --omp-threads 4 \
    --parallel-legs \
    > "${log_f}" 2>&1 || log_status "GPU ${gpu}: WARN ${target} exited non-zero (check ${log_f})"
  log_status "GPU ${gpu}: FINISHED ${target} 0.50ns RBFE"
}

log_status "START MolDarwin Overnight 8-Hour Master Suite (PID=$$)"

# ===========================================================================
# PART 1: Launch dedicated production RBFE physics on GPUs 0..6 immediately
#         and chain GPU 7 right after active Opus-5 SHP2 Showcase v2 finishes
# ===========================================================================
( run_rbfe_gpu 0 shp2  ) & PG0=$!
( run_rbfe_gpu 1 tnks2 ) & PG1=$!
( run_rbfe_gpu 2 hif2a ) & PG2=$!
( run_rbfe_gpu 3 eg5   ) & PG3=$!
( run_rbfe_gpu 4 syk   ) & PG4=$!
( run_rbfe_gpu 5 cdk8  ) & PG5=$!
( run_rbfe_gpu 6 ptp1b ) & PG6=$!

(
  # Wait cleanly for any active Opus-5 SHP2 v2 process on GPU 7 to complete
  while pgrep -f "tier5_shp2_showcase_v2 " >/dev/null 2>&1; do
    sleep 30
  done
  log_status "GPU 7: Opus-5 SHP2 v2 finished -> starting Sonnet-5 SHP2 Showcase v2"
  if [ ! -f "${SHP2_S5}/tier5_shp2_showcase_summary.json" ]; then
    "${PY}" "${MOL_LAB}/benchmarks/tier5-e2e-discovery/run_tier5_shp2_e2e_showcase.py" \
      --out-dir "${SHP2_S5}" \
      --sandbox-root /data3/zx/mol-lab-sandboxes/campaigns_sonnet5 \
      --rsi-out-dir "${RSI_V2}" \
      --gpu 7 --model "${SONNET_MODEL}" --effort high --max-turns 95 --timeout-s 7200 \
      > "${LOG_DIR}/gpu7_shp2_v2_sonnet5.log" 2>&1 || log_status "GPU 7: WARN Sonnet-5 SHP2 v2 returned non-zero"
  fi
  log_status "GPU 7: DONE Sonnet-5 SHP2 Showcase v2 -> starting tyk2 0.50ns RBFE"
  run_rbfe_gpu 7 tyk2
) & PG7=$!

log_status "GPU WORKERS LIVE: G0(shp2)=$PG0 G1(tnks2)=$PG1 G2(hif2a)=$PG2 G3(eg5)=$PG3 G4(syk)=$PG4 G5(cdk8)=$PG5 G6(ptp1b)=$PG6 G7(shp2_s5->tyk2)=$PG7"

# ===========================================================================
# PART 2: Cross-Model Generalization Suite on claude-sonnet-5 (strictly <=2 API workers)
# ===========================================================================
(
  # Track S1: Exp 2A v3 on claude-sonnet-5 (8 neutral-path scenarios x 3 arms = 24 runs)
  log_status "SONNET-5 S1: Launching Exp 2A v3 (8 neutral-path scenarios x 3 arms)"
  "${PY}" "${MOL_LAB}/benchmarks/tier5-e2e-discovery/run_unprompted_decision_trap_benchmark.py" \
    --out-root "${E2A_S5}" --sandbox-root /data3/zx/mol-lab-sandboxes/synthesis_review_s5_v3 \
    --scenarios DECISION_01 DECISION_02 DECISION_03 DECISION_04 \
    --model "${SONNET_MODEL}" --effort medium --max-turns 20 --timeout-s 480 --skip-delivered \
    > "${LOG_DIR}/s5_e2a_w1_01_04.log" 2>&1 &
  S1A=$!

  "${PY}" "${MOL_LAB}/benchmarks/tier5-e2e-discovery/run_unprompted_decision_trap_benchmark.py" \
    --out-root "${E2A_S5}" --sandbox-root /data3/zx/mol-lab-sandboxes/synthesis_review_s5_v3 \
    --scenarios DECISION_05 DECISION_06 DECISION_07 DECISION_08 \
    --model "${SONNET_MODEL}" --effort medium --max-turns 20 --timeout-s 480 --skip-delivered \
    > "${LOG_DIR}/s5_e2a_w2_05_08.log" 2>&1 &
  S1B=$!

  wait $S1A $S1B || true
  "${PY}" "${MOL_LAB}/benchmarks/tier5-e2e-discovery/run_unprompted_decision_trap_benchmark.py" \
    --out-root "${E2A_S5}" --sandbox-root /data3/zx/mol-lab-sandboxes/synthesis_review_s5_v3 \
    --scenarios DECISION_01 DECISION_02 DECISION_03 DECISION_04 DECISION_05 DECISION_06 DECISION_07 DECISION_08 \
    --model "${SONNET_MODEL}" --skip-delivered > "${LOG_DIR}/s5_e2a_aggregate.log" 2>&1 || true
  log_status "SONNET-5 S1 DONE (Exp 2A v3 8-scenario neutral-path)"

  # Track S2A: Wave C2 v3 Seed-0 on claude-sonnet-5 (6 blind families x 4 arms = 24 runs, 2 parallel workers)
  log_status "SONNET-5 S2A: Launching Wave C2 v3 Seed-0 (24 runs, 2 workers)"
  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_V2}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_V3}" \
    --out-root "${C2_S5_0}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_s5_v3 \
    --targets eg5 hif2a shp2 --seed-offset 0 \
    --model "${SONNET_MODEL}" --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 28 --timeout-s 720 --skip-delivered \
    > "${LOG_DIR}/s5_c2_s0_w1.log" 2>&1 &
  S2A1=$!

  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_V2}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_V3}" \
    --out-root "${C2_S5_0}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_s5_v3 \
    --targets tnks2 syk cdk8 --seed-offset 0 \
    --model "${SONNET_MODEL}" --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 28 --timeout-s 720 --skip-delivered \
    > "${LOG_DIR}/s5_c2_s0_w2.log" 2>&1 &
  S2A2=$!

  wait $S2A1 $S2A2 || true
  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_V2}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_V3}" \
    --out-root "${C2_S5_0}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_s5_v3 \
    --targets eg5 hif2a shp2 tnks2 syk cdk8 --seed-offset 0 \
    --model "${SONNET_MODEL}" --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 28 --timeout-s 720 --skip-delivered \
    > "${LOG_DIR}/s5_c2_s0_aggregate_and_retry.log" 2>&1 || true
  log_status "SONNET-5 S2A DONE (Wave C2 v3 Seed-0)"

  # Track S2B: Wave C2 v3 Seed-1 on claude-sonnet-5 (24 more runs -> 48 Sonnet-5 + 48 Opus-5 = 96 total!)
  log_status "SONNET-5 S2B: Launching Wave C2 v3 Seed-1 (24 runs, 2 workers)"
  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_V2}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_V3}" \
    --out-root "${C2_S5_1}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_s5_v3_s1 \
    --targets eg5 hif2a shp2 --seed-offset 1 \
    --model "${SONNET_MODEL}" --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 28 --timeout-s 720 --skip-delivered \
    > "${LOG_DIR}/s5_c2_s1_w1.log" 2>&1 &
  S2B1=$!

  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_V2}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_V3}" \
    --out-root "${C2_S5_1}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_s5_v3_s1 \
    --targets tnks2 syk cdk8 --seed-offset 1 \
    --model "${SONNET_MODEL}" --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 28 --timeout-s 720 --skip-delivered \
    > "${LOG_DIR}/s5_c2_s1_w2.log" 2>&1 &
  S2B2=$!

  wait $S2B1 $S2B2 || true
  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_V2}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_V3}" \
    --out-root "${C2_S5_1}" --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_s5_v3_s1 \
    --targets eg5 hif2a shp2 tnks2 syk cdk8 --seed-offset 1 \
    --model "${SONNET_MODEL}" --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 28 --timeout-s 720 --skip-delivered \
    > "${LOG_DIR}/s5_c2_s1_aggregate_and_retry.log" 2>&1 || true
  log_status "SONNET-5 S2B DONE (Wave C2 v3 Seed-1 -> 48 Sonnet-5 runs complete)"

  # Track S3: Tier-1 ChEMBL DMTA blind-8 on claude-sonnet-5 (8 blind targets x 4 arms = 32 runs)
  log_status "SONNET-5 S3: Launching Tier-1 ChEMBL DMTA blind-8 (32 runs, concurrency=2)"
  "${PY}" "${MOL_LAB}/benchmarks/tier1-epistemic-dmta/run_tier1_chembl_dmta.py" \
    --bench-dir "${VAULT}/datasets/chembl_dmta_v1" \
    --out-dir "${T1_S5}" \
    --split sealed_blind_holdout \
    --model "${SONNET_MODEL}" --effort high --budget 30 --max-turns 45 --timeout-s 900 --concurrency 2 \
    > "${LOG_DIR}/s5_tier1_blind8_cal45.log" 2>&1 || log_status "SONNET-5 S3: WARN non-zero exit"
  log_status "SONNET-5 S3 DONE (Tier-1 ChEMBL blind-8 on claude-sonnet-5)"

  # Track S4: Wait until Opus-5 Wave C2 workers exit, then 1-pass retry any undelivered Opus-5 C2 cell (e.g. syk/A2)
  while pgrep -f "tier4_prism_skill_agent_eval_v3" | grep -v "sonnet5" >/dev/null 2>&1; do
    sleep 60
  done
  log_status "CLEANUP: Sweeping any non-delivered Opus-5 Wave C2 v3 Seed-0 & Seed-1 cells"
  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_V2}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_V3}" \
    --out-root "${VAULT}/runs/tier4_prism_skill_agent_eval_v3" \
    --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_eval_v3 \
    --targets eg5 hif2a shp2 tnks2 syk cdk8 --seed-offset 0 \
    --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 32 --timeout-s 900 --skip-delivered \
    > "${LOG_DIR}/opus5_c2_s0_retry.log" 2>&1 || true
  "${PY}" "${MOL_LAB}/benchmarks/tier4-physics-rsi/run_prism_skill_agent_eval.py" \
    --rsi-out-dir "${RSI_V2}" --group-b-dir "${GB_DIR}" --rbfe-dir "${RBFE_V3}" \
    --out-root "${VAULT}/runs/tier4_prism_skill_agent_eval_v3_s1" \
    --sandbox-root /data3/zx/mol-lab-sandboxes/lead_campaign_eval_v3_s1 \
    --targets eg5 hif2a shp2 tnks2 syk cdk8 --seed-offset 1 \
    --md-budget 6 --rbfe-budget 2 --effort medium --max-turns 32 --timeout-s 900 --skip-delivered \
    > "${LOG_DIR}/opus5_c2_s1_retry.log" 2>&1 || true
  log_status "CLEANUP DONE (Opus-5 C2 retry pass)"
) & PSONNET=$!

log_status "SONNET-5 PIPELINE LIVE: PID=$PSONNET"

# Wait for all 8 GPU workers and Sonnet-5 pipeline
wait $PG0 $PG1 $PG2 $PG3 $PG4 $PG5 $PG6 $PG7 $PSONNET || true

# Final master code-verified aggregation across ALL Opus-5 + Sonnet-5 + 8-GPU 0.50ns RBFE runs
"${PY}" "${MOL_LAB}/benchmarks/aggregate_nmi_results.py" \
  --runs-root "${VAULT}/runs" \
  --bench-root "${MOL_LAB}/benchmarks" \
  --out-dir "${VAULT}/runs/nmi_master_summary_v4_overnight" \
  > "${LOG_DIR}/master_aggregate_v4.log" 2>&1 || true

log_status "ALL 8-HOUR OVERNIGHT TRACKS COMPLETE (nmi_master_summary_v4_overnight ready)"
