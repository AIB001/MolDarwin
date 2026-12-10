# SMDD-Bench Thin Adapter

This adapter lives intentionally **outside** `src/md_harness/` core so that zero SMDD-specific file paths, oracle command names (`smdd-admet`, `smdd-boltz`), or benchmark prompt formats ever leak into the general-purpose MolDarwin harness.

## Modules

- **`parse_brief.py`**: Pure-stdlib parser for public SMDD task descriptions (`001` 2D pharmacophore, `002` 3D pocket pharmacophore, `003` scaffold hopping, `004` lead optimization, `005` fragment-to-lead assembly). Emits:
  - Task metadata (`task_family`, `deliverable`, `inputs`, `geometry`)
  - Generic `scorecard_rules` (`{"optimize": [...], "hold": [...], "hard": [...]}`) compatible with `md-chem scorecard`
- **`setup_task.py`**: Initializes an SMDD sandbox workspace by:
  1. Installing the `lead-smdd` profile via `md-harness init --host codex --profile lead-smdd` (zero subagent/orchestration/RSI skills)
  2. Writing parsed `.md_harness/smdd_task_spec.json` and `.md_harness/scorecard_rules.json`
  3. Generating the concise 6-line invariant briefing (`.md_harness/smdd_briefing.txt`)
  4. Generating the `md-oracle-proxy` deduplication launch config (`.md_harness/oracle_proxy.json`)
- **`run_smdd_vnext.py`**: Isolated Docker SMDD-Bench runner & container entrypoint supporting 3 arms (`bare_codex`, `md_vnext_tools_only`, `md_vnext_lead_smdd`) across all 5 families (`001`–`005`) with `--network none` + TLS model relay, pooled GPU leasing (`smdd_gpu_pool`), official `smdd-evals:msa` grading, post-grade Boltz heavy-file pruning, and `md-episode/1` output for `md-rsi check-ratchet`.

## Example Usage

```bash
PYTHONPATH=/path/to/moldarwin:/path/to/moldarwin/src \
  python -m adapters.smdd.setup_task \
  --target /workspace \
  --brief /tmp/task_description.txt \
  --host codex \
  --codex-home /tmp/codex_home \
  --json
```
