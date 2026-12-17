# Install MolDarwin

### 1. Install and start a project

Install and sign in to [Codex CLI](https://developers.openai.com/codex/cli/) or [Claude Code](https://code.claude.com/docs/en/quickstart) separately. Use Python 3.11+ for all four packages. From the checkout on Linux, macOS or WSL, run the following commands.

```bash
python3.12 -m venv ~/.venvs/moldarwin
source ~/.venvs/moldarwin/bin/activate
python -m pip install ./moldarwin ./molorigin ./molcat ./prism
export MOLCAT_ASSET_ROOT="$PWD/molcat/vendor"

moldarwin init ~/MolDarwin-projects/workspace
cd ~/MolDarwin-projects/workspace
moldarwin doctor
moldarwin capabilities
moldarwin start
```

Use a project directory outside the source checkout. The default `lead-e2e` profile installs both hosts. With no directory argument, `init` and `start` use the current directory. For later sessions, activate the environment, enter the project and run `moldarwin start`. The launcher prefers Codex when both CLIs are installed. Use `moldarwin start --host claude` or `moldarwin start --host codex` to choose one explicitly. Pass host options after `--`.

Inspect project files before granting trust. In Codex, review the project and approve the two `md-guard` commands in [`/hooks`](https://developers.openai.com/codex/hooks/). Codex tracks project trust and hook approval separately. Keep the environment active so both hosts can find `md-guard`. Installation leaves your host authentication and trust settings alone.

### 2. Check host discovery

```bash
# Check both installed CLIs or just the one you use
moldarwin doctor --live
moldarwin doctor --live --host claude --json
moldarwin doctor --live --host codex --json
```

The ordinary doctor verifies the installation on disk. The live check queries local host binaries against isolated copies of the installed declarations. It omits credentials, unrelated project settings and custom hook commands. It checks the Lead entry, skills, agent definitions and hooks without starting a model turn, running a scientific job or approving hooks. Use `--host` if only one CLI is installed. A missing CLI or an absent declaration fails the selected probe. A Codex result of `requires_trust` describes the isolated copy. Review the real project's trust in Codex. A successful load leaves hook execution and real model delegation unverified.

| Project surface | Codex | Claude Code |
| --- | --- | --- |
| Lead instructions | `AGENTS.md` and an existing `AGENTS.override.md` | `.claude/CLAUDE.md` imports `@../AGENTS.md` |
| Skills | `.agents/skills/` | `.claude/skills/` |
| Native specialists | `.codex/agents/*.toml` | `.claude/agents/*.md` with skill bindings |
| PreToolUse and Stop | `.codex/hooks.json` | `.claude/settings.json` |

The default profile installs five Lead skills and four specialist skills shared by MolOrigin, MolCat and PRISM. The CLI also keeps Markdown definitions under `.agents/agents/` for `md-subagent` and the legacy Codex wrapper manifest under `.md_harness/`. `moldarwin capabilities` queries the three engines separately. Optional engines, models and simulation tools require their own dependencies.

### 3. Update or customize a workspace

Run `moldarwin init --host both` in an existing project after upgrading. Repeat any custom `--profile`, `--pack`, executor and transfer options you need. Selecting a single host replaces the active host set and removes obsolete managed files. Use `--host both` to keep both hosts.

Keep project instructions outside the marked MolDarwin section. Initialization preserves root `CLAUDE.md`, merges project hook groups, and backs up edits to managed files under `.md_harness/backups/`. Invalid settings or conflicting user-owned skill or agent files stop installation before the workspace is updated.

```bash
moldarwin init ~/MolDarwin-projects/optimization \
    --host codex --profile lead-smdd --pack pack-lead-optimization
md-harness init --host antigravity --profile lead-e2e --target ~/MolDarwin-projects/agy
```


## Specialist environments

Set MOLCAT_ASSET_ROOT to the absolute path of the vendor directory before changing to a workspace. Configure external engines, optional Python dependencies and model weights separately. Use the same environment for all four packages to keep the contract snapshots aligned. Run the following from the source directory to verify the installation.

```bash
python scripts/sync_pillar_contracts.py --check
md-harness capabilities --check-tools --json
```

See the [native interface guide](README.md) for optional MCP support and the [PRISM guide](prism/README.md) for simulation prerequisites.
