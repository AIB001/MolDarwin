# Cross-task execution memory

The lead can learn a local preparation procedure from earlier task outcomes. Each pillar owns the meaning and implementation of its tools. MolDarwin learns which sequence to invoke, under which input conditions, and which additional delivery checks have independent support. The [review policy](PILLAR_REVIEW_MEMORY.md) remains a separate stream in the same offline bank.

| Component | Responsibility |
| --- | --- |
| `md-rsi execution` | Pair outcomes, mine reusable sequences, validate against the incumbent, retain counterexamples and reverse regressions |
| `md-rsi decision` | Learn the expected quality change of competing actions, evaluate a frozen shadow and monitor admitted decisions |
| `md-rsi tool` | Infer a declarative table transformation from verified examples and admit it on separate inputs |
| `md-harness init --transfer-bank` | Freeze admitted rules in the scoped installation and render a workspace-local `execution-recipes/SKILL.md` for leads with dispatch access |
| `md-subagent run --spec` and `batch --spec` | Select a rule before launching a script, bind steps to local tools, run them in order and keep the original final command |
| `md-subagent sequence` | Recheck each local stage and route subsequent work using intermediate evidence and the pinned policy |
| `md-subagent tool` | Apply an admitted transformation to a new local table and emit a feedback receipt |
| `md-verifier verify-execution` | Recompute file evidence, compare the executed sequence with the installed rule and enforce delivery requirements |

## Runtime contract

For `md-subagent run --spec tasks.json`, declare each task's role, host and command in the spec. For a spec-only run, `--source-workspace`, `--env`, `--timeout` and GPU lease options supply shared defaults. Task fields take precedence, including `timeout_s` or `timeout`, and task environment keys override matching shared keys. When combining a spec with extra commands, those flags apply only to the extra commands. For `batch --spec`, set them in each task. Nonempty custom environment settings normally select a separate worker. See [dispatch rules](MOLDARWIN_ARCHITECTURE_DESIGN.md#34-local-dispatch-and-verification).

The execution revision includes dispatcher and verification code. A software update can invalidate replay of older workflow traces under the current revision. Preserve the original version and evidence when reproducing a historical verification. Do not relabel a historical trace as current.

A script task opts in with a `workflow` field. The following fragment belongs inside a task in an external workspace. The tool names illustrate an existing local table export interface. The caller supplies the actual local executables.

```json
{
  "role": "molcat",
  "host": "script",
  "command": ["export-table"],
  "workflow": {
    "task_id": "unique-stable-task-id",
    "interface": "table-export-v1",
    "traits": ["unordered"],
    "require": ["structured", "artifact"],
    "outputs": ["export.json"],
    "tools": {
      "normalize": ["normalize-rows"],
      "index": ["index-rows"]
    }
  }
}
```

- Use generic, versioned interface names. Change the version when tool semantics, inputs or the final command contract change. Use only traits known before execution. Keep IDs, target names and outcomes out of the symbol vocabulary.
- Omitting `steps` selects the installed recipe automatically. Unmatched tasks run their original command. An explicit ordered `steps` list records a demonstrated alternative. An explicit empty list selects the original command alone. Installed verification requirements still apply.
- A selected sequence consists of up to four distinct tool names. Bind each step to a local argument list or an admitted table tool. No shell strings, prompts, commands or file paths are learned. Each step shares the isolated task directory and original time limit. A missing binding fails before launch. A failed step prevents all remaining steps and the final command.
- Each owner can retain several contexts per interface. A strict specialization wins and inherits existing checks. Incomparable choices with different effects stop dispatch. Identical specializations can be folded into a verified fallback. A job without `workflow` follows the existing runner path.

Declare the task's delivery contract before choosing a route. `workflow.require` accepts
`structured`, `artifact` and `checksum`. Use `workflow.outputs` to require specific
workspace-relative filenames in the declared artifacts. A log cannot substitute for
a missing file. These checks apply to explicit choices, unmatched tasks and automatic
plans. Learned checks can only add requirements.

For an owner report, set `workflow.native_report` to one filename from `outputs`.
MolDarwin asks the installed owner's existing reviewer to check it at dispatch and
again on replay. Missing providers, malformed reports and mandatory findings block
delivery. Optional findings remain advisory. A sequence may instead use the stage's
numeric `native_report` index. Choose one form per stage.

The bounded receipt points to the full trace. The `execution` field binds the decision to the task and run digests, input traits, command and tool configuration digest, ordered steps, policy ID, runtime revision, process outcome, file evidence and duration. The local trace may contain sensitive command output. Keep it outside the bank and distribution artifacts.

## Outcome-scored decisions

Use a separate versioned route for actions whose relative quality is uncertain.
The caller owns the default path, the available scripts and the cost scale.
The following fragment belongs to a nonterminal sequence stage. Each named
destination must exist in the graph. It may request another observation before
final delivery.

```json
{
  "fallback": "accept",
  "observe": ["verified-checksum"],
  "decision": {
    "interface": "route-review-v1",
    "choices": ["compare", "review"],
    "requires": {"review": ["verified-checksum"]},
    "adaptive": {
      "objective": "accuracy-v1",
      "features": ["coverage", "novelty"],
      "costs": {"compare": 0.02, "review": 0.10}
    }
  }
}
```

For ordinary scripts the checked pre-decision JSON may include
`"signals": {"coverage": 0.6, "novelty": 0.2}`. Only declared normalized
measurements enter the model. Use inputs observable before the decision.
Never supply a grade, identity or future outcome as a feature. Integrity checks
bind the script output to the trace. The evaluator must establish its meaning.
For aligned higher-is-better rankings, optionally set
`"ranking": ["accept", "compare"]` inside `adaptive` and supply
`"predictions": {"accept": [3,2,0], "compare": [1,4,0]}` from the script.
The first ranking is the default. The dispatcher derives normalized margins,
top-choice agreement and the default score gaps. It does not read labels.

If a stage has a native report, use the owner's signals below. Native vetoes
stop execution first. The dispatcher checks the original report digest and
ignores script-supplied signals for these decisions. Native stages cannot add
script rankings.

| Owner | Native measurements |
| --- | --- |
| MolOrigin | `source_fraction`, `repeat_fraction` and `context_coverage` where reported |
| MolCat | `full_coverage`, `fallback_fraction`, `deferred_fraction` |
| PRISM | `convergence_coverage`, `estimator_coverage` measure reporting completeness |

MolOrigin computes `context_coverage` from the share of audited records with an identified assay context. A missing count or contradictory labels leave the feature absent. A reported zero is valid. Declare the feature in `adaptive.features` to use it. Automatic routing keeps the caller's fallback if any requested feature is absent. Revalidate affected policies and recipes after changes to the native providers or the execution revision.

Declare `decision_budget` at sequence level in [0, 1]. The default is 1.
Action costs are incremental, in the same units as quality, and default to
zero. The dispatcher deducts them across successive decisions. Keep the wall
clock deadline and resource limits separate. An explicit `select` must also
respect the remaining budget and prerequisites. Use separate interfaces for
legacy execution recipes and outcome-scored policies. Version the interface
when behavior changes even if filenames or action names stay the same.

### Learning from independent outcomes

Keep the transfer bank, panel files and grader outside installed workspaces.
One panel compares runs that differ only in the selection at one decision.
Run the automatic path once. Run the default explicitly if it was not selected,
then run any additional measured alternatives explicitly. Use fresh run IDs,
the same pinned workspace, the same inputs and no shared checkpoint. For
multi-step runs select the matching record from `decisions`. A panel file is
a JSON array. The following Python sketch shows a single entry using existing
records and independently assigned scores.

```python
panel = {
    "verified": True,
    "group": independent_group_id,
    "split": "dev",
    "baseline": {"execution": fallback_record, "quality": baseline_score},
    "alternatives": [{"execution": other_record, "quality": other_score}],
}
```

The trusted evaluator supplies higher-is-better quality in [0, 1]. A score
of zero is a valid observation. Failed, vetoed, repaired or mismatched deliveries
are ineligible. A digest detects changes and does not authenticate a reviewer.
Use stable task IDs and keep correlated examples in one independent group.
Freeze the split before grading. Never train on validation or blind outcomes.

```sh
md-rsi decision propose --bank "$BANK" --owner "$OWNER" --panels "$DEV" --json
md-harness init --host codex --profile lead-e2e --transfer-bank "$BANK" --target "$SHADOW_WORKSPACE"
md-rsi decision validate --bank "$BANK" --owner "$OWNER" --id "$PROPOSAL" --panels "$VALIDATION" --json
md-harness init --host codex --profile lead-e2e --transfer-bank "$BANK" --target "$NEXT_WORKSPACE"
md-rsi decision feedback --bank "$BANK" --owner "$OWNER" --panels "$FEEDBACK" --json
md-rsi decision history --bank "$BANK" --owner "$OWNER" --json
md-rsi decision rollback --bank "$BANK" --owner "$OWNER" --id "$ADMISSION" --json
```

1. Development and later feedback supply group-balanced relative gains.
   A shallow partition pools small regions toward the action average. A region
   needs at least three independent groups. A live policy can choose only a
   supported action with a positive estimated gain after cost. Missing features,
   distant observations and ambiguous support fall back. The trace records
   eligible actions, remaining budget, local support, mean default loss and
   estimated gains. Default loss is descriptive, not a calibrated probability.
2. A proposal is frozen as a shadow. Its `adaptive.trial` records a recommendation
   without executing it. Collect a predeclared validation batch with fresh groups
   under that snapshot. Include the actual shadow action whenever it differs.
   Each proposal consumes one validation batch. The group-mean improvement must
   be positive, with a two-sided sign test at 0.05 against the incumbent and
   separately for each proposed action against the default. A single regression
   does not automatically reject a prediction policy. `defer` and `reject` both
   leave the incumbent unchanged. Additional development panels under a pending
   shadow accumulate for the next fit. Roll back the pending proposal ID to
   withdraw only the shadow.
3. Fresh `feedback` panels compare actual automatic decisions to the default.
   A negative cumulative group mean with at least three losing groups and
   more losses than wins retires the policy for future installs. Use the
   admission event ID for manual rollback. Both restore the fixed fallback.
4. For a new objective, use `md-rsi decision transfer --bank "$BANK" --owner "$OWNER" --id "$ADMISSION" --objective new-v1 --json`.
   Only the aggregate model crosses to an otherwise compatible contract.
   It starts in shadow and must pass independent destination validation.
   Revoking the source invalidates its unvalidated copies. Previously installed
   workspaces retain their snapshots.

## Offline ingestion for deterministic recipes

Use independently judged, frozen evidence. Put existing `md-episode/1` records in a JSON object with an `episodes` array. Each episode needs `verified: true`, a `split` of `dev`, `validation` or `feedback`, and a `trace_path` inside the export directory. A trusted reviewer supplies `passed` independently of the process exit status and the proposed verifier. The loader groups records by stable task ID. For development and validation the automatic run is the incumbent, and the explicitly demonstrated run is the alternative. Feedback compares an explicit parent procedure with the automatically deployed procedure under the same installation.

Alternatively, supply a JSON array of pairs. Each pair contains `split`, `verified`, `baseline` and `candidate`. Each side contains the original `execution` object and an independent boolean `passed`. Both formats require matching task, interface, traits, invocation digest and incumbent. The same role cannot reuse a task or run across batches. A digest detects changes but cannot authenticate the reviewer. Older traces without these fields cannot establish a causal comparison.

```sh
md-rsi execution propose --owner "$OWNER" --bank "$BANK" --episodes "$DEV" --json
md-rsi execution validate --owner "$OWNER" --bank "$BANK" --id "$PROPOSAL" --episodes "$HELD" --json
md-rsi execution history --owner "$OWNER" --bank "$BANK" --json
```

Development evidence accumulates across calls. The miner considers observed step sequences and contexts of up to two input traits. It needs at least three distinct gains without a loss, or consistent time savings on successful pairs. It favors more support, more distinct winning contexts, then narrower conditions and shorter procedures. `accumulate` records evidence only. A `propose` result freezes one candidate and its parent. An optional `--max-cost-ratio` on proposal fixes a ceiling on total elapsed time relative to the incumbent.

When two successful contexts share a stable trait, the learner can propose that
trait for a new combination. The shared scope must match the intersection of the
winning contexts in both development and fresh validation. A single successful
context cannot validate a generalized proposal. Unrelated cases cannot justify
an unconditional action. Only compatible development evidence can be reused.
Rejected, deferred and successful validation labels stay out of the learning pool.

Validation consumes fresh pairs once. A loss, false block, false acceptance of a candidate output or budget regression rejects the change. Admission requires a two-sided exact paired p-value at most 0.05 for task wins without losses or consistently faster execution with every task passing on both sides. Blocking an invalid delivery never counts as a task win. No validation cases enter the training pool.

## Additive verifier changes

Existing native vetoes remain in force. Workflow jobs always reject explicit failure, missing or empty declared files, paths outside the task workspace and incorrect declared checksums. The miner can add one requirement per admission when it fixes recurring false passes without blocking valid outputs. The available requirements are explicit structured success, a nonempty file deliverable and verified declared SHA-256 values. A proposed requirement needs at least three independent corrections in development and six on fresh validation pairs, with zero false blocks. It cannot rewrite the scientific verifier or weaken earlier checks.

From the same installed workspace, use `md-verifier verify-execution TRACE --json` to recheck the trace and the files beside it. A changed file invalidates the receipt even when the original tool omitted a checksum.

## Feedback and installation

```sh
md-rsi execution feedback --owner "$OWNER" --bank "$BANK" --episodes "$FEEDBACK" --json
md-rsi execution rollback --owner "$OWNER" --bank "$BANK" --id "$ADMISSION" --json
```

A verified regression or a disagreement between the deployed delivery check and an independent outcome unwinds the affected admission and dependent descendants. The offending condition and sequence become a counterexample for future proposals. Manual rollback takes the current admission ID. Updates affect future installs. Pinned workspaces retain their original policy. Changed dispatcher or execution verifier code invalidates old approvals. Keep the previous journal for audit.

The compiler projects symbolic rules, support counts, version digests and admitted table programs. Generated skills stay inside the workspace. The runtime never opens the offline bank. Installation and transfer are opt-in. A software test demonstrates that a procedure can execute and be reversed. It does not measure real-world task gains.

## Tool synthesis

Use `md-rsi tool observe --owner "$OWNER" --bank "$BANK" --examples "$DEV" --json`
for recurring unmet transformations. It also accepts `--episodes`. Submit one or
more independent examples of the same typed input and output shape per call.
Observation checks existing tools and supported adaptations first. It intersects
the remaining legal operations across calls. Three distinct unmet tasks and
an unambiguous shortest derivation can produce a proposal. Identity examples
constrain the search without adding support. Conflicting examples, reused rows,
constant columns and retired programs cannot justify a new admission.
Validate the returned proposal ID on fresh examples. Do not submit the same
demonstrations again through the one-batch `propose` alternative below.

Supply verified examples from one owner and one transformation. Each item has a stable `task_id`, `verified: true`, `split`, and two JSON tables named `input` and `output`. Alternatively use `--episodes` with successful verified episodes whose traces declare exactly one artifact each of kinds `table_input` and `table_output`. Keep the original workspace alongside each trace. The importer checks the artifact bytes against the original execution record.

```sh
md-rsi tool propose --owner "$OWNER" --bank "$BANK" --examples "$DEV" --json
md-rsi tool validate --owner "$OWNER" --bank "$BANK" --id "$PROPOSAL" --examples "$HELD" --json
md-rsi tool history --owner "$OWNER" --bank "$BANK" --json
```

Use at least three distinct tasks in each split. A proposal infers the shortest unique derivation of each output column from a source column. Supported operations are projection, renaming, trimming, case conversion and integer parsing. Input and output row counts must match. Ambiguous derivations, constant columns and mixed schemas are rejected. Validation compares every row and type exactly. Only field identifiers and operations enter a released tool. Use generic field names without private values. No code or external binaries are generated.

The `tool` field names the immutable program. In an installed workspace, `md-subagent tool OWNER NAME INPUT --json` returns `rows` and a `receipt`. A workflow can bind that name under `tools` to `{"input":"rows.json","output":"clean.json"}` or `{"input":0,"output":"clean.json"}`. The former reads a file relative to the launcher workspace. The latter reads the first verified artifact of the previous stage. The interpreter accepts files up to 4 MiB and writes a new file inside the isolated task directory. Use the actual tool ID in the step list. Learning when to call the tool requires separate execution evidence.

Use `md-rsi tool feedback --owner "$OWNER" --bank "$BANK" --id "$NAME" --examples "$FEEDBACK" --json` with a fresh adjudicated input, expected output and the original receipt. A mismatch retires the tool. Manual rollback accepts an admission event ID. Future snapshots omit the program and preparation rules that directly call it. A previously installed workspace remains pinned.

## Reuse on unfamiliar tables

For an optional preparation, specify the target columns in the script workflow.

```json
{
  "task_id": "catalog-import-01",
  "interface": "catalog-v1",
  "require": ["structured", "artifact"],
  "outputs": ["catalog.json"],
  "prepare_table": {
    "input": 0,
    "fields": ["code", "name"],
    "aliases": {"code": ["item_number"]}
  }
}
```

Use a verified upstream index or a workspace-relative input filename. The
command can read the original rows from `MD_TABLE_INPUT`. When a unique
preparation is available, `MD_PREPARED_TABLE` points to a candidate table.
The original command still runs and owns final delivery. Missing or ambiguous
bindings leave the original command in control. Invalid paths and damaged
evidence fail the task.

The adapter prefers an exact admitted mapping. It can recognize names used by
other admitted programs for the same owner and output columns, case and separator
variants, and caller-supplied aliases. At least one admitted program must support
the entire operation combination. Restrict candidates with `prepare_table.tools`,
a list of tool IDs, when column names alone do not identify an interface.
The temporary mapping never enters the shared bank. The verifier replays it
from a private copy of the input alongside the run. Keep these records private.

## Multi-stage transfer

Use `md-subagent sequence --spec PLAN --runs-dir DIR --json` with a JSON object containing `start` and a `stages` map. Each stage supplies a local script `task` with a unique workflow task ID. Mark a final stage `"terminal": true`. Other stages have an ordered list of `transitions` with `when` and `next`, a `fallback`, or both. Only observations listed in `observe` can travel forward. The next task receives these as workflow traits and sees the verified file paths and traits through `MD_SEQUENCE_ARTIFACTS` and `MD_SEQUENCE_TRAITS`.

- A general stage emits a JSON success object with optional `traits` and `artifacts`. If the stage declares `native_report` as an artifact index, the owner alone supplies observations. Required findings stop the sequence. Approved matches supply `needs_review` and their native keys. A clear review supplies `review_clear`. Script claims cannot override this result.
- Set the top-level `require` to enforce the same minimum checks on every terminal path. An empty terminal artifact list fails by default. Declare `require: []` explicitly for a status-only endpoint. A plain status without an artifact list still works when files were never requested.
- Fixed transitions take precedence. Each routing stage may have its own `decision`, for example `{"interface":"route-export-v1","choices":["format"],"requires":{"format":["verified-table-ready"]}}`. An explicit `select` names a demonstrated choice. Missing prerequisites preserve the general fallback during automatic dispatch, without crediting a skipped rule. An explicit inapplicable choice fails.
- Include desired signals in `observe`. Only independently checked facts supply `verified-structured`, `verified-artifact`, `verified-checksum` and the table signals `verified-table-ready`, `verified-table-exact`, `verified-table-adapted` or `verified-table-fallback`. Scripts cannot assert these reserved observations.
- Save the sequence result as the episode trace. Each record in `decisions` uses the decision stage's task ID. Single-decision runs retain `execution`. Only vary one choice per pair. The comparison binds the earlier branches and their evidence, all other explicit choices and the installed snapshot. Judge the final delivery independently. The terminal step enforces the union of all selected rules' checks.
- An optional terminal `on_missing` names one alternate terminal of the same owner with the same explicit artifact contract. It reuses verified inputs under the original deadline after a successful process produces no delivery. It cannot chain, retry native reports or bypass a learned preparation rule. Repaired sequences are excluded from policy training.
- The default budget is eight stages and 600 seconds. Use `max_stages` up to 32 and a positive `timeout_s`. Repeated stages stop the run. An optional `checkpoint` symbol saves the verified prefix in the runs directory. Reusing that checkpoint verifies each trace and artifact under the same plan, workspace, snapshot and original deadline before resuming. The runner never resumes a partially executed script.
