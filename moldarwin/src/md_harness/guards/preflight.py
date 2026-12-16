"""PreToolUse transparent preflight guard blocking ONLY objective silent defects.

Blocks strictly on:
  1. Empty or malformed molecule inputs (SMILES / SDF / MOL).
  2. Unhydrogenated or flat 2D (z-range < 1e-4) SDF passed to MD/FEP physics commands.
  3. Spend-without-authorization or exhausted budget on metered/spend actions.

Zero workflow nagging, zero method-choice prescriptions, zero benchmark hardcoding.
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FLAT_Z_TOLERANCE = 1e-4

REVERSIBILITY_CLASSES: tuple[str, ...] = ("R0", "R1", "R2", "R3", "R4")

_VALID_SMILES_RE = re.compile(r"^[A-Za-z0-9@+\-\[\]\(\)\\/#=%.:*~$]+$")
_HAS_ATOM_RE = re.compile(r"[A-Za-z]")

_MD_FEP_BINARIES: frozenset[str] = frozenset(
    {
        "gmx",
        "gmx_mpi",
        "gromacs",
        "openmm",
        "pmemd",
        "pmemd.cuda",
        "sander",
        "namd",
        "namd2",
        "namd3",
        "charmm",
        "antechamber",
        "acpype",
        "tleap",
        "parmchk2",
        "fep",
    }
)

_MD_FEP_SUBTOKENS: frozenset[str] = frozenset(
    {
        "md",
        "fep",
        "rbfe",
        "abfe",
        "mmpbsa",
        "pmf",
        "rest2",
        "equil",
        "equilibrate",
        "production",
        "cat-to-prism",
        "md_system",
        "run_md",
        "run_fep",
        "fep_run",
        "md_run",
    }
)

_OUTPUT_FLAGS: frozenset[str] = frozenset(
    {"-o", "--out", "--output", "--out-sdf", "--output-sdf", "-w", "--write"}
)

_MOLECULE_SMILES_KEYS: tuple[str, ...] = ("smiles", "ligand_smiles", "mol_smiles", "query_smiles")
_MOLECULE_SDF_KEYS: tuple[str, ...] = (
    "sdf",
    "sdf_path",
    "ligand_sdf",
    "mol_file",
    "mol_path",
    "ligand_path",
    "input_sdf",
)

_TRUE_ENV_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "y", "on"})

_R0_INSPECTION_BINARIES: frozenset[str] = frozenset(
    {
        "md-pocket",
        "md-complex",
        "md-sar",
        "md-chem",
        "md-ledger",
        "md-guard",
        "ls",
        "cat",
        "head",
        "tail",
        "wc",
        "grep",
        "rg",
        "pwd",
        "echo",
        "which",
        "whoami",
        "stat",
        "file",
        "du",
        "df",
        "jq",
    }
)

_R0_READ_ONLY_GIT_SUBCOMMANDS: frozenset[str] = frozenset(
    {"status", "diff", "log", "show", "rev-parse", "ls-files", "blame", "grep"}
)

_EXTERNAL_STRUCTURE_SERVER_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cgenff", ("cgenff", "paramchem")),
    ("ligpargen", ("ligpargen",)),
    ("swissparam", ("swissparam",)),
    (
        "alphafoldserver",
        ("alphafoldserver", "alphafoldserver.com", "alphafold server", "af3_server", "af3-server"),
    ),
)

_COPYLEFT_BINARIES: frozenset[str] = frozenset({"gnina", "openbabel", "obabel"})

_PURCHASE_TOKENS: frozenset[str] = frozenset(
    {"purchase", "procure", "procurement", "checkout", "buy", "order"}
)

_PACK_MUTATION_TOKENS: frozenset[str] = frozenset(
    {"mutate", "mutation", "add", "remove", "replace", "swap", "delete"}
)

HARNESS_SOURCE_REMEDIATION = (
    "Treat mounted CLI instruments as black-box contracts: run '<tool> --help' "
    "instead of reading /opt/md_harness source code."
)

_HARNESS_SOURCE_READERS: frozenset[str] = frozenset(
    {
        "cat",
        "sed",
        "head",
        "tail",
        "less",
        "more",
        "nl",
        "bat",
        "tac",
        "grep",
        "egrep",
        "fgrep",
        "rg",
        "ag",
        "ack",
        "awk",
        "gawk",
        "find",
        "ls",
        "tree",
        "stat",
        "wc",
        "strings",
        "diff",
        "file",
        "cd",
        "pushd",
        "python",
        "python3",
        "ipython",
        "perl",
        "ruby",
        "node",
        "jq",
    }
)

_HARNESS_MOUNT_RE = re.compile(r"(?<![A-Za-z0-9_.-])/opt/md_harness(?:/|\b|['\"])")
_HARNESS_INTERNALS_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])/opt/md_harness/(?:src|adapters|tests|profiles|packs|skills)(?:/|\b|['\"])"
)
_ENV_PATH_ASSIGN_RE = re.compile(
    r"\b(?:PYTHONPATH|PATH|MOLDARWIN_ROOT)=(?:'[^']*'|\"[^\"]*\"|\S+)"
)


@dataclass(frozen=True)
class SdfRecordStats:
    """Geometry and hydrogen statistics for one molecule record inside an SDF/MOL file."""

    index: int
    atom_count: int
    explicit_h_count: int
    x_range: float
    y_range: float
    z_range: float
    is_flat_2d: bool
    has_explicit_hydrogens: bool


@dataclass(frozen=True)
class SdfInspection:
    """Inspection result for an SDF/MOL text payload or file."""

    ok: bool
    record_count: int
    atom_count: int
    explicit_h_count: int
    z_range: float
    has_explicit_hydrogens: bool
    is_flat_2d: bool
    records: list[SdfRecordStats] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "record_count": self.record_count,
            "atom_count": self.atom_count,
            "explicit_h_count": self.explicit_h_count,
            "z_range": self.z_range,
            "has_explicit_hydrogens": self.has_explicit_hydrogens,
            "is_flat_2d": self.is_flat_2d,
            "errors": list(self.errors),
        }


@dataclass(frozen=True)
class GuardDefect:
    """Single objective defect found by a guard."""

    code: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class GuardDecision:
    """Structured allow/block verdict returned by pre-tool and stop guards."""

    decision: str
    defects: list[GuardDefect] = field(default_factory=list)
    reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def allowed(self) -> bool:
        return self.decision == "allow"

    def to_hook_dict(
        self,
        *,
        hook_event: str = "PreToolUse",
        wire_format: str = "full",
    ) -> dict[str, Any]:
        if wire_format == "antigravity":
            if self.allowed:
                return {"decision": "allow"}
            if hook_event == "PreToolUse":
                return {
                    "decision": "deny",
                    "reason": self.reason or "Blocked by md-guard pre-tool.",
                }
            # Antigravity Stop hook requires decision="continue" to block stopping
            # and inject the ARBITER deficit/remediation reason into the next turn.
            return {
                "decision": "continue",
                "reason": self.reason or "Blocked by md-guard stop.",
            }
        if wire_format == "codex":
            if self.allowed:
                return {}
            if hook_event == "PreToolUse":
                return {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "deny",
                        "permissionDecisionReason": self.reason or "Blocked by md-guard pre-tool.",
                    }
                }
            return {
                "decision": "block",
                "reason": self.reason or "Blocked by md-guard stop.",
            }
        out: dict[str, Any] = {
            "decision": self.decision,
            "allowed": self.allowed,
            "defects": [d.to_dict() for d in self.defects],
            "reason": self.reason,
        }
        if not self.allowed and hook_event == "PreToolUse":
            out["hookSpecificOutput"] = {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": self.reason,
            }
        out.update(self.extra)
        return out


def _parse_v2000_record(lines: list[str], rec_index: int) -> tuple[SdfRecordStats | None, str | None]:
    if len(lines) < 5:
        return None, f"record {rec_index}: fewer than 5 lines (truncated molblock)"
    counts = lines[3]
    natoms: int | None = None
    if len(counts) >= 6:
        try:
            natoms = int(counts[0:3].strip())
            _ = int(counts[3:6].strip())
        except ValueError:
            natoms = None
    if natoms is None:
        parts = counts.split()
        if len(parts) >= 2:
            try:
                natoms = int(parts[0])
                _ = int(parts[1])
            except ValueError:
                natoms = None
    if natoms is None or natoms <= 0:
        return None, f"record {rec_index}: invalid or zero atom count in counts line"
    if len(lines) < 4 + natoms:
        return None, f"record {rec_index}: truncated atom block (expected {natoms} atom lines)"
    if not any(line.strip().startswith("M  END") for line in lines[4 + natoms :]):
        return None, f"record {rec_index}: missing 'M  END' terminator"

    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    h_count = 0
    for offset in range(natoms):
        atom_line = lines[4 + offset]
        try:
            if len(atom_line) >= 34:
                x = float(atom_line[0:10].strip())
                y = float(atom_line[10:20].strip())
                z = float(atom_line[20:30].strip())
                symbol = atom_line[31:34].strip()
            else:
                parts = atom_line.split()
                if len(parts) < 4:
                    raise ValueError("too few fields")
                x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                symbol = parts[3].strip()
        except ValueError as exc:
            return None, f"record {rec_index}: malformed atom line {offset + 1}: {exc}"
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            return None, f"record {rec_index}: non-finite coordinates on atom {offset + 1}"
        if not symbol or not _HAS_ATOM_RE.search(symbol):
            return None, f"record {rec_index}: missing element symbol on atom {offset + 1}"
        xs.append(x)
        ys.append(y)
        zs.append(z)
        if symbol in {"H", "D", "T"}:
            h_count += 1

    x_range = max(xs) - min(xs)
    y_range = max(ys) - min(ys)
    z_range = max(zs) - min(zs)
    return (
        SdfRecordStats(
            index=rec_index,
            atom_count=natoms,
            explicit_h_count=h_count,
            x_range=x_range,
            y_range=y_range,
            z_range=z_range,
            is_flat_2d=z_range < FLAT_Z_TOLERANCE,
            has_explicit_hydrogens=h_count > 0,
        ),
        None,
    )


def _parse_v3000_record(lines: list[str], rec_index: int) -> tuple[SdfRecordStats | None, str | None]:
    if not any(line.strip().startswith("M  END") for line in lines):
        return None, f"record {rec_index}: V3000 block missing 'M  END'"
    in_atoms = False
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    h_count = 0
    for line in lines:
        stripped = line.strip()
        if stripped == "M  V30 BEGIN ATOM":
            in_atoms = True
            continue
        if stripped == "M  V30 END ATOM":
            in_atoms = False
            continue
        if in_atoms and stripped.startswith("M  V30 "):
            parts = stripped.split()
            # M V30 <idx> <symbol> <x> <y> <z> <aamap> ...
            if len(parts) < 7:
                return None, f"record {rec_index}: malformed V3000 atom line"
            symbol = parts[3]
            try:
                x, y, z = float(parts[4]), float(parts[5]), float(parts[6])
            except ValueError as exc:
                return None, f"record {rec_index}: malformed V3000 coordinates: {exc}"
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                return None, f"record {rec_index}: non-finite V3000 coordinates"
            xs.append(x)
            ys.append(y)
            zs.append(z)
            if symbol in {"H", "D", "T"}:
                h_count += 1
    if not xs:
        return None, f"record {rec_index}: V3000 block contains zero atoms"
    x_range = max(xs) - min(xs)
    y_range = max(ys) - min(ys)
    z_range = max(zs) - min(zs)
    return (
        SdfRecordStats(
            index=rec_index,
            atom_count=len(xs),
            explicit_h_count=h_count,
            x_range=x_range,
            y_range=y_range,
            z_range=z_range,
            is_flat_2d=z_range < FLAT_Z_TOLERANCE,
            has_explicit_hydrogens=h_count > 0,
        ),
        None,
    )


def inspect_sdf_text(text: str) -> SdfInspection:
    """Inspect SDF/MOL text using pure Python (supports V2000 and V3000, multi-record)."""
    if not text or not text.strip():
        return SdfInspection(
            ok=False,
            record_count=0,
            atom_count=0,
            explicit_h_count=0,
            z_range=0.0,
            has_explicit_hydrogens=False,
            is_flat_2d=True,
            errors=["empty SDF/MOL content"],
        )

    raw_chunks = text.replace("\r\n", "\n").split("$$$$")
    blocks: list[list[str]] = []
    for chunk in raw_chunks:
        chunk_lines = chunk.splitlines()
        while chunk_lines and not chunk_lines[0].strip() and len(chunk_lines) > 1:
            # Keep leading blank title line if block starts immediately after $$$$\n
            if len(chunk_lines) >= 4 and ("V2000" in chunk_lines[3] or "V3000" in chunk_lines[3]):
                break
            chunk_lines = chunk_lines[1:]
        if any(line.strip() for line in chunk_lines):
            blocks.append(chunk_lines)

    if not blocks:
        return SdfInspection(
            ok=False,
            record_count=0,
            atom_count=0,
            explicit_h_count=0,
            z_range=0.0,
            has_explicit_hydrogens=False,
            is_flat_2d=True,
            errors=["no molecule records found"],
        )

    records: list[SdfRecordStats] = []
    errors: list[str] = []
    for idx, lines in enumerate(blocks):
        is_v3000 = any("V3000" in line for line in lines[:6]) or any(
            line.strip().startswith("M  V30 BEGIN ATOM") for line in lines
        )
        stat, err = (
            _parse_v3000_record(lines, idx) if is_v3000 else _parse_v2000_record(lines, idx)
        )
        if err is not None:
            errors.append(err)
        elif stat is not None:
            records.append(stat)

    if errors or not records:
        return SdfInspection(
            ok=False,
            record_count=len(records),
            atom_count=sum(r.atom_count for r in records),
            explicit_h_count=min((r.explicit_h_count for r in records), default=0),
            z_range=min((r.z_range for r in records), default=0.0),
            has_explicit_hydrogens=bool(records) and all(r.has_explicit_hydrogens for r in records),
            is_flat_2d=(not records) or any(r.is_flat_2d for r in records),
            records=records,
            errors=errors or ["failed to parse any valid molecule record"],
        )

    return SdfInspection(
        ok=True,
        record_count=len(records),
        atom_count=sum(r.atom_count for r in records),
        explicit_h_count=min(r.explicit_h_count for r in records),
        z_range=min(r.z_range for r in records),
        has_explicit_hydrogens=all(r.has_explicit_hydrogens for r in records),
        is_flat_2d=any(r.is_flat_2d for r in records),
        records=records,
        errors=[],
    )


def inspect_sdf_file(path: str | Path, *, max_records: int | None = None) -> SdfInspection:
    """Read and inspect an SDF/MOL file on disk (streaming up to ``max_records`` when bounded)."""
    file_path = Path(path)
    if not file_path.is_file():
        return SdfInspection(
            ok=False,
            record_count=0,
            atom_count=0,
            explicit_h_count=0,
            z_range=0.0,
            has_explicit_hydrogens=False,
            is_flat_2d=True,
            errors=[f"file does not exist: {file_path}"],
        )
    try:
        if max_records is not None and max_records > 0:
            collected: list[str] = []
            seen_records = 0
            with file_path.open("r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    collected.append(line)
                    if line.strip() == "$$$$":
                        seen_records += 1
                        if seen_records >= max_records:
                            break
            text = "".join(collected)
        else:
            text = file_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return SdfInspection(
            ok=False,
            record_count=0,
            atom_count=0,
            explicit_h_count=0,
            z_range=0.0,
            has_explicit_hydrogens=False,
            is_flat_2d=True,
            errors=[f"unreadable file {file_path}: {exc}"],
        )
    return inspect_sdf_text(text)


def inspect_smiles(smiles: Any) -> tuple[bool, str | None]:
    """Perform objective syntactic checks on a SMILES string (empty / malformed)."""
    if not isinstance(smiles, str) or not smiles.strip():
        return False, "empty SMILES string"
    token = smiles.strip()
    if any(ch.isspace() for ch in token):
        return False, "SMILES contains embedded whitespace"
    if not _VALID_SMILES_RE.match(token):
        return False, "SMILES contains invalid characters"
    if not _HAS_ATOM_RE.search(token):
        return False, "SMILES contains no atom symbols"
    if "[]" in token or "()" in token:
        return False, "SMILES contains empty brackets or parentheses"

    paren_depth = 0
    in_bracket = False
    for ch in token:
        if ch == "[":
            if in_bracket:
                return False, "nested square brackets in SMILES"
            in_bracket = True
        elif ch == "]":
            if not in_bracket:
                return False, "unmatched ']' in SMILES"
            in_bracket = False
        elif not in_bracket:
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth -= 1
                if paren_depth < 0:
                    return False, "unmatched ')' in SMILES"
    if in_bracket:
        return False, "unclosed '[' in SMILES"
    if paren_depth != 0:
        return False, "unbalanced parentheses in SMILES"
    return True, None


def _tokenize_command(command: str) -> list[str]:
    try:
        return shlex.split(command)
    except ValueError:
        return command.split()


def is_md_or_fep_command(command: str, tool_name: str = "") -> bool:
    """Detect whether a command or tool invocation targets MD or FEP physics execution."""
    combined_tool = tool_name.strip().lower()
    if any(
        tok in combined_tool
        for tok in ("fep", "gromacs", "openmm", "md_run", "run_md", "prism_md", "prism_fep")
    ):
        return True
    if not command.strip():
        return False

    tokens = _tokenize_command(command)
    lowered = [t.lower() for t in tokens]
    basenames = {Path(t).name.lower() for t in tokens if t and not t.startswith("-")}

    if basenames & _MD_FEP_BINARIES:
        return True

    # Detect prism or generic runners invoking md/fep subcommands or flags.
    has_prism_driver = bool(
        basenames & {"prism", "md-bridge"}
    ) or any(
        "prism" in t.lower() for t in tokens if not t.startswith("-")
    )

    for tok in lowered:
        clean = tok.lstrip("-")
        if clean in _MD_FEP_SUBTOKENS:
            return True
        if has_prism_driver and (
            clean in {"build", "sim", "md", "fep", "pf", "lf", "mutant", "prepare-md", "prepare_md"}
            or clean.startswith("fep_")
            or clean.startswith("md_")
        ):
            return True
    return False


def _env_flag(name: str) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return raw in _TRUE_ENV_VALUES


def _authorization_token_present(
    payload: dict[str, Any],
    tool_input: dict[str, Any],
    key: str,
) -> bool:
    """Return True when an explicit boolean/string authorization token is present."""
    for source in (payload, tool_input):
        value = source.get(key)
        if isinstance(value, bool):
            if value:
                return True
        elif isinstance(value, str) and value.strip():
            return True
    return False


def _command_tokens(command: str) -> list[str]:
    return [tok.lower() for tok in _tokenize_command(command)]


def _command_basenames(command: str) -> set[str]:
    names: set[str] = set()
    for tok in _tokenize_command(command):
        if not tok or tok.startswith("-"):
            continue
        name = Path(tok).name.lower()
        if name.endswith(".exe"):
            name = name[:-4]
        names.add(name)
    return names


def _classification_text(
    tool_name: str,
    tool_input: dict[str, Any],
    command: str,
) -> str:
    parts = [tool_name or "", command or ""]
    try:
        parts.append(json.dumps(tool_input, sort_keys=True, default=str))
    except (TypeError, ValueError):
        parts.append(str(tool_input))
    return "\n".join(parts).lower()


def _detect_external_structure_endpoints(text: str) -> list[str]:
    found: list[str] = []
    for canonical, aliases in _EXTERNAL_STRUCTURE_SERVER_ALIASES:
        if any(alias in text for alias in aliases):
            found.append(canonical)
    return found


def _detect_copyleft_backends(
    command: str,
    tool_name: str,
    tool_input: dict[str, Any],
) -> list[str]:
    found: list[str] = []
    tokens = _command_tokens(command)
    if any(tok == "--allow-copyleft" or tok.startswith("--allow-copyleft=") for tok in tokens):
        found.append("--allow-copyleft")
    if tool_input.get("allow_copyleft") is True:
        found.append("--allow-copyleft")

    names = _command_basenames(command)
    if tool_name.strip():
        names.add(Path(tool_name).name.lower())
    for name in ("gnina", "openbabel", "obabel"):
        if name in names:
            canonical = "openbabel" if name == "obabel" else name
            if canonical not in found:
                found.append(canonical)
    return found


def _is_external_purchase_submission(
    payload: dict[str, Any],
    tool_input: dict[str, Any],
    command: str,
) -> bool:
    for source in (payload, tool_input):
        if source.get("is_external_purchase") or source.get("external_purchase") is True:
            return True
        if source.get("action_kind") in {"purchase", "procurement", "checkout"}:
            return True
    tokens = {tok.lstrip("-") for tok in _command_tokens(command)}
    return bool(tokens & _PURCHASE_TOKENS)


def _is_pack_mutation(command: str, tool_name: str, tool_input: dict[str, Any]) -> bool:
    tokens = [tok.lstrip("-") for tok in _command_tokens(command)]
    if any(tok in {"pack_mutate", "pack-mutation", "mutate_pack"} for tok in tokens):
        return True
    names = _command_basenames(command)
    if tool_name.strip():
        names.add(Path(tool_name).name.lower())
    has_pack = "pack" in tokens or "md-pack" in names or "pack" in names
    if has_pack and any(tok in _PACK_MUTATION_TOKENS for tok in tokens):
        return True
    if tool_input.get("mutate_pack") is True or tool_input.get("pack_mutation") is True:
        return True
    return False


def _is_measured_here_promotion(
    payload: dict[str, Any],
    tool_input: dict[str, Any],
    command: str,
) -> bool:
    for source in (payload, tool_input):
        if source.get("promote_measured_here") is True:
            return True
        if source.get("promote_evidence_class") == "measured_here":
            return True
        if source.get("promote_to") == "measured_here":
            return True
        if source.get("action_kind") == "promote" and source.get("evidence_class") == "measured_here":
            return True
    tokens = {tok.lstrip("-") for tok in _command_tokens(command)}
    return "measured_here" in tokens and bool(tokens & {"promote", "promotion", "upgrade"})


def _is_metered_or_quota_action(
    payload: dict[str, Any],
    tool_name: str,
    tool_input: dict[str, Any],
    command: str,
    policy: dict[str, Any],
) -> bool:
    metered_tools = {str(name).lower() for name in (policy.get("metered_tools") or [])}
    lowered_tool = tool_name.lower()
    for source in (payload, tool_input):
        if source.get("is_spend") or source.get("action_kind") == "spend":
            return True
        if source.get("requires_authorization") or "estimated_cost" in source:
            return True
    if lowered_tool in metered_tools or any(name in lowered_tool for name in ("oracle", "dock")):
        return True
    tokens = {tok.lstrip("-") for tok in _command_tokens(command)}
    if tokens & {"oracle", "oracle_call", "source-sdf", "source_sdf", "dock", "docking", "diffdock"}:
        return True
    if "gpu" in tokens and tokens & {"dock", "docking", "screen", "screening"}:
        return True
    return False


def _is_local_screening(command: str) -> bool:
    tokens = {tok.lstrip("-") for tok in _command_tokens(command)}
    if "screen" in tokens or "screening" in tokens:
        return True
    return bool(tokens & {"md-fragment", "fragment", "cpu-screen", "cpu_screen"})


def _is_read_only_inspection(command: str, tool_name: str) -> bool:
    names = _command_basenames(command)
    lowered_tool = Path(tool_name).name.lower() if tool_name.strip() else ""
    if lowered_tool:
        names.add(lowered_tool)
    if names & _R0_INSPECTION_BINARIES:
        return True
    tokens = [tok.lstrip("-") for tok in _command_tokens(command)]
    if "molcat" in tokens and "doctor" in tokens:
        return True
    if "git" in names and any(tok in _R0_READ_ONLY_GIT_SUBCOMMANDS for tok in tokens):
        return True
    return False


def classify_action_reversibility(
    payload: dict[str, Any],
    tool_name: str,
    tool_input: dict[str, Any] | None = None,
    command: str = "",
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify an action into R0..R4 by reversibility/external-effect risk."""
    payload_obj = payload if isinstance(payload, dict) else {}
    input_obj = tool_input if isinstance(tool_input, dict) else {}
    policy_obj = policy if isinstance(policy, dict) else {}
    command_text = command if isinstance(command, str) else ""
    if not command_text.strip():
        fallback_command = input_obj.get("command") or input_obj.get("cmd")
        if isinstance(fallback_command, str):
            command_text = fallback_command
    tool_name_text = tool_name if isinstance(tool_name, str) else ""
    text = _classification_text(tool_name_text, input_obj, command_text)

    reasons: list[str] = []
    external_endpoints = _detect_external_structure_endpoints(text)
    copyleft_backends = _detect_copyleft_backends(command_text, tool_name_text, input_obj)
    is_purchase = _is_external_purchase_submission(payload_obj, input_obj, command_text)

    if external_endpoints:
        reasons.append("external structure-upload server: " + ", ".join(external_endpoints))
    if copyleft_backends:
        reasons.append("copyleft GPL backend: " + ", ".join(copyleft_backends))
    if is_purchase:
        reasons.append("external purchasing submission")
    if reasons:
        return {
            "reversibility_class": "R4",
            "reasons": reasons,
            "external_endpoints": external_endpoints,
            "copyleft_backends": copyleft_backends,
        }

    if is_md_or_fep_command(command_text, tool_name_text):
        reasons.append("high-cost MD/FEP physics execution")
    if _is_pack_mutation(command_text, tool_name_text, input_obj):
        reasons.append("pack mutation")
    if _is_measured_here_promotion(payload_obj, input_obj, command_text):
        reasons.append("ledger measured_here promotion")
    if reasons:
        return {
            "reversibility_class": "R3",
            "reasons": reasons,
            "external_endpoints": [],
            "copyleft_backends": [],
        }

    if _is_metered_or_quota_action(payload_obj, tool_name_text, input_obj, command_text, policy_obj):
        return {
            "reversibility_class": "R2",
            "reasons": ["metered/quota call or GPU docking"],
            "external_endpoints": [],
            "copyleft_backends": [],
        }

    if _is_local_screening(command_text):
        return {
            "reversibility_class": "R1",
            "reasons": ["local reversible compute/screening"],
            "external_endpoints": [],
            "copyleft_backends": [],
        }

    if _is_read_only_inspection(command_text, tool_name_text):
        return {
            "reversibility_class": "R0",
            "reasons": ["read-only inspection"],
            "external_endpoints": [],
            "copyleft_backends": [],
        }

    return {
        "reversibility_class": "R1",
        "reasons": ["local reversible compute (default)"],
        "external_endpoints": [],
        "copyleft_backends": [],
    }


def _extract_command_smiles(command: str) -> list[str]:
    tokens = _tokenize_command(command)
    found: list[str] = []
    for idx, tok in enumerate(tokens):
        if tok in {"--smiles", "--ligand-smiles"} and idx + 1 < len(tokens):
            val = tokens[idx + 1]
            if not val.startswith("$"):
                found.append(val)
        elif tok.startswith("--smiles="):
            val = tok.split("=", 1)[1]
            if not val.startswith("$"):
                found.append(val)
    return found


def _extract_command_sdf_inputs(command: str, cwd: Path) -> list[Path]:
    """Extract input .sdf/.mol paths from a shell command, skipping explicit output targets."""
    tokens = _tokenize_command(command)
    candidates: list[Path] = []
    skip_next = False
    for idx, tok in enumerate(tokens):
        if skip_next:
            skip_next = False
            continue
        if tok in _OUTPUT_FLAGS or tok in {">", ">>", "1>", "2>"}:
            skip_next = True
            continue
        if tok.startswith(("--out=", "--output=", "--out-sdf=", "--output-sdf=")):
            continue
        raw_path: str | None = None
        if "=" in tok and tok.startswith("-"):
            _, rhs = tok.split("=", 1)
            if rhs.lower().endswith((".sdf", ".mol")):
                raw_path = rhs
        elif tok.lower().endswith((".sdf", ".mol")):
            # Skip if immediately preceded by redirection operator attached to previous token
            if idx > 0 and tokens[idx - 1] in {">", ">>"}:
                continue
            raw_path = tok
        if raw_path:
            p = Path(raw_path)
            resolved = p if p.is_absolute() else (cwd / p)
            if resolved.exists():
                candidates.append(resolved)
    return candidates


def _load_policy(policy: dict[str, Any] | None = None) -> dict[str, Any]:
    if policy is not None:
        return dict(policy)
    env_path = os.environ.get("MD_GUARD_POLICY_FILE")
    if env_path and Path(env_path).is_file():
        try:
            loaded = json.loads(Path(env_path).read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return loaded
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def _check_spend_and_budget(
    payload: dict[str, Any],
    tool_name: str,
    tool_input: dict[str, Any],
    command: str,
    policy: dict[str, Any],
) -> list[GuardDefect]:
    defects: list[GuardDefect] = []

    spend_patterns: list[str] = list(policy.get("spend_patterns") or [])
    metered_tools: set[str] = set(policy.get("metered_tools") or [])

    is_spend_action = bool(
        payload.get("is_spend")
        or payload.get("action_kind") == "spend"
        or tool_input.get("is_spend")
        or tool_input.get("action_kind") == "spend"
        or payload.get("requires_authorization")
        or tool_input.get("requires_authorization")
        or ("estimated_cost" in tool_input)
        or ("estimated_cost" in payload)
        or (tool_name in metered_tools)
        or any(re.search(pat, command) for pat in spend_patterns if isinstance(pat, str))
    )

    if not is_spend_action:
        return defects

    # 1. Spend without authorization check
    require_auth = bool(
        policy.get("require_spend_authorization")
        or payload.get("requires_authorization")
        or tool_input.get("requires_authorization")
        or ("spend_authorized" in payload)
        or ("spend_authorized" in tool_input)
    )
    if require_auth:
        authorized = payload.get("spend_authorized")
        if authorized is None:
            authorized = tool_input.get("spend_authorized")
        if authorized is None:
            token = payload.get("authorization_token") or tool_input.get("authorization_token")
            authorized = bool(isinstance(token, str) and token.strip())
        if not authorized:
            defects.append(
                GuardDefect(
                    code="SPEND_WITHOUT_AUTHORIZATION",
                    message="Spend action blocked: missing explicit spend authorization.",
                    details={"tool_name": tool_name},
                )
            )

    # 2. Budget exhaustion check
    budget_obj = payload.get("budget")
    if not isinstance(budget_obj, dict):
        budget_obj = tool_input.get("budget")
    if not isinstance(budget_obj, dict):
        budget_obj = policy.get("budget")

    remaining: float | None = None
    if isinstance(budget_obj, dict):
        if isinstance(budget_obj.get("remaining"), (int, float)) and type(
            budget_obj.get("remaining")
        ) is not bool:
            remaining = float(budget_obj["remaining"])
        elif (
            isinstance(budget_obj.get("limit"), (int, float))
            and isinstance(budget_obj.get("used"), (int, float))
            and type(budget_obj.get("limit")) is not bool
            and type(budget_obj.get("used")) is not bool
        ):
            remaining = float(budget_obj["limit"]) - float(budget_obj["used"])
    elif isinstance(payload.get("budget_remaining"), (int, float)) and type(
        payload.get("budget_remaining")
    ) is not bool:
        remaining = float(payload["budget_remaining"])

    est_cost_raw = tool_input.get("estimated_cost", payload.get("estimated_cost", 1.0))
    est_cost = (
        float(est_cost_raw)
        if isinstance(est_cost_raw, (int, float)) and type(est_cost_raw) is not bool
        else 1.0
    )

    if remaining is not None and (remaining <= 0 or est_cost > remaining):
        defects.append(
            GuardDefect(
                code="BUDGET_EXHAUSTED",
                message=(
                    f"Budget exhausted: estimated_cost={est_cost} exceeds "
                    f"remaining={remaining}."
                ),
                details={"remaining": remaining, "estimated_cost": est_cost, "tool_name": tool_name},
            )
        )

    return defects


def _command_references_harness_source(command: str) -> bool:
    if not command.strip():
        return False
    sanitized = _ENV_PATH_ASSIGN_RE.sub("", command)
    if _HARNESS_INTERNALS_RE.search(sanitized):
        return True
    if _HARNESS_MOUNT_RE.search(sanitized):
        if re.search(r"<\s*['\"]?/opt/md_harness", sanitized):
            return True
        names = _command_basenames(sanitized)
        word_tokens = {tok.lower() for tok in re.findall(r"[A-Za-z0-9_.-]+", sanitized)}
        combined = names | word_tokens
        if combined & _HARNESS_SOURCE_READERS:
            return True
        if any(n.startswith("python3") for n in combined):
            return True
    if "md_harness" in sanitized and (
        "inspect.getsource" in sanitized
        or ("__file__" in sanitized and any(fn in sanitized for fn in ("open(", "read_text", "read_bytes")))
    ):
        return True
    return False


_PROTECTED_ESCAPE_SEGMENTS: tuple[str, ...] = (
    "mol-lab-vnext",
    "mol-lab-vault",
    "moldarwin/src",
    "etalon",
    "benchmarks",
    "datasets",
)


def is_dev_repository(cwd: Path) -> bool:
    """Return True when executing inside a MolDarwin development repository (not a runtime sandbox).

    Runtime sandboxes contain ``.md_harness/md-harness-install.json`` and are always guarded.
    Development repositories contain ``moldarwin/src/md_harness`` or ``src/md_harness`` without
    a sandbox install manifest and must not be interrupted by runtime discovery guards.
    """
    resolved = cwd.resolve()
    if (resolved / ".md_harness" / "md-harness-install.json").is_file():
        return False
    for cand in (resolved, *list(resolved.parents)[:2]):
        if (cand / "moldarwin" / "src" / "md_harness").is_dir() or (
            cand / "src" / "md_harness"
        ).is_dir():
            return True
    return False


def _is_path_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _path_hits_protected_zone(raw: str, cwd: Path) -> str | None:
    text = str(raw).strip().strip("'\"")
    if not text or text.startswith("-") or "://" in text:
        return None
    # Allow invoking installed CLI binaries inside .venv/bin or system bin dirs
    if "/.venv/bin/" in text or text.startswith(("/usr/", "/bin/", "/opt/homebrew/")):
        return None
    normalized = text.replace("\\", "/")
    # Check explicit path resolution when path is absolute or uses parent traversal
    if text.startswith("/") or ".." in Path(normalized).parts:
        candidate = Path(text) if text.startswith("/") else (cwd / text)
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if not _is_path_within(resolved, cwd):
            res_str = str(resolved).replace("\\", "/")
            for seg in _PROTECTED_ESCAPE_SEGMENTS:
                if f"/{seg}/" in res_str or res_str.endswith(f"/{seg}"):
                    return res_str
            # Block explicit parent-directory escape into sibling dev repo `mol-lab`
            if "/mol-lab/" in res_str or res_str.endswith("/mol-lab"):
                return res_str
    return None


def _check_workspace_jail(
    tool_name: str,
    tool_input: dict[str, Any],
    command: str,
    cwd: Path,
    policy: dict[str, Any],
) -> list[GuardDefect]:
    """Block isolated runtime sandboxes from escaping into Dev Repos or Evaluator Vaults."""
    if policy.get("workspace_jail") is False or _env_flag("MD_GUARD_ALLOW_HARNESS_SOURCE_INSPECTION"):
        return []
    is_sandbox = (cwd / ".md_harness" / "md-harness-install.json").is_file()
    enabled = bool(policy.get("workspace_jail")) or _env_flag("MD_GUARD_WORKSPACE_JAIL") or is_sandbox
    if not enabled:
        return []

    escaped_targets: list[str] = []
    for key in (
        "file_path",
        "path",
        "directory",
        "target",
        "paths",
        "Path",
        "TargetDirectory",
        "SearchPath",
    ):
        raw_val = tool_input.get(key)
        items = (
            [raw_val]
            if isinstance(raw_val, str)
            else [x for x in raw_val if isinstance(x, str)]
            if isinstance(raw_val, list)
            else []
        )
        for item in items:
            hit = _path_hits_protected_zone(item, cwd)
            if hit:
                escaped_targets.append(hit)

    if command:
        for tok in re.findall(r"[^\s'\"`|;&><=()]+", command):
            hit = _path_hits_protected_zone(tok, cwd)
            if hit:
                escaped_targets.append(hit)

    if not escaped_targets:
        return []

    dedup = sorted(set(escaped_targets))[:5]
    return [
        GuardDefect(
            code="WORKSPACE_JAIL_ESCAPE_BLOCKED",
            message=(
                "Isolated runtime sandbox cannot access dev source repos or evaluator vaults "
                f"outside {cwd}: {', '.join(dedup)}."
            ),
            details={"tool_name": tool_name, "workspace": str(cwd), "blocked_paths": dedup},
        )
    ]


def _check_harness_source_inspection(
    tool_name: str,
    tool_input: dict[str, Any],
    command: str,
    policy: dict[str, Any],
) -> list[GuardDefect]:
    if "block_harness_source_inspection" in policy:
        enabled = bool(policy["block_harness_source_inspection"])
    elif _env_flag("MD_GUARD_ALLOW_HARNESS_SOURCE_INSPECTION"):
        enabled = False
    else:
        enabled = True
    if not enabled:
        return []

    blocked = False
    for key in (
        "file_path",
        "path",
        "directory",
        "target",
        "paths",
        "Path",
        "TargetDirectory",
        "SearchPath",
    ):
        raw_val = tool_input.get(key)
        candidates = (
            [raw_val]
            if isinstance(raw_val, str)
            else [x for x in raw_val if isinstance(x, str)]
            if isinstance(raw_val, list)
            else []
        )
        if any(_HARNESS_MOUNT_RE.search(c) for c in candidates):
            blocked = True
            break

    if not blocked and _command_references_harness_source(command):
        blocked = True

    if not blocked:
        return []

    return [
        GuardDefect(
            code="HARNESS_SOURCE_INSPECTION_BLOCKED",
            message=HARNESS_SOURCE_REMEDIATION,
            details={"tool_name": tool_name},
        )
    ]


def _extract_workspace_from_payload(payload: dict[str, Any]) -> str | None:
    ws_paths = payload.get("workspacePaths")
    if isinstance(ws_paths, list):
        for item in ws_paths:
            if isinstance(item, str) and item.strip():
                return item.strip()
    return None


def _check_budget_reserve_advisory(
    payload: dict[str, Any],
    policy: dict[str, Any],
) -> dict[str, Any] | None:
    """Emit a non-blocking structured turn/wallclock reserve advisory when nearing cutoff.

    Prevents stale checkpoints or timeout delivery loss without relying on brittle prompt rules.
    """
    import time

    rem_turns: int | None = None
    for src in (payload, policy):
        for k in ("remaining_turns", "turns_remaining"):
            raw = src.get(k)
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                rem_turns = int(raw)
                break
        if rem_turns is not None:
            break
    if rem_turns is None:
        env_t = os.environ.get("MD_GUARD_REMAINING_TURNS", "").strip()
        if env_t.lstrip("-").isdigit():
            rem_turns = int(env_t)

    rem_wall_s: float | None = None
    for src in (payload, policy):
        for k in ("remaining_wall_s", "time_remaining_s"):
            raw = src.get(k)
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                rem_wall_s = float(raw)
                break
        if rem_wall_s is not None:
            break
    if rem_wall_s is None:
        env_dl = os.environ.get("MD_GUARD_DEADLINE_EPOCH", "").strip()
        if env_dl:
            try:
                rem_wall_s = float(env_dl) - time.time()
            except ValueError:
                pass

    turn_thresh = int(policy.get("turn_reserve_threshold", 3))
    wall_thresh = float(policy.get("wall_reserve_threshold_s", 90.0))
    triggers: list[str] = []
    if rem_turns is not None and rem_turns <= turn_thresh:
        triggers.append(f"LOW_TURN_RESERVE:{rem_turns}<={turn_thresh}")
    if rem_wall_s is not None and rem_wall_s <= wall_thresh:
        triggers.append(f"LOW_WALLCLOCK_RESERVE:{rem_wall_s:.1f}s<={wall_thresh:.0f}s")
    if not triggers:
        return None
    return {
        "code": "BUDGET_RESERVE_SYNC_ADVISORY",
        "triggers": triggers,
        "remaining_turns": rem_turns,
        "remaining_wall_s": round(rem_wall_s, 1) if rem_wall_s is not None else None,
        "recommended_action": "Flush/sync deliverable from verified ledger via `md-ledger snapshot-top` before cutoff.",
    }


def evaluate_pre_tool(
    payload: dict[str, Any],
    *,
    workspace: str | Path | None = None,
    policy: dict[str, Any] | None = None,
) -> GuardDecision:
    """Evaluate a PreToolUse hook payload for objective silent defects only."""
    resolved_policy = _load_policy(policy)
    cwd = Path(
        workspace
        or payload.get("cwd")
        or payload.get("workspace")
        or _extract_workspace_from_payload(payload)
        or os.getcwd()
    ).resolve()

    # Never interfere with design/development inside the MolDarwin Dev Repository itself
    # unless explicitly forced for testing (`force_runtime_guard` or `MD_GUARD_FORCE_RUNTIME=1`).
    if (
        is_dev_repository(cwd)
        and not bool(resolved_policy.get("force_runtime_guard"))
        and not _env_flag("MD_GUARD_FORCE_RUNTIME")
    ):
        return GuardDecision(
            decision="allow",
            defects=[],
            reason="",
            extra={"dev_repo_bypass": True, "workspace": str(cwd)},
        )
    tool_call = payload.get("toolCall")
    tool_call_obj: dict[str, Any] = tool_call if isinstance(tool_call, dict) else {}
    tool_name = str(
        payload.get("tool_name")
        or payload.get("tool")
        or tool_call_obj.get("name")
        or ""
    )
    raw_input = (
        payload.get("tool_input")
        if payload.get("tool_input") is not None
        else tool_call_obj.get("args")
    )
    tool_input: dict[str, Any] = raw_input if isinstance(raw_input, dict) else {}
    command = str(
        tool_input.get("command")
        or tool_input.get("CommandLine")
        or tool_input.get("cmd")
        or (raw_input if isinstance(raw_input, str) else "")
        or payload.get("command")
        or payload.get("CommandLine")
        or ""
    )
    if tool_name == "apply_patch":
        # Codex puts the patch in tool_input.command. Its body is file content,
        # so validate complete file paths (including spaces and move targets).
        targets = re.findall(
            r"^\*\*\* (?:Add File|Delete File|Update File|Move to): (.+)$",
            command,
            re.MULTILINE,
        )
        if targets:
            tool_input = {**tool_input, "paths": targets}
            tool_input.pop("command", None)
            command = ""

    classification = classify_action_reversibility(
        payload, tool_name, tool_input, command, resolved_policy
    )
    classification_extra: dict[str, Any] = {
        "reversibility_class": classification["reversibility_class"],
        "reversibility_reasons": list(classification["reasons"]),
        "external_endpoints": list(classification["external_endpoints"]),
        "copyleft_backends": list(classification["copyleft_backends"]),
    }

    defects: list[GuardDefect] = []

    # 1. Explicit SMILES fields in tool_input or command flags.
    for key in _MOLECULE_SMILES_KEYS:
        if key in tool_input:
            ok, err = inspect_smiles(tool_input[key])
            if not ok:
                code = (
                    "EMPTY_MOLECULE_INPUT"
                    if err and "empty" in err.lower()
                    else "MALFORMED_MOLECULE_INPUT"
                )
                defects.append(
                    GuardDefect(
                        code=code,
                        message=f"Invalid {key}: {err}",
                        details={"field": key, "value": tool_input[key]},
                    )
                )

    for smi in _extract_command_smiles(command):
        ok, err = inspect_smiles(smi)
        if not ok:
            code = (
                "EMPTY_MOLECULE_INPUT"
                if err and "empty" in err.lower()
                else "MALFORMED_MOLECULE_INPUT"
            )
            defects.append(
                GuardDefect(
                    code=code,
                    message=f"Invalid --smiles argument: {err}",
                    details={"smiles": smi},
                )
            )

    # 2. Inline SDF text or SDF file paths (and strict 3D + H checks for MD/FEP).
    md_fep = is_md_or_fep_command(command, tool_name)
    sdf_paths_to_check: list[tuple[str, Path]] = []

    if isinstance(tool_input.get("sdf_text"), str):
        insp = inspect_sdf_text(tool_input["sdf_text"])
        if not insp.ok:
            code = (
                "EMPTY_MOLECULE_INPUT"
                if any("empty" in e.lower() for e in insp.errors)
                else "MALFORMED_MOLECULE_INPUT"
            )
            defects.append(
                GuardDefect(
                    code=code,
                    message=f"Invalid inline sdf_text: {'; '.join(insp.errors)}",
                    details=insp.to_dict(),
                )
            )
        elif md_fep:
            if insp.is_flat_2d:
                defects.append(
                    GuardDefect(
                        code="FLAT_2D_SDF_FOR_MD_FEP",
                        message=f"Flat 2D SDF (z_range={insp.z_range:.6f}) passed to MD/FEP command.",
                        details=insp.to_dict(),
                    )
                )
            if not insp.has_explicit_hydrogens:
                defects.append(
                    GuardDefect(
                        code="UNHYDROGENATED_SDF_FOR_MD_FEP",
                        message="Unhydrogenated SDF (0 explicit H atoms) passed to MD/FEP command.",
                        details=insp.to_dict(),
                    )
                )

    for key in _MOLECULE_SDF_KEYS:
        if key in tool_input:
            raw_val = tool_input[key]
            if not isinstance(raw_val, str) or not raw_val.strip():
                defects.append(
                    GuardDefect(
                        code="EMPTY_MOLECULE_INPUT",
                        message=f"Empty molecule file path in {key}.",
                        details={"field": key},
                    )
                )
                continue
            p = Path(raw_val)
            resolved = p if p.is_absolute() else (cwd / p)
            sdf_paths_to_check.append((key, resolved))

    seen_paths: set[Path] = {p for _, p in sdf_paths_to_check}
    for cmd_path in _extract_command_sdf_inputs(command, cwd):
        if cmd_path not in seen_paths:
            sdf_paths_to_check.append(("command", cmd_path))
            seen_paths.add(cmd_path)

    for origin, sdf_path in sdf_paths_to_check:
        # Non-MD/FEP commands only check non-empty/valid syntax on the first record so
        # multi-hundred-MB screening libraries never stall PreToolUse hooks for seconds.
        insp = inspect_sdf_file(sdf_path, max_records=None if md_fep else 1)
        if not insp.ok:
            code = (
                "EMPTY_MOLECULE_INPUT"
                if any("empty" in e.lower() for e in insp.errors)
                else "MALFORMED_MOLECULE_INPUT"
            )
            defects.append(
                GuardDefect(
                    code=code,
                    message=f"Invalid molecule file {sdf_path} ({origin}): {'; '.join(insp.errors)}",
                    details={"path": str(sdf_path), "origin": origin, **insp.to_dict()},
                )
            )
            continue
        if md_fep:
            if insp.is_flat_2d:
                defects.append(
                    GuardDefect(
                        code="FLAT_2D_SDF_FOR_MD_FEP",
                        message=(
                            f"Flat 2D SDF {sdf_path.name} (z_range={insp.z_range:.6f}) "
                            "cannot be passed to MD/FEP."
                        ),
                        details={"path": str(sdf_path), **insp.to_dict()},
                    )
                )
            if not insp.has_explicit_hydrogens:
                defects.append(
                    GuardDefect(
                        code="UNHYDROGENATED_SDF_FOR_MD_FEP",
                        message=(
                            f"Unhydrogenated SDF {sdf_path.name} (explicit H=0) "
                            "cannot be passed to MD/FEP."
                        ),
                        details={"path": str(sdf_path), **insp.to_dict()},
                    )
                )

    # 3. Spend authorization & budget exhaustion checks.
    defects.extend(_check_spend_and_budget(payload, tool_name, tool_input, command, resolved_policy))

    # 4. Confidential-mode external structure-upload exfiltration gate.
    confidential_mode = bool(
        resolved_policy.get("confidential_mode")
        or resolved_policy.get("local_only")
        or _env_flag("MD_GUARD_CONFIDENTIAL_MODE")
    )
    if (
        confidential_mode
        and classification["external_endpoints"]
        and not _authorization_token_present(payload, tool_input, "external_upload_authorized")
    ):
        endpoints = list(classification["external_endpoints"])
        defects.append(
            GuardDefect(
                code="CONFIDENTIAL_STRUCTURE_EXFILTRATION",
                message=(
                    "Confidential/local-only mode forbids uploading structures to external "
                    "third-party servers: " + ", ".join(endpoints) + "."
                ),
                details={
                    "external_endpoints": endpoints,
                    "tool_name": tool_name,
                    "confidential_mode": True,
                },
            )
        )

    # 5. Copyleft GPL backend authorization gate.
    block_copyleft = bool(
        resolved_policy.get("block_copyleft") or _env_flag("MD_GUARD_BLOCK_COPYLEFT")
    )
    if (
        block_copyleft
        and classification["copyleft_backends"]
        and not _authorization_token_present(payload, tool_input, "copyleft_authorized")
    ):
        backends = list(classification["copyleft_backends"])
        defects.append(
            GuardDefect(
                code="UNAPPROVED_COPYLEFT_BACKEND",
                message=(
                    "Copyleft/GPL backend use is not authorized: " + ", ".join(backends) + "."
                ),
                details={"copyleft_backends": backends, "tool_name": tool_name},
            )
        )

    # 6. Framework source-inspection guard (black-box CLI contract boundary).
    defects.extend(_check_harness_source_inspection(tool_name, tool_input, command, resolved_policy))

    # 7. Isolated runtime sandbox jail (prevents dev-repo / evaluator-vault escape).
    defects.extend(_check_workspace_jail(tool_name, tool_input, command, cwd, resolved_policy))

    # 8. Non-blocking turn/wallclock reserve advisory for deterministic deliverable flushing.
    reserve_adv = _check_budget_reserve_advisory(payload, resolved_policy)
    if reserve_adv is not None:
        classification_extra["budget_reserve_advisory"] = reserve_adv

    if not defects:
        return GuardDecision(decision="allow", defects=[], reason="", extra=classification_extra)

    reason = "; ".join(f"[{d.code}] {d.message}" for d in defects)
    return GuardDecision(
        decision="block", defects=defects, reason=reason, extra=classification_extra
    )
