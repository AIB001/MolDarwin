"""Pair independent RBFE repeats and preserve validation across aggregation."""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_NUMBER = re.compile(r"repeat([1-9]\d*)")


def repeat_dirs(leg: Path) -> list[Path]:
    """Support a flat export or consecutive native repeats, never a mixture."""
    nested = [p for p in leg.glob("repeat*") if p.is_dir()]
    if not nested:
        return [leg]
    if any(d.is_dir() for d in leg.glob("window_*")):
        raise ValueError(f"Mixed flat and nested FEP windows in {leg}")
    expected = [leg / f"repeat{i}" for i in range(1, len(nested) + 1)]
    if set(expected) != set(nested) or len({p.resolve() for p in nested}) != len(nested):
        raise ValueError(f"Missing, ambiguous or duplicate FEP repeats in {leg}")
    return expected


def validate_pairs(bound: Sequence[Path], unbound: Sequence[Path]) -> None:
    """Do not pair two different physical repeats by list position."""
    if not bound or len(bound) != len(unbound):
        raise ValueError("Bound/unbound repeat counts do not match")
    for side in (bound, unbound):
        if len(set(p.resolve() for p in side)) != len(side):
            raise ValueError("Repeated FEP input directory")
    for a, b in zip(bound, unbound, strict=True):
        if (_NUMBER.fullmatch(a.name) or _NUMBER.fullmatch(b.name)) and a.name != b.name:
            raise ValueError(f"Bound/unbound repeat mismatch for {a} and {b}")


def repeat_numbers(root: Path) -> range:
    """Resolve *all* expected repeats, including a missing final pair."""
    bound, unbound = (repeat_dirs(root / name) for name in ("bound", "unbound"))
    validate_pairs(bound, unbound)
    for manifest in (root / "fep_scaffold.json", root.parent / "production_plan.json"):
        if manifest.is_file():
            count = json.loads(manifest.read_text()).get("n_repeats", len(bound))
            if type(count) is not int or count != len(bound):
                raise ValueError(f"Repeat count does not match {manifest}")
    return range(1, len(bound) + 1)


def work_fingerprint(path: Path) -> str:
    """Ignore XVG titles, timestamps and whitespace when checking for copied data."""
    digest = hashlib.sha256()
    width = None
    with path.open("rb") as stream:
        for line in stream:
            text = line.strip()
            if not text or text.startswith((b"#", b"@", b";", b"&")):
                continue
            values = [float(x) for x in text.split()]
            if width is None:
                width = len(values)
                digest.update(struct.pack(">I", width))
            if width != len(values) or width < 2 or not all(map(math.isfinite, values)):
                raise ValueError(f"Inconsistent or invalid FEP work in {path}")
            digest.update(struct.pack(f">{width}d", *(v or 0.0 for v in values)))
    if width is None:
        raise ValueError(f"Empty FEP work in {path}")
    return digest.hexdigest()


def verify_series(series: Sequence[Sequence[Path]]) -> None:
    """Reject a copied window, including a repeat with only its header changed."""
    if not series or any(not files for files in series):
        raise ValueError("Missing FEP work series")
    if len({len(x) for x in series}) != 1:
        raise ValueError("Different lambda window counts between FEP repeats")
    seen = {}
    for files in series:
        for path in files:
            digest = work_fingerprint(path)
            if digest in seen:
                raise ValueError(f"Duplicate FEP work series in {path} and {seen[digest]}")
            seen[digest] = path


def repeat_statistics(values, errors) -> dict:
    """Report estimator error and observed variation separately.

    The larger standard error guards against optimistic within-run error
    estimates. Both measures can underestimate uncertainty for correlated
    starts. Neither measures systematic error against experimental data.
    """
    if not values or len(values) != len(errors) or not all(map(math.isfinite, values)):
        raise ValueError("Invalid repeat values or error count")
    n = len(values)
    sd = statistics.stdev(values) if n > 1 else None
    sem = sd / math.sqrt(n) if sd is not None else None
    propagated = None
    if all(e is not None and math.isfinite(e) and e >= 0 for e in errors):
        propagated = math.hypot(*errors) / n
    return {
        "mean": statistics.fmean(values),
        "sd": sd,
        "sem": sem,
        "range": max(values) - min(values),
        "propagated": propagated,
        "uncertainty": max(sem or 0, propagated) if propagated is not None else None,
    }


def merge_protocols(protocols: Sequence[dict]) -> dict:
    """Verify each repeat before attaching one protocol to the mean edge."""
    if len(protocols) == 1:
        return protocols[0]
    errors = {error for p in protocols for error in p.get("errors", [])}
    if any(p.get("passed") is not True or p.get("errors") != [] for p in protocols):
        errors.add("UNVERIFIED_REPEAT_PROTOCOL")
    for key in ("protocol_sha256", "schedule_sha256", "endpoints", "legs"):
        values = [p.get(key) for p in protocols]
        if not values[0] or any(value != values[0] for value in values[1:]):
            errors.add("INCONSISTENT_REPEAT_PROTOCOL")
    work = [p.get("work_sha256") for p in protocols]
    if not all(isinstance(w, str) and re.fullmatch("[0-9a-f]{64}", w) for w in work):
        errors.add("UNVERIFIED_REPEAT_WORK")
    elif len(set(work)) < len(work):
        errors.add("DUPLICATE_REPEAT_WORK")
    declared = [p.get("production_seeds", []) for p in protocols]
    seeds = [seed for series in declared for seed in series]
    if seeds and (len(set(seeds)) != len(seeds) or len({len(series) for series in declared}) > 1):
        errors.add("INVALID_REPEAT_SEEDS")
    combined = {k: v for k, v in protocols[0].items() if k not in {
        "work_errors", "detail", "zinc_final", "zinc_initial", "polar_water_contacts", "zinc_error",
        "production_seeds", "control_mismatches", "seed_error", "trajectory_errors",
        "trajectories", "sampled_frames", "trajectory_sha256",
    }}
    combined.update(
        passed=not errors,
        errors=sorted(errors),
        n_repeats=len(protocols),
        work_sha256=hashlib.sha256(json.dumps(work, separators=(",", ":")).encode()).hexdigest(),
        repeat_work_sha256=work,
    )
    trajectories = [p.get("trajectory_sha256") for p in protocols]
    if any(trajectories):
        windows = [p.get("trajectories", []) for p in protocols]
        layout = [
            [(t["leg"], t["window"], t["stride_steps"], t["frames"], t.get("precision_per_nm")) for t in ts]
            for ts in windows
        ]
        hashes = [t["sha256"] for ts in windows for t in ts]
        if (not all(isinstance(t, str) and re.fullmatch("[0-9a-f]{64}", t) for t in trajectories)
                or not all(layout) or any(row != layout[0] for row in layout[1:])):
            errors.add("INCONSISTENT_REPEAT_TRAJECTORIES")
        if len(set(trajectories)) < len(trajectories) or len(set(hashes)) != len(hashes):
            errors.add("DUPLICATE_REPEAT_TRAJECTORY")
        combined.update(
            repeat_trajectory_sha256=trajectories,
            trajectory_sha256=hashlib.sha256(json.dumps(trajectories, separators=(",", ":")).encode()).hexdigest(),
            sampled_frames=sum(t["frames"] for ts in windows for t in ts),
            errors=sorted(errors), passed=not errors,
        )
    if seeds:
        combined["production_seed_counts"] = [len(series) for series in declared]
    return combined


def _summary(row: Mapping[str, Any]) -> dict:
    """Keep per-repeat input identities, observations and vetoes in the handoff."""
    summary = {k: v for k, v in row.items() if k not in {
        "bound", "unbound", "topology_l0_audit", "physics_l0_plus_audit", "run_protocol", "hrex_diagnostics"
    }}
    for key in ("topology_l0_audit", "physics_l0_plus_audit"):
        audit = row.get(key)
        if isinstance(audit, Mapping):
            summary[key] = {k: audit[k] for k in ("passed", "flags", "max_endstate_ligand_drift_angstrom") if k in audit}
    if "run_protocol" in row:
        audit = row["run_protocol"]
        summary["run_protocol"] = {k: audit[k] for k in (
            "passed", "errors", "protocol_sha256", "schedule_sha256", "work_sha256", "endpoints",
            "trajectory_sha256", "sampled_frames", "trajectory_errors", "polar_water_contacts",
        ) if k in audit}
        traces = audit.get("trajectories", [])
        if traces:
            sites = [t["zinc"] for t in traces if "zinc" in t]
            summary["sampled_geometry"] = {
                "windows": len(traces),
                "polar_overlap_count": sum(t.get("polar_overlap_count", 0) for t in traces),
                "polar_below_even_with_rounding": sum(t.get("polar_below_even_with_rounding", 0) for t in traces),
                "polar_in_rounding_band": sum(t.get("polar_in_rounding_band", 0) for t in traces),
                "zinc_invalid_frames": sum(t["invalid_frames"] for t in sites),
                "zinc_water_below_3A_frames": sum(t["water_below_3A_frames"] for t in sites),
                "zinc_min_tetrahedrality": min((t["min_tetrahedrality"] for t in sites), default=None),
                "zinc_min_water_oxygen_A": min((t["min_water_oxygen_A"] for t in sites), default=None),
            }
    return summary


def aggregate_repeats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Equal-weight edge mean, conservative uncertainty and worst observed diagnostics."""
    if len(rows) < 2 or [r.get("repeat") for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("Expected consecutive FEP repeats")
    for key in ("from_id", "to_id", "fep_dir", "estimator"):
        if len({r[key] for r in rows}) != 1:
            raise ValueError(f"Mixed {key} in repeated edge")
    stats = {}
    for key, val, err in (
        ("ddg", "ddg_kcal_mol", "ddg_err_kcal_mol"),
        ("bound", "dg_complex_kcal_mol", "dg_complex_err"),
        ("unbound", "dg_solvent_kcal_mol", "dg_solvent_err"),
    ):
        stats[key] = repeat_statistics([r[val] for r in rows], [r[err] for r in rows])
        if stats[key]["uncertainty"] is None:
            raise ValueError(f"Missing {key} repeat uncertainty")
    primary = stats["ddg"]
    result = {k: rows[0][k] for k in (
        "schema", "edge_id", "parent_id", "from_id", "to_id", "ligand_a", "ligand_b", "fep_dir",
        "estimator", "topology_l0_audit",
    )}
    worst = min(rows, key=lambda x: x["overlap_min"])
    result.update(
        n_repeats=len(rows), repeat_results=[_summary(r) for r in rows],
        repeat_statistics=stats,
        status="ok" if all(r["status"] == "ok" for r in rows) else "repeat_failed",
        converged=all(r["converged"] is True for r in rows),
        topology_l0_passed=all(r["topology_l0_passed"] is True for r in rows),
        ddg_kcal_mol=round(primary["mean"], 4),
        ddg_err_kcal_mol=round(primary["uncertainty"], 4),
        uncertainty_kcal_mol=round(primary["uncertainty"], 4),
        bottleneck_repeat=worst["repeat"], bottleneck_leg=worst["bottleneck_leg"],
        bottleneck_window_pair=worst["bottleneck_window_pair"],
        adjacent_lambda_overlap=[min(v) for v in zip(*(r["adjacent_lambda_overlap"] for r in rows), strict=True)],
    )
    for key in ("phase_space_overlap", "overlap_min", "bound_min_overlap", "unbound_min_overlap"):
        values = [r[key] for r in rows]
        result[key] = min(values) if None not in values else None
    for key in ("hysteresis_kcal_mol", "bound_hysteresis_kcal_mol", "unbound_hysteresis_kcal_mol"):
        result[key] = max(r[key] for r in rows)
    for key in ("ddg_first_half_kcal_mol", "ddg_second_half_kcal_mol"):
        result[key] = round(statistics.fmean(r[key] for r in rows), 4)
    for leg, name in (("bound", "complex"), ("unbound", "solvent")):
        legs = [r[leg] for r in rows]
        for k in ("windows", "temp_k", "discard_fraction", "estimator"):
            if len({v[k] for v in legs}) != 1:
                raise ValueError(f"Different {leg} {k} between FEP repeats")
        result[f"dg_{name}_kcal_mol"] = result[f"{leg}_dg_kcal_mol"] = round(stats[leg]["mean"], 4)
        result[f"dg_{name}_err"] = round(stats[leg]["uncertainty"], 4)
        result[leg] = {
            **{k: legs[0][k] for k in ("windows", "temp_k", "discard_fraction", "estimator")},
            "dg_kcal_mol": result[f"{leg}_dg_kcal_mol"],
            "uncertainty_kcal_mol": result[f"dg_{name}_err"],
            "overlap_min": result[f"{leg}_min_overlap"],
            "repeats": legs,
        }
    if any("run_protocol" in r for r in rows):
        result["run_protocol"] = merge_protocols([r.get("run_protocol", {}) for r in rows])
        result["converged"] &= result["run_protocol"]["passed"]
    geometry = [r.get("physics_l0_plus_audit") for r in rows]
    if any(g is not None for g in geometry):
        result["physics_l0_plus_audit"] = {
            "passed": all(g and g.get("passed") is True for g in geometry),
            "repeats": geometry,
            "flags": sorted({flag for g in geometry if g for flag in g.get("flags", [])}),
            "max_endstate_ligand_drift_angstrom": max(
                (g["max_endstate_ligand_drift_angstrom"] for g in geometry
                 if g and g.get("max_endstate_ligand_drift_angstrom") is not None), default=None
            ),
        }
        audit = result["physics_l0_plus_audit"]
        checks = [g or {} for g in geometry]
        # Keep missing evidence distinct from a negative observation. A
        # changing cofactor list or ion treatment invalidates the edge mean.
        for field in ("cofactor_present", "cofactor_resnames", "coion_applied"):
            values = [g.get(field) for g in checks]
            if any(value != values[0] for value in values[1:]):
                audit["flags"].append(f"INCONSISTENT_REPEAT_{field.upper()}")
                audit["passed"] = False
            elif values[0] is not None:
                audit[field] = values[0]
        counts = [g.get("pocket_water_count_8A") for g in checks]
        audit["repeat_pocket_water_counts_8A"] = counts
        if all(type(value) is int for value in counts):
            audit["pocket_water_count_8A"] = statistics.median(counts)
        common = {}
        for field in ("threshold_angstrom", "method"):
            values = [(g.get("bound_geometry") or {}).get(field) for g in checks]
            if values[0] is not None and all(v == values[0] for v in values):
                common[field] = values[0]
        audit["bound_geometry"] = common
        result["converged"] &= audit["passed"]
    if any(r.get("hrex_diagnostics") for r in rows):
        result["hrex_diagnostics"] = {"repeats": [r.get("hrex_diagnostics") for r in rows]}
    return result


def _value(row, key):
    names = [key, "pred_" + key]
    if key == "ddg_err_kcal_mol":
        names.append("uncertainty_kcal_mol")
    values = [row[k] for k in names if k in row]
    if not values or any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ValueError(f"Missing or invalid repeat {key}")
    if not all(math.isclose(values[0], v, abs_tol=0.000051) for v in values[1:]):
        raise ValueError(f"Conflicting repeat {key}")
    return float(values[0])


def edge_measurement(row: Mapping[str, Any]) -> tuple[str, str, float, float]:
    """Require consistent endpoint labels, energy and positive uncertainty."""
    endpoints = []
    for key, alias in (("from_id", "ligand_a"), ("to_id", "ligand_b")):
        name = row.get(key, row.get(alias))
        if not isinstance(name, str) or not name.strip() or name != name.strip() or row.get(alias, name) != name:
            raise ValueError("Invalid or conflicting FEP endpoint identity")
        endpoints.append(name)
    if endpoints[0] == endpoints[1]:
        raise ValueError("Self edge in FEP network")
    energy = _value(row, "ddg_kcal_mol")
    error = _value(row, "ddg_err_kcal_mol")
    if error <= 0:
        raise ValueError("Nonpositive FEP edge uncertainty")
    return endpoints[0], endpoints[1], energy, error


def _edge_statistics(rows):
    return repeat_statistics(
        [_value(r, "ddg_kcal_mol") for r in rows],
        [_value(r, "ddg_err_kcal_mol") for r in rows],
    )


def network_means(edges: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Fold validated flat repeat networks before fitting their weighted graph.

    The paired means and their errors are identical to those of nested
    readouts. An extra observation of one transformation is not a new edge.
    """
    groups = split_network(edges)
    if not groups or "repeat_results" in edges[0]:
        return [dict(r) for r in edges]
    means = []
    for rows in zip(*groups.values(), strict=True):
        stats = _edge_statistics(rows)
        first = rows[0]
        means.append({
            "from_id": first.get("from_id", first.get("ligand_a")),
            "to_id": first.get("to_id", first.get("ligand_b")),
            "ddg_kcal_mol": round(stats["mean"], 4),
            "uncertainty_kcal_mol": round(stats["uncertainty"], 4),
        })
        for field in ("bound_dg_kcal_mol", "unbound_dg_kcal_mol"):
            if all(type(r.get(field)) in (float, int) and math.isfinite(r[field]) for r in rows):
                means[-1][field] = round(statistics.fmean(r[field] for r in rows), 4)
    return means


def split_network(edges: Sequence[Mapping[str, Any]]) -> dict[int, list[dict]]:
    """Recover corresponding repeat networks before a mean can conceal failed cycles.

    Accept an edge per transformation with embedded repeats, or a flat list
    of raw edges with explicit repeat numbers. Unlabelled parallel edges
    cannot establish which observations belong to the same cycle.
    """
    if not edges:
        return {}
    nested = any("repeat_results" in e or e.get("n_repeats", 1) != 1 for e in edges)
    indexed = {}
    for edge in edges:
        pair = (edge.get("from_id", edge.get("ligand_a")), edge.get("to_id", edge.get("ligand_b")))
        group = indexed.setdefault(pair, {})
        if nested:
            rows = edge.get("repeat_results")
            if (not isinstance(rows, list) or len(rows) < 2
                    or type(edge.get("n_repeats")) is not int or edge["n_repeats"] != len(rows)
                    or not all(isinstance(row, Mapping) for row in rows)):
                raise ValueError("Incomplete repeated FEP edge")
            stats = _edge_statistics(rows)
            if not math.isclose(stats["mean"], _value(edge, "ddg_kcal_mol"), abs_tol=0.000051):
                raise ValueError("Repeat mean disagrees with FEP edge")
            error = _value(edge, "ddg_err_kcal_mol")
            if stats["uncertainty"] is None or error + 0.000051 < stats["uncertainty"]:
                raise ValueError("Underreported or missing FEP repeat uncertainty")
            if "repeat_statistics" in edge:
                saved = edge["repeat_statistics"]["ddg"]
                if (not math.isclose(stats["uncertainty"], error, abs_tol=0.000051)
                        or any(type(saved.get(k)) not in (float, int)
                               or not math.isclose(saved[k], v, abs_tol=0.000051) for k, v in stats.items())):
                    raise ValueError("Inconsistent FEP repeat statistics")
        else:
            rows = [edge]
        if nested and "run_protocol" in edge:
            audit = edge["run_protocol"]
            work = audit.get("repeat_work_sha256")
            digest = hashlib.sha256(json.dumps(work, separators=(",", ":")).encode()).hexdigest()
            if audit.get("work_sha256") != digest or audit.get("n_repeats") != len(rows):
                raise ValueError("Invalid combined FEP repeat work digest or count")
            if audit.get("trajectory_sha256") or audit.get("repeat_trajectory_sha256"):
                digests = audit.get("repeat_trajectory_sha256")
                expected = hashlib.sha256(json.dumps(digests, separators=(",", ":")).encode()).hexdigest()
                if (not isinstance(digests, list) or len(digests) != len(rows)
                        or any(not isinstance(x, str) or not re.fullmatch("[0-9a-f]{64}", x) for x in digests)
                        or len(set(digests)) != len(rows) or audit.get("trajectory_sha256") != expected
                        or audit.get("sampled_frames") != sum(
                            (r.get("run_protocol") or {}).get("sampled_frames", 0) for r in rows
                        )):
                    raise ValueError("Invalid combined FEP repeat trajectory digest or count")
        for row in rows:
            number = row.get("repeat", None if nested else 1)
            if type(number) is not int or number < 1 or number in group:
                raise ValueError("Missing or duplicate FEP repeat identity")
            if nested:
                if (row.get("from_id"), row.get("to_id")) != pair or "repeat_results" in row or row.get("n_repeats", 1) != 1:
                    raise ValueError("Mismatched or nested FEP repeat identity")
                if "run_protocol" in edge:
                    audit = row.get("run_protocol")
                    combined = edge["run_protocol"]
                    if not isinstance(audit, Mapping) or not isinstance(combined, Mapping):
                        raise ValueError("Missing FEP repeat protocol")
                    if any(audit.get(k) != combined.get(k) for k in ("protocol_sha256", "schedule_sha256", "endpoints")):
                        raise ValueError("Inconsistent FEP repeat protocol")
                    work = combined.get("repeat_work_sha256")
                    if (not isinstance(work, list) or len(work) != len(rows)
                            or number > len(work) or work[number - 1] != audit.get("work_sha256")):
                        raise ValueError("Mismatched FEP repeat work identity")
                    traces = combined.get("repeat_trajectory_sha256") or [None] * len(rows)
                    if traces[number - 1] != audit.get("trajectory_sha256"):
                        raise ValueError("Mismatched FEP repeat trajectory identity")
            group[number] = dict(row)
    numbers = set(next(iter(indexed.values())))
    if any(set(group) != numbers for group in indexed.values()):
        raise ValueError("Unpaired FEP repeats between edges")
    if len(numbers) == 1:
        return {}
    if numbers != set(range(1, len(numbers) + 1)):
        raise ValueError("Missing repeat from FEP network")
    for group in indexed.values():
        if _edge_statistics(group.values())["uncertainty"] is None:
            raise ValueError("Invalid FEP repeat uncertainty")
        if len({v.get("estimator") for v in group.values()}) > 1:
            raise ValueError("Inconsistent FEP repeat estimator")
        if any("run_protocol" in v for v in group.values()):
            protocols = [v["run_protocol"] for v in group.values()]
            digests = [p.get("work_sha256") for p in protocols]
            if (not all(isinstance(d, str) and re.fullmatch("[a-f0-9]{64}", d) for d in digests)
                    or len(set(digests)) != len(digests)):
                raise ValueError("Duplicate or missing FEP repeat work")
            for key in ("protocol_sha256", "schedule_sha256", "endpoints"):
                if not protocols[0].get(key) or any(p.get(key) != protocols[0][key] for p in protocols[1:]):
                    raise ValueError("Inconsistent FEP repeat protocol")
    return {i: [group[i] for group in indexed.values()] for i in sorted(numbers)}


def assign_repeat_seeds(root: Path, namespace: str) -> dict[str, dict[str, int]]:
    """Assign reproducible, distinct GROMACS seeds to a new benchmark plan."""
    if (root.parent / "production_plan.json").exists() or any(root.glob("*/repeat*/*/*.tpr")):
        raise ValueError("Refusing to change seeds after a plan or TPR exists")
    updates = {}
    seeds = {}
    seen = set()
    for number in repeat_numbers(root):
        for leg in ("bound", "unbound"):
            folder = root / leg / f"repeat{number}" / "mdps"
            if folder.is_symlink() or not folder.is_dir():
                raise ValueError(f"Missing or shared mutable MDP directory {folder}")
            for mdp in sorted(folder.glob("*.mdp")):
                if not mdp.stem.startswith(("nvt", "npt", "prod")):
                    continue
                if mdp.is_symlink() or mdp.stat().st_nlink != 1:
                    raise ValueError(f"Shared mutable MDP file {mdp}")
                body = mdp.read_text()
                rel = mdp.relative_to(root).as_posix()
                keys = ["ld-seed"]
                if re.search(r"(?im)^[ \t]*gen[-_]vel[ \t]*=[ \t]*yes\b", body):
                    keys.append("gen-seed")
                seeds[rel] = {}
                for key in keys:
                    token = f"{namespace}/{rel}/{key}".encode()
                    seed = 1 + int.from_bytes(hashlib.sha256(token).digest()[:8], "big") % 2147483646
                    while seed in seen:
                        seed = seed % 2147483646 + 1
                    seen.add(seed)
                    seeds[rel][key] = seed
                    field = key.replace("-", "[-_]")
                    body = re.sub(rf"(?im)^[ \t]*{field}[ \t]*=.*\n?", "", body)
                    body = body.rstrip() + f"\n{key} = {seed}\n"
                updates[mdp] = body
    for mdp, body in updates.items():
        mdp.write_text(body)
    return seeds

