"""Alchemical Perturbation Graph Planner (D-/A-Optimal Closed Cycles) & 3D Bridge-Molecule Generator.

Provides:
  1. `plan_optimal_perturbation_graph`: constructs connected, closed-cycle RBFE perturbation
     networks minimizing global MLE variance (`Tr(L^+)`, A-optimality) and joint confidence
     ellipsoid volume (`-log det*(L)`, D-optimality) via Kruskal minimum-variance spanning tree
     initialization followed by exact Sherman-Morrison rank-1 pseudoinverse updates.
  2. `generate_3d_bridge_molecule`: synthesizes a chemically valid intermediate bridge molecule
     for hard perturbations (`>14` perturbed heavy atoms or ring breaking), performs RDKit 3D
     `ConstrainedEmbed` aligned onto Ligand A's binding pose with explicit hydrogens and optional
     steric clash checking against the receptor pocket, and writes a sanitized 3D `.sdf`.
  3. `reconcile_bridge_split_edges`: reconciles 2-hop `(A -> bridge -> B)` (plus surrounding cycle
     edges) via exact weighted-Laplacian MLE covariance projection, marginalizing out virtual
     bridge nodes and propagating exact edge uncertainties.

Pure Python 3.10+ stdlib at import time (RDKit loaded lazily only when chemistry/3D embedding is called).
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PERTURBATION_GRAPH_SCHEMA = "md-prism-perturbation-graph/1"
BRIDGE_3D_SCHEMA = "md-prism-bridge-3d/1"
BRIDGE_RECONCILE_SCHEMA = "md-prism-bridge-reconcile/1"


# ---------------------------------------------------------------------------
# Pure-Python Exact Laplacian Pseudoinverse & Rank-1 Sherman-Morrison Algebra
# ---------------------------------------------------------------------------


def _invert_augmented_laplacian(L: list[list[float]]) -> list[list[float]]:
    """Compute exact Moore-Penrose pseudoinverse L^+ of a connected graph Laplacian L.

    Uses the exact zero-mean Lagrange-multiplier block system:
        [ L   1 ] [ L^+   (1/n) 1 ]   [ I  0 ]
        [ 1^T 0 ] [ (1/n)1^T  0   ] = [ 0  1 ]
    where the top-left n x n block of the inverse equals L^+ directly (exact for any
    connected graph Laplacian since L * 1 = 0 and 1^T * L^+ = 0).
    """
    n = len(L)
    m = n + 1
    aug = [[0.0] * (2 * m) for _ in range(m)]
    for r in range(n):
        for c in range(n):
            aug[r][c] = L[r][c]
        aug[r][n] = 1.0
        aug[n][r] = 1.0
    for r in range(m):
        aug[r][m + r] = 1.0

    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-13:
            raise ValueError("Graph Laplacian is singular/disconnected; cannot invert connected L^+")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        row_c = aug[col]
        inv_diag = 1.0 / diag
        for k in range(col, 2 * m):
            row_c[k] *= inv_diag
        for r in range(m):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                row_r = aug[r]
                for k in range(col, 2 * m):
                    row_r[k] -= factor * row_c[k]

    # Symmetrize top-left n x n block to eliminate floating-point drift
    pinv = [[0.5 * (aug[r][m + c] + aug[c][m + r]) for c in range(n)] for r in range(n)]
    return pinv


def _logdet_star_laplacian(L: list[list[float]]) -> float:
    """Compute exact log pseudo-determinant `log(prod_{k=2..n} lambda_k(L))`.

    By Kirchhoff's Matrix-Tree Theorem, any principal (n-1) x (n-1) cofactor det(L_{-n,-n})
    equals (1/n) * prod_{k=2..n} lambda_k(L), so:
        log det*(L) = log(n) + log det(L_{-n,-n}).
    Computed via exact Cholesky decomposition of the SPD (n-1) x (n-1) reduced Laplacian.
    """
    n = len(L)
    if n <= 1:
        return 0.0
    m = n - 1
    chol = [[0.0] * m for _ in range(m)]
    log_det_red = 0.0
    for i in range(m):
        for j in range(i + 1):
            s = L[i][j] - sum(chol[i][k] * chol[j][k] for k in range(j))
            if i == j:
                if s <= 1e-15:
                    return float("-inf")
                val = math.sqrt(s)
                chol[i][j] = val
                log_det_red += 2.0 * math.log(val)
            else:
                chol[i][j] = s / chol[j][j]
    return math.log(float(n)) + log_det_red


def _sherman_morrison_rank1_update(
    pinv: list[list[float]],
    u: int,
    v: int,
    weight: float,
) -> tuple[list[list[float]], float, float]:
    """Exact rank-1 update of L^+ when adding edge (u, v) of precision weight w = 1/sigma^2.

    Let d = e_u - e_v and z = L^+ d. Then:
      - Effective resistance: r_eff = d^T L^+ d = z[u] - z[v]
      - Denominator: denom = 1 + w * r_eff
      - Exact A-optimal trace reduction: delta_tr = w * ||z||_2^2 / denom
      - Exact D-optimal log-det gain:    delta_logdet = log(denom)
      - Updated pseudoinverse:           L^+_new = L^+ - (w / denom) * z z^T
    """
    n = len(pinv)
    z = [pinv[i][u] - pinv[i][v] for i in range(n)]
    r_eff = max(0.0, z[u] - z[v])
    denom = 1.0 + weight * r_eff
    norm_z_sq = sum(val * val for val in z)
    delta_tr = (weight * norm_z_sq) / denom
    delta_logdet = math.log(denom)
    scale = weight / denom
    new_pinv = [
        [pinv[r][c] - scale * z[r] * z[c] for c in range(n)]
        for r in range(n)
    ]
    return new_pinv, delta_tr, delta_logdet


def _pair_metrics_from_rdkit(
    ligands: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Compute ring-preserving RDKit MCS perturbation similarity & expected variance per pair."""
    Chem = importlib.import_module("rdkit.Chem")
    rdFMCS = importlib.import_module("rdkit.Chem.rdFMCS")

    mols: dict[str, Any] = {}
    for lig in ligands:
        lid = str(lig["ligand_id"])
        mol = None
        if lig.get("sdf_path") and Path(str(lig["sdf_path"])).is_file():
            suppl = Chem.SDMolSupplier(str(lig["sdf_path"]), removeHs=True, sanitize=True)
            mol = next((m for m in suppl if m is not None), None)
        if mol is None and lig.get("smiles"):
            mol = Chem.MolFromSmiles(str(lig["smiles"]))
        if mol is None:
            raise ValueError(f"Could not parse ligand {lid!r} via RDKit")
        mols[lid] = mol

    ids = [str(lig["ligand_id"]) for lig in ligands]
    pairs: dict[tuple[str, str], dict[str, Any]] = {}
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            ma, mb = mols[a], mols[b]
            mcs = rdFMCS.FindMCS(
                [ma, mb],
                ringMatchesRingOnly=True,
                completeRingsOnly=True,
                timeout=3,
            )
            mcs_n = int(mcs.numAtoms) if mcs and mcs.numAtoms > 0 else 0
            ha = ma.GetNumHeavyAtoms()
            hb = mb.GetNumHeavyAtoms()
            pert = max(0, (ha - mcs_n) + (hb - mcs_n))
            qa = int(Chem.GetFormalCharge(ma))
            qb = int(Chem.GetFormalCharge(mb))
            dq = abs(qb - qa)
            ring_diff = abs(ma.GetRingInfo().NumRings() - mb.GetRingInfo().NumRings())
            denom = max(1, ha + hb - mcs_n)
            mcs_tanimoto = mcs_n / float(denom)

            # LOMAP-style similarity score in (0, 1] and expected RBFE edge sigma (kcal/mol)
            sim = math.exp(-0.08 * pert) * (0.25 if dq > 0 else 1.0) * (0.55 if ring_diff > 0 else 1.0)
            sim = max(0.02, min(1.0, sim))
            # Expected edge standard error grows with perturbed heavy atoms, ring changes, and charge change
            expected_sigma = 0.15 + 0.045 * pert + (0.65 * dq) + (0.35 * ring_diff)
            pairs[(a, b)] = {
                "from_id": a,
                "to_id": b,
                "mcs_heavy_atoms": mcs_n,
                "perturbed_heavy_atoms": pert,
                "mcs_tanimoto": round(mcs_tanimoto, 4),
                "delta_formal_charge": qb - qa,
                "ring_count_diff": ring_diff,
                "similarity": round(sim, 4),
                "expected_sigma_kcal_mol": round(expected_sigma, 4),
                "bridge_recommended": bool(pert > 14 or ring_diff > 0),
            }
    return pairs


def plan_optimal_perturbation_graph(
    ligands: Sequence[str | Mapping[str, Any]],
    *,
    pairwise_scores: Sequence[Mapping[str, Any]] | None = None,
    edge_budget: int | None = None,
    objective: str = "hybrid",
    enforce_min_degree_2: bool = True,
    max_edge_sigma_kcal: float = 2.0,
) -> dict[str, Any]:
    """Build a D-/A-optimal closed-cycle RBFE perturbation network minimizing global MLE variance.

    Parameters
    ----------
    ligands:
        Sequence of ligand ID strings or dicts (`{"ligand_id": ..., "smiles": ..., "sdf_path": ...}`).
    pairwise_scores:
        Optional precomputed candidate edges (`from_id`, `to_id`, and `expected_sigma_kcal_mol`
        or `similarity` in `(0, 1]`). If omitted, computes RDKit ring-preserving MCS pairwise
        variances automatically.
    edge_budget:
        Total number of edges to select (default: `max(n, ceil(1.5 * n))` capped at `n*(n-1)//2`).
    objective:
        `"a_optimal"` (minimize `Tr(L^+)`), `"d_optimal"` (maximize `log det*(L)`), or
        `"hybrid"` (default: maximize `0.6 * normalized_Tr_gain + 0.4 * normalized_logdet_gain`,
        jointly optimizing both total MLE variance and confidence ellipsoid volume).
    enforce_min_degree_2:
        Prioritize closing degree-1 leaf ligands into cycles before adding redundant interior chords.
    """
    obj_norm = str(objective or "hybrid").strip().lower()
    if obj_norm not in {"a_optimal", "d_optimal", "hybrid"}:
        raise ValueError(f"Unsupported objective {objective!r}; expected a_optimal|d_optimal|hybrid")

    norm_ligs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in ligands:
        if isinstance(item, str):
            lid = item.strip()
            rec = {"ligand_id": lid}
        else:
            lid = str(item.get("ligand_id") or item.get("parent_id") or item.get("id") or "").strip()
            rec = {**dict(item), "ligand_id": lid}
        if not lid:
            raise ValueError("Every ligand must have a non-empty ligand_id")
        if lid in seen_ids:
            raise ValueError(f"Duplicate ligand_id in perturbation graph input: {lid!r}")
        seen_ids.add(lid)
        norm_ligs.append(rec)

    n = len(norm_ligs)
    if n < 2:
        raise ValueError("Perturbation graph planning requires at least 2 ligands")

    id_list = [lig["ligand_id"] for lig in norm_ligs]
    idx_map = {lid: i for i, lid in enumerate(id_list)}

    candidates: dict[tuple[int, int], dict[str, Any]] = {}
    if pairwise_scores is not None:
        for raw in pairwise_scores:
            a = str(raw.get("from_id") or raw.get("ligand_a") or "").strip()
            b = str(raw.get("to_id") or raw.get("ligand_b") or "").strip()
            if a not in idx_map or b not in idx_map or a == b:
                continue
            u, v = (idx_map[a], idx_map[b]) if idx_map[a] < idx_map[b] else (idx_map[b], idx_map[a])
            if raw.get("expected_sigma_kcal_mol") is not None:
                sigma = max(0.05, float(raw["expected_sigma_kcal_mol"]))
                sim = float(raw.get("similarity", math.exp(-0.5 * max(0.0, sigma - 0.15))))
            elif raw.get("similarity") is not None:
                sim = max(0.01, min(1.0, float(raw["similarity"])))
                sigma = max(0.08, 0.15 / math.sqrt(sim))
            else:
                sigma = 0.50
                sim = 0.50
            candidates[(u, v)] = {
                "from_id": id_list[u],
                "to_id": id_list[v],
                "similarity": round(sim, 4),
                "expected_sigma_kcal_mol": round(sigma, 4),
                "weight": 1.0 / (sigma * sigma),
                "perturbed_heavy_atoms": raw.get("perturbed_heavy_atoms"),
                "delta_formal_charge": int(raw.get("delta_formal_charge", 0) or 0),
                "bridge_recommended": bool(raw.get("bridge_recommended", sigma > max_edge_sigma_kcal)),
            }
    else:
        rd_pairs = _pair_metrics_from_rdkit(norm_ligs)
        for (a, b), info in rd_pairs.items():
            u, v = (idx_map[a], idx_map[b]) if idx_map[a] < idx_map[b] else (idx_map[b], idx_map[a])
            sigma = max(0.05, float(info["expected_sigma_kcal_mol"]))
            candidates[(u, v)] = {
                **info,
                "from_id": id_list[u],
                "to_id": id_list[v],
                "weight": 1.0 / (sigma * sigma),
            }

    if len(candidates) < n - 1:
        raise ValueError(
            f"Insufficient candidate pairs ({len(candidates)}) to connect {n} ligands"
        )

    max_possible = len(candidates)
    default_budget = min(max_possible, max(n, int(math.ceil(1.5 * n)))) if n >= 3 else 1
    budget = min(max_possible, max(n - 1, int(edge_budget))) if edge_budget is not None else default_budget

    # Step 1: Kruskal minimum-expected-variance (maximum-weight) spanning tree
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    sorted_pairs = sorted(candidates.items(), key=lambda kv: (-kv[1]["weight"], kv[0]))
    selected: list[tuple[int, int]] = []
    selected_set: set[tuple[int, int]] = set()
    degrees = [0] * n

    for (u, v), _info in sorted_pairs:
        ru, rv = _find(u), _find(v)
        if ru != rv:
            parent[ru] = rv
            selected.append((u, v))
            selected_set.add((u, v))
            degrees[u] += 1
            degrees[v] += 1
            if len(selected) == n - 1:
                break

    if len(selected) < n - 1:
        raise ValueError("Candidate pairwise edges do not form a connected graph over all ligands")

    # Build spanning-tree Laplacian and exact pseudoinverse L^+
    L = [[0.0] * n for _ in range(n)]
    for u, v in selected:
        w = candidates[(u, v)]["weight"]
        L[u][u] += w
        L[v][v] += w
        L[u][v] -= w
        L[v][u] -= w

    pinv = _invert_augmented_laplacian(L)
    mst_trace = sum(pinv[i][i] for i in range(n))
    mst_logdet = _logdet_star_laplacian(L)

    # Step 2: Greedy exact Sherman-Morrison augmentation up to edge_budget
    remaining = [key for key in candidates if key not in selected_set]
    while len(selected) < budget and remaining:
        has_leaves = enforce_min_degree_2 and n >= 3 and any(d < 2 for d in degrees)
        # Prefer edges incident to degree-1 leaves while leaves remain
        pool = (
            [e for e in remaining if degrees[e[0]] < 2 or degrees[e[1]] < 2]
            if has_leaves
            else remaining
        )
        if not pool:
            pool = remaining

        scored: list[tuple[tuple[int, int], float, float]] = []
        for u, v in pool:
            w = candidates[(u, v)]["weight"]
            z = [pinv[i][u] - pinv[i][v] for i in range(n)]
            r_eff = max(0.0, z[u] - z[v])
            denom = 1.0 + w * r_eff
            d_tr = (w * sum(val * val for val in z)) / denom
            d_ld = math.log(denom)
            scored.append(((u, v), d_tr, d_ld))

        max_tr = max((s[1] for s in scored), default=1.0) or 1.0
        max_ld = max((s[2] for s in scored), default=1.0) or 1.0

        def _score_key(item: tuple[tuple[int, int], float, float]) -> tuple[float, int, tuple[int, int]]:
            edge_k, d_tr, d_ld = item
            # Bonus when closing TWO degree-1 leaves simultaneously
            leaf_bonus = int(degrees[edge_k[0]] < 2) + int(degrees[edge_k[1]] < 2) if has_leaves else 0
            if obj_norm == "a_optimal":
                val = d_tr
            elif obj_norm == "d_optimal":
                val = d_ld
            else:
                val = 0.60 * (d_tr / max_tr) + 0.40 * (d_ld / max_ld)
            return (val, leaf_bonus, (-edge_k[0], -edge_k[1]))

        best_edge, _, _ = max(scored, key=_score_key)
        u, v = best_edge
        w = candidates[best_edge]["weight"]
        pinv, _, _ = _sherman_morrison_rank1_update(pinv, u, v, w)
        L[u][u] += w
        L[v][v] += w
        L[u][v] -= w
        L[v][u] -= w
        selected.append(best_edge)
        selected_set.add(best_edge)
        degrees[u] += 1
        degrees[v] += 1
        remaining.remove(best_edge)

    final_trace = sum(pinv[i][i] for i in range(n))
    final_logdet = _logdet_star_laplacian(L)

    # Worst-pair predicted MLE standard error across all ligand pairs: sqrt(L^+_ii + L^+_jj - 2 L^+_ij)
    max_pair_err = 0.0
    worst_pair: list[str] = []
    for i in range(n):
        for j in range(i + 1, n):
            var_ij = max(0.0, pinv[i][i] + pinv[j][j] - 2.0 * pinv[i][j])
            err_ij = math.sqrt(var_ij)
            if err_ij > max_pair_err:
                max_pair_err = err_ij
                worst_pair = [id_list[i], id_list[j]]

    per_ligand_err = {
        id_list[i]: round(math.sqrt(max(0.0, pinv[i][i])), 4) for i in range(n)
    }
    edges_out: list[dict[str, Any]] = []
    bridge_flagged: list[str] = []
    for idx_e, (u, v) in enumerate(selected):
        info = candidates[(u, v)]
        edge_id = f"{id_list[u]}->{id_list[v]}"
        is_mst = idx_e < (n - 1)
        var_uv = max(0.0, pinv[u][u] + pinv[v][v] - 2.0 * pinv[u][v])
        if info.get("bridge_recommended"):
            bridge_flagged.append(edge_id)
        edges_out.append(
            {
                "edge_id": edge_id,
                "from_id": id_list[u],
                "to_id": id_list[v],
                "role": "spanning_tree" if is_mst else "cycle_closure",
                "similarity": info["similarity"],
                "expected_sigma_kcal_mol": info["expected_sigma_kcal_mol"],
                "predicted_mle_edge_err_kcal_mol": round(math.sqrt(var_uv), 4),
                "perturbed_heavy_atoms": info.get("perturbed_heavy_atoms"),
                "delta_formal_charge": info.get("delta_formal_charge", 0),
                "bridge_recommended": bool(info.get("bridge_recommended", False)),
            }
        )

    cyclomatic_number = len(selected) - n + 1
    return {
        "schema": PERTURBATION_GRAPH_SCHEMA,
        "ok": True,
        "objective": obj_norm,
        "n_ligands": n,
        "n_edges": len(selected),
        "edge_budget": budget,
        "cyclomatic_number": cyclomatic_number,
        "min_degree": min(degrees),
        "max_degree": max(degrees),
        "all_nodes_in_cycles": bool(min(degrees) >= 2) if n >= 3 else False,
        "mst_trace_l_pinv": round(mst_trace, 6),
        "trace_l_pinv": round(final_trace, 6),
        "trace_variance_reduction_pct": round(
            100.0 * (mst_trace - final_trace) / max(mst_trace, 1e-12), 2
        ),
        "mst_logdet_star": round(mst_logdet, 6),
        "logdet_star": round(final_logdet, 6),
        "logdet_gain": round(final_logdet - mst_logdet, 6),
        "max_pair_mle_err_kcal_mol": round(max_pair_err, 4),
        "worst_ligand_pair": worst_pair,
        "per_ligand_mle_err_kcal_mol": per_ligand_err,
        "bridge_recommended_edges": bridge_flagged,
        "edges": edges_out,
    }


# ---------------------------------------------------------------------------
# Full 3D Automatic Bridge-Molecule Generation (ConstrainedEmbed) & 2-Hop MLE
# ---------------------------------------------------------------------------


def _count_pocket_clashes(
    mol_3d: Any,
    receptor_pdb: str | Path | None,
    clash_cutoff_A: float = 1.6,
) -> int | None:
    if receptor_pdb is None or not Path(receptor_pdb).is_file():
        return None
    prot_heavy: list[tuple[float, float, float]] = []
    for line in Path(receptor_pdb).read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith("ATOM  "):
            continue
        aname = line[12:16].strip().upper()
        if aname.startswith("H"):
            continue
        try:
            prot_heavy.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
        except ValueError:
            continue
    if not prot_heavy or mol_3d.GetNumConformers() == 0:
        return None
    conf = mol_3d.GetConformer()
    cut2 = float(clash_cutoff_A) ** 2
    clashes = 0
    for idx in range(mol_3d.GetNumAtoms()):
        atom = mol_3d.GetAtomWithIdx(idx)
        if atom.GetAtomicNum() <= 1:
            continue
        pos = conf.GetAtomPosition(idx)
        lx, ly, lz = float(pos.x), float(pos.y), float(pos.z)
        if any((lx - px) ** 2 + (ly - py) ** 2 + (lz - pz) ** 2 < cut2 for px, py, pz in prot_heavy):
            clashes += 1
    return clashes


def generate_3d_bridge_molecule(
    lig_a_sdf: str | Path,
    lig_b_sdf: str | Path,
    output_sdf: str | Path,
    *,
    from_id: str = "lig_a",
    to_id: str = "lig_b",
    bridge_smiles_override: str | None = None,
    receptor_pdb: str | Path | None = None,
    random_seed: int = 2026,
) -> dict[str, Any]:
    """Generate a 3D pose-aligned, explicit-H intermediate bridge molecule SDF via `ConstrainedEmbed`.

    Aligns the shared MCS core of the bridge molecule directly onto Ligand A's 3D binding pose
    using RDKit `AllChem.ConstrainedEmbed` (falling back to ETKDGv3 + exact MCS 3D alignment
    if constrained embedding fails), optimizes non-core substituents with MMFF94s/UFF, checks
    optional receptor clashes, and writes a sanitized explicit-H 3D `.sdf`.
    """
    try:
        Chem = importlib.import_module("rdkit.Chem")
        AllChem = importlib.import_module("rdkit.Chem.AllChem")
        rdFMCS = importlib.import_module("rdkit.Chem.rdFMCS")
        rdMolAlign = importlib.import_module("rdkit.Chem.rdMolAlign")
    except Exception as exc:
        return {
            "schema": BRIDGE_3D_SCHEMA,
            "ok": False,
            "error": f"rdkit_unavailable:{exc}",
        }

    from prism.physics_readout import preflight_fep_edge_and_suggest_bridge, sanitize_ligand_sdf

    src_a = Path(lig_a_sdf).expanduser().resolve()
    src_b = Path(lig_b_sdf).expanduser().resolve()
    out_p = Path(output_sdf).expanduser().resolve()

    def _read_3d(path: Path) -> Any | None:
        suf = path.suffix.lower()
        if suf in {".sdf", ".sd", ".mol"}:
            suppl = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
            return next((m for m in suppl if m is not None), None)
        if suf == ".mol2":
            return Chem.MolFromMol2File(str(path), removeHs=False, sanitize=True)
        return None

    mol_a_h = _read_3d(src_a)
    mol_b_h = _read_3d(src_b)
    if mol_a_h is None or mol_b_h is None:
        return {
            "schema": BRIDGE_3D_SCHEMA,
            "ok": False,
            "error": "failed_to_load_3d_ligands",
        }
    if mol_a_h.GetNumConformers() == 0:
        return {
            "schema": BRIDGE_3D_SCHEMA,
            "ok": False,
            "error": "ligand_a_missing_3d_conformer",
        }

    preflight = preflight_fep_edge_and_suggest_bridge(
        src_a,
        src_b,
        from_id=from_id,
        to_id=to_id,
        receptor_pdb=receptor_pdb,
        max_perturbed_heavy=0,  # allow explicit bridge synthesis even on moderate edges when requested
    )
    bridge_smi = bridge_smiles_override or preflight.get("bridge_molecule_smiles")
    if not bridge_smi:
        return {
            "schema": BRIDGE_3D_SCHEMA,
            "ok": False,
            "error": "no_distinct_bridge_smiles_generated",
            "preflight": preflight,
        }

    bridge_no_h = Chem.MolFromSmiles(str(bridge_smi))
    if bridge_no_h is None:
        return {
            "schema": BRIDGE_3D_SCHEMA,
            "ok": False,
            "error": f"invalid_bridge_smiles:{bridge_smi}",
        }

    # Build 3D reference core from Ligand A's coordinates matched to the bridge molecule
    mol_a_no_h = Chem.RemoveHs(mol_a_h)
    mcs_ab = rdFMCS.FindMCS(
        [mol_a_no_h, bridge_no_h],
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        timeout=5,
    )
    if not mcs_ab or mcs_ab.numAtoms < 3:
        return {
            "schema": BRIDGE_3D_SCHEMA,
            "ok": False,
            "error": "insufficient_mcs_for_3d_alignment",
            "bridge_smiles": bridge_smi,
        }

    core_smarts = Chem.MolFromSmarts(mcs_ab.smartsString)
    match_a = list(mol_a_no_h.GetSubstructMatch(core_smarts))
    match_br = list(bridge_no_h.GetSubstructMatch(core_smarts))
    if not match_a or len(match_a) != len(match_br):
        return {
            "schema": BRIDGE_3D_SCHEMA,
            "ok": False,
            "error": "mcs_substruct_match_failed",
        }

    # Extract 3D sub-molecule of the matched core from Ligand A for ConstrainedEmbed
    rw_core = Chem.RWMol(mol_a_no_h)
    keep_set = set(match_a)
    for idx in sorted(range(mol_a_no_h.GetNumAtoms()), reverse=True):
        if idx not in keep_set:
            rw_core.RemoveAtom(idx)
    core_3d = rw_core.GetMol()
    try:
        Chem.SanitizeMol(core_3d)
    except Exception:
        core_3d = None

    bridge_h = Chem.AddHs(bridge_no_h)
    bridge_id = f"bridge_{from_id}_{to_id}"
    bridge_h.SetProp("_Name", bridge_id)

    embed_method = "constrained_embed"
    aligned_rmsd_A: float | None = None
    embedded = False

    if core_3d is not None and bridge_h.HasSubstructMatch(core_3d):
        try:
            bridge_embedded = AllChem.ConstrainedEmbed(
                bridge_h,
                core_3d,
                useTethers=True,
                randomseed=int(random_seed),
            )
            bridge_h = bridge_embedded
            bridge_h.SetProp("_Name", bridge_id)
            if bridge_h.HasProp("EmbedRMS"):
                aligned_rmsd_A = float(bridge_h.GetProp("EmbedRMS"))
            embedded = True
        except Exception:
            embedded = False

    if not embedded:
        embed_method = "etkdg_mcs_kabsch_align"
        params = AllChem.ETKDGv3()
        params.randomSeed = int(random_seed)
        rc = AllChem.EmbedMolecule(bridge_h, params)
        if rc != 0:
            rc = AllChem.EmbedMolecule(bridge_h, randomSeed=int(random_seed), useRandomCoords=True)
        if rc != 0:
            return {
                "schema": BRIDGE_3D_SCHEMA,
                "ok": False,
                "error": "rdkit_3d_embedding_failed",
                "bridge_smiles": bridge_smi,
            }
        try:
            AllChem.MMFFOptimizeMolecule(bridge_h, maxIters=200)
        except Exception:
            AllChem.UFFOptimizeMolecule(bridge_h, maxIters=200)
        atom_map = list(zip(match_br, match_a, strict=True))
        aligned_rmsd_A = float(rdMolAlign.AlignMol(bridge_h, mol_a_no_h, atomMap=atom_map))

    # Recompute exact symmetry-aware heavy-atom MCS RMSD between embedded bridge and Ligand A
    conf_br = bridge_h.GetConformer()
    conf_a = mol_a_no_h.GetConformer()
    sym_matches = list(bridge_no_h.GetSubstructMatches(core_smarts, uniquify=False))[:64]
    if not sym_matches:
        sym_matches = [tuple(match_br)]
    best_rmsd = float("inf")
    for cand_match in sym_matches:
        if len(cand_match) != len(match_a):
            continue
        sq_sum = 0.0
        for bi, ai in zip(cand_match, match_a, strict=True):
            pb = conf_br.GetAtomPosition(bi)
            pa = conf_a.GetAtomPosition(ai)
            sq_sum += (pb.x - pa.x) ** 2 + (pb.y - pa.y) ** 2 + (pb.z - pa.z) ** 2
        cand_rmsd = math.sqrt(sq_sum / float(len(match_a)))
        if cand_rmsd < best_rmsd:
            best_rmsd = cand_rmsd
    mcs_rmsd_A = best_rmsd if math.isfinite(best_rmsd) else 0.0

    out_p.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(out_p))
    writer.write(bridge_h)
    writer.close()

    san = sanitize_ligand_sdf(out_p, out_p, fallback_name="BRG")
    clashes = _count_pocket_clashes(bridge_h, receptor_pdb)

    return {
        "schema": BRIDGE_3D_SCHEMA,
        "ok": True,
        "bridge_id": bridge_id,
        "from_id": str(from_id),
        "to_id": str(to_id),
        "bridge_smiles": str(bridge_smi),
        "output_sdf": str(out_p),
        "output_sha256": san["output_sha256"],
        "embed_method": embed_method,
        "mcs_heavy_atoms": len(match_br),
        "bridge_total_atoms": san["total_atoms"],
        "bridge_hydrogen_count": san["hydrogen_count"],
        "is_3d": san["is_3d"],
        "z_spread_A": san["z_spread"],
        "mcs_core_rmsd_A": round(mcs_rmsd_A, 4),
        "embed_rmsd_A": round(aligned_rmsd_A, 4) if aligned_rmsd_A is not None else None,
        "receptor_steric_clashes": clashes,
        "hop_edges": [
            {"from_id": str(from_id), "to_id": bridge_id, "hop": 1},
            {"from_id": bridge_id, "to_id": str(to_id), "hop": 2},
        ],
    }


def reconcile_bridge_split_edges(
    edges: Sequence[Mapping[str, Any]],
    *,
    bridge_ids: Sequence[str] = (),
    target_pairs: Sequence[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Reconcile 2-hop bridge-split edges (and any closed-cycle context) via exact MLE covariance.

    Marginalizes out virtual `bridge_ids` cleanly while preserving exact covariance propagation
    `Var(G_B - G_A) = Sigma_AA + Sigma_BB - 2 * Sigma_AB`.
    """
    bridge_set = {str(b).strip() for b in bridge_ids if str(b).strip()}
    valid: list[tuple[str, str, float, float]] = []
    ligs_set: set[str] = set()
    for e in edges:
        fa = str(e.get("from_id") or e.get("ligand_a") or "").strip()
        fb = str(e.get("to_id") or e.get("ligand_b") or "").strip()
        ddg = e.get("pred_ddg_kcal_mol", e.get("ddg_kcal_mol"))
        err = e.get("pred_ddg_err_kcal_mol", e.get("ddg_err_kcal_mol", 0.15))
        if not fa or not fb or ddg is None:
            continue
        ddg_f = float(ddg)
        err_f = max(0.05, float(err) if err is not None else 0.15)
        if not (math.isfinite(ddg_f) and math.isfinite(err_f)):
            continue
        valid.append((fa, fb, ddg_f, err_f))
        ligs_set.add(fa)
        ligs_set.add(fb)

    ligands = sorted(ligs_set)
    n = len(ligands)
    if n < 2 or not valid:
        return {"schema": BRIDGE_RECONCILE_SCHEMA, "ok": False, "error": "insufficient_edges"}

    idx = {lid: i for i, lid in enumerate(ligands)}
    L = [[0.0] * n for _ in range(n)]
    b = [0.0] * n
    for fa, fb, ddg, err in valid:
        u, v = idx[fa], idx[fb]
        w = 1.0 / (err * err)
        L[u][u] += w
        L[v][v] += w
        L[u][v] -= w
        L[v][u] -= w
        b[u] -= w * ddg
        b[v] += w * ddg

    try:
        cov = _invert_augmented_laplacian(L)
    except ValueError:
        return {
            "schema": BRIDGE_RECONCILE_SCHEMA,
            "ok": False,
            "error": "disconnected_edge_graph",
        }
    g = [sum(cov[r][c] * b[c] for c in range(n)) for r in range(n)]
    real_ligands = [lid for lid in ligands if lid not in bridge_set]
    real_indices = [idx[lid] for lid in real_ligands]
    n_real = len(real_indices)
    real_mean = sum(g[i] for i in real_indices) / float(max(1, n_real))

    # Exact gauge-projected variance of (g_i - mean_{j in R} g_j) marginalizing out virtual bridge nodes:
    # Var(c^T g) = c^T Sigma c where c_i = 1 - 1/|R| and c_j = -1/|R| for j in R \ {i}, 0 on virtual nodes.
    inv_r = 1.0 / float(max(1, n_real))
    mean_row_real = {
        i: sum(cov[i][j] for j in real_indices) * inv_r for i in real_indices
    }
    mean_all_real = (
        sum(cov[r1][r2] for r1 in real_indices for r2 in real_indices) * (inv_r * inv_r)
        if n_real > 0
        else 0.0
    )

    lig_out: dict[str, dict[str, Any]] = {}
    for lid in real_ligands:
        i = idx[lid]
        var_gauge = max(0.0, cov[i][i] - 2.0 * mean_row_real[i] + mean_all_real) if n_real > 1 else 0.0
        lig_out[lid] = {
            "dg_mle_kcal_mol": round(g[i] - real_mean, 4),
            "dg_mle_err_kcal_mol": round(math.sqrt(var_gauge), 4),
        }

    # Resolve target pairs: default to pairs bridged through any node in bridge_set
    resolved_pairs: list[tuple[str, str]] = []
    if target_pairs:
        resolved_pairs = [(str(a), str(b_)) for a, b_ in target_pairs if str(a) in idx and str(b_) in idx]
    else:
        for b_id in sorted(bridge_set):
            neighbors = sorted(
                {fb if fa == b_id else fa for fa, fb, _, _ in valid if b_id in {fa, fb}} - bridge_set
            )
            for i_n in range(len(neighbors)):
                for j_n in range(i_n + 1, len(neighbors)):
                    pair = (neighbors[i_n], neighbors[j_n])
                    if pair not in resolved_pairs:
                        resolved_pairs.append(pair)

    reconciled_pairs: list[dict[str, Any]] = []
    for a, b_id in resolved_pairs:
        ia, ib = idx[a], idx[b_id]
        ddg_ab = g[ib] - g[ia]
        var_ab = max(0.0, cov[ia][ia] + cov[ib][ib] - 2.0 * cov[ia][ib])
        reconciled_pairs.append(
            {
                "edge": f"{a}->{b_id}",
                "from_id": a,
                "to_id": b_id,
                "mle_ddg_kcal_mol": round(ddg_ab, 4),
                "mle_err_kcal_mol": round(math.sqrt(var_ab), 4),
            }
        )

    chi2 = 0.0
    for fa, fb, ddg, err in valid:
        res = (g[idx[fb]] - g[idx[fa]]) - ddg
        chi2 += (res / err) ** 2
    dof = max(1, len(valid) - (n - 1))

    return {
        "schema": BRIDGE_RECONCILE_SCHEMA,
        "ok": True,
        "n_real_ligands": len(real_ligands),
        "n_bridge_nodes_marginalized": len(bridge_set & ligs_set),
        "bridge_ids": sorted(bridge_set & ligs_set),
        "n_edges": len(valid),
        "chi2": round(chi2, 4),
        "reduced_chi2": round(chi2 / dof, 4),
        "real_ligands": lig_out,
        "reconciled_pairs": reconciled_pairs,
    }
