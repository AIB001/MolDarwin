"""Stream requested FEP coordinates to catch transient contacts missed by final GRO files."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

from prism.zinc import ZincSite, _geometry, coordination_intact


def _require(ok, detail):
    if not ok:
        raise ValueError("Production trajectory: " + detail)


def _identities(rows, polar, zinc):
    """Resolve one-based ligand indices and structural site identities before opening XTC."""
    water_h, water_o, others, cutoffs, donors, metals = [], [], [], [], {}, []
    site = ZincSite(**zinc["site"]) if zinc else None
    labels = site.donors() if site else []
    for i, row in enumerate(rows):
        res = row[5:10].strip()
        atom = row[10:15].strip().upper().lstrip(b"0123456789")
        if res in (b"HOH", b"WAT", b"SOL"):
            if polar and atom.startswith(b"H"):
                water_h.append(i)
            elif site and atom.startswith(b"O"):
                water_o.append(i)
        elif site and res == atom == b"ZN":
            _require(int(row[:5]) == site.metal, "wrong zinc residue")
            metals.append(i)
        elif site and atom.startswith((b"N", b"O", b"S")):
            key = (int(row[:5]), atom.decode("ascii"))
            if key in labels:
                _require(key not in donors, "ambiguous donor identity")
                donors[key] = i
            else:
                others.append(i)
                cutoffs.append(2.8 if atom.startswith(b"S") else 2.6)
    for index in polar:
        _require(1 <= index <= len(rows), "invalid polar site index")
        row = rows[index - 1]
        _require(row[5:10].strip() in (b"HYB", b"LIG", b"LIG_1")
                 and row[10:15].strip().upper().lstrip(b"0123456789").startswith(b"H"),
                 "unexpected ligand order")
    if polar:
        _require(water_h, "no explicit water hydrogens")
    if site:
        _require(len(metals) == 1 and len(donors) == 4 and water_o, "missing structural site or solvent")
    return water_h, water_o, others, cutoffs, [donors[label] for label in labels], metals


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def audit_trajectory(window: Path, raw: dict, polar: list[int], zinc: dict | None) -> dict:
    """Check the actual step grid, box, final coordinates and sampled geometry.

    Native windows use zero initial time and step. Coordinates and cell vectors
    from libmdaxdr are in nm. All distances returned here are in angstroms.
    """
    stride = int(raw["nstxout-compressed"])
    steps = int(raw["nsteps"])
    dt = float(raw["dt"])
    _require(0 < stride <= steps and math.isfinite(dt) and dt > 0, "invalid sampling interval")
    _require(raw.get("compressed-x-grps", "").lower() in ("", "system"), "expected full-system XTC")
    xtc = window / "prod.xtc"
    _require(xtc.is_file() and xtc.stat().st_size, f"missing {xtc}")
    try:
        import numpy as np
        from MDAnalysis.lib.distances import distance_array, minimize_vectors
        from MDAnalysis.lib.formats.libmdaxdr import XTCFile
        from MDAnalysis.lib.mdamath import triclinic_box
    except ImportError as exc:
        raise ValueError("Production trajectory validation requires NumPy and MDAnalysis with XTC support") from exc

    gro = (window / "prod.gro").read_bytes().splitlines()
    _require(len(gro) >= 4 and len(gro) == int(gro[1]) + 3, "invalid final GRO atom count")
    atoms = gro[2:-1]
    h, o, other, limits, sites, metals = _identities(atoms, polar, zinc)
    hw, ow, other, sites = (np.asarray(idx, dtype=np.intp) for idx in (h, o, other, sites))
    limits = np.asarray(limits)
    info = {"stride_steps": stride, "interval_ps": dt * stride, "frames": 0, "final_frame_checked": False}
    overlaps = definite = borderline = 0
    best = None
    requested = float(raw.get("compressed-x-precision", 1000.0))
    _require(math.isfinite(requested) and requested > 0, "invalid requested precision")
    # XTC stores nine or fewer atoms as uncompressed floats. Above that size,
    # each endpoint of a separation can round by half a tick per component.
    precision = None
    distance_error = 0.0
    distances, orders, waters = [], [], []
    bad, intrusions = [], []
    start = xtc.stat()

    def near(indices, centre, radius):
        # In a GROMACS reduced triclinic box a.z and b.z are zero. This lower
        # bound cannot discard a contact, even across a slanted periodic face.
        dz = coords[indices, 2] - centre[2]
        mask = abs(dz - height * np.rint(dz / height)) <= radius + 0.01
        selected = indices[mask]
        return selected, distance_array(centre[None], coords[selected], box=box)[0]

    with XTCFile(str(xtc)) as stream:
        for frame in stream:
            index = info["frames"]
            step = stride * index
            _require(frame.step == step and step <= steps
                     and math.isclose(float(frame.time), dt * step, rel_tol=2e-7, abs_tol=1e-4),
                     f"wrong step or time at frame {index}")
            _require(frame.x.shape == (len(atoms), 3) and np.isfinite(frame.x).all(), "invalid XTC coordinate array")
            if len(atoms) > 9:
                observed = float(frame.prec)
                _require(math.isfinite(observed) and observed > 0
                         and math.isclose(observed, requested, rel_tol=1e-6), "XTC precision mismatch")
                if precision is None:
                    precision = observed
                    distance_error = math.sqrt(3.0) * 10.0 / precision
                _require(precision == observed, "inconsistent XTC precision")
            matrix = frame.box * 10.0
            _require(np.isfinite(matrix).all() and (matrix.diagonal() > 0).all()
                     and not np.triu(matrix, 1).any(), "invalid periodic cell")
            height = float(matrix[2, 2])
            box = triclinic_box(*matrix)
            _require(np.isfinite(box).all() and (box > 0).all(), "invalid box angles")
            coords = frame.x * 10.0
            if polar:
                for ligand_index in polar:
                    ids, d = near(hw, coords[ligand_index - 1], 1.1 + distance_error)
                    hit = d < 1.1
                    definite += int((d + distance_error < 1.1).sum())
                    borderline += int((abs(d - 1.1) <= distance_error).sum())
                    if hit.any():
                        overlaps += int(hit.sum())
                        j = d.argmin()
                        if best is None or d[j] < best["distance_A"]:
                            best = dict(ligand_index=ligand_index, water_index=int(ids[j] + 1),
                                        distance_A=float(d[j]), step=step, time_ps=step * dt)
            if zinc:
                centre = coords[metals[0]]
                vectors = minimize_vectors(coords[sites] - centre, box)
                lengths, _, order = _geometry((0, 0, 0), vectors)
                _, dw = near(ow, centre, 6.0)
                if not dw.size or dw.min() > 6.0:
                    dw = distance_array(centre[None], coords[ow], box=box)[0]
                nearest = float(dw.min())
                extra = int((dw <= 2.6).sum())
                if other.size:
                    extra += int((distance_array(centre[None], coords[other], box=box)[0] <= limits).sum())
                if not coordination_intact(lengths, order, extra):
                    bad.append(dict(step=step, time_ps=dt * step, distances_A=lengths, tetrahedrality=order,
                                    extra_donors=extra))
                if nearest < 3.0:
                    intrusions.append(dict(step=step, time_ps=dt * step, distance_A=nearest))
                distances.append(lengths)
                orders.append(order)
                waters.append(nearest)
            if step == steps:
                # Compare every atom, allowing for the quantization of both files.
                data = b"".join(row[20:44] for row in atoms)
                _require(len(data) == len(atoms) * 24, "invalid final coordinates")
                end = np.frombuffer(data, dtype="S8").astype(float).reshape(-1, 3) * 10.0
                cell = np.array(gro[-1].split(), dtype=float) * 10.0
                _require(cell.size in (3, 9), "invalid final cell")
                cell = np.diag(cell) if cell.size == 3 else cell[[0, 3, 4, 5, 1, 6, 7, 8, 2]].reshape(3, 3)
                _require(np.allclose(cell, matrix, rtol=1e-6, atol=0.0001), "final cell mismatch")
                _require(np.isfinite(end).all(), "nonfinite GRO coordinate")
                # Use the reference cell to image coordinates when comparing
                # against the rounded box vectors recorded in the GRO.
                delta = minimize_vectors(end - coords, triclinic_box(*cell))
                error = float(np.linalg.norm(delta, axis=1).max())
                _require(error < math.sqrt(3.0) * 0.005 + distance_error / 2 + 0.005, "final XTC and GRO disagree")
                info.update(final_frame_checked=True, final_max_delta_A=error)
            info["frames"] += 1
    _require(info["frames"] == steps // stride + 1, "missing production frames")
    info["sha256"] = _digest(xtc)
    after = xtc.stat()
    _require((start.st_ino, start.st_size, start.st_mtime_ns) ==
             (after.st_ino, after.st_size, after.st_mtime_ns), "trajectory changed during readout")
    info.update(precision_per_nm=precision, pair_rounding_bound_A=distance_error)
    if polar:
        # Keep the observed threshold unchanged. Report all pairs in the
        # rounding band on either side, including possible missed contacts.
        info.update(polar_overlap_count=overlaps, polar_below_even_with_rounding=definite,
                    polar_in_rounding_band=borderline)
        if best:
            info["closest_overlap"] = best
    if zinc:
        info["zinc"] = {
            "distance_min_A": np.min(distances, axis=0).tolist(),
            "distance_median_A": np.median(distances, axis=0).tolist(),
            "distance_max_A": np.max(distances, axis=0).tolist(),
            "min_tetrahedrality": min(orders), "min_water_oxygen_A": min(waters),
            "water_below_3A_frames": len(intrusions), "first_water_events": intrusions[:5],
            "invalid_frames": len(bad), "first_failures": bad[:5],
        }
    return info

