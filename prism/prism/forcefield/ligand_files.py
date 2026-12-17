"""Format-aware ligand normalization and checks on emitted GROMACS files."""

import math
import json
import re
from pathlib import Path


def _replace_field(line, index, value):
    fields = list(re.finditer(r"\S+", line.partition(";")[0]))
    if len(fields) <= index:
        raise ValueError(f"Incomplete ligand topology row: {line.rstrip()}")
    column = fields[index]
    return line[:column.start()] + value + line[column.end():]


def rename_topology(text, residue="LIG"):
    """Rewrite molecule and residue fields only. Atom names and types are independent."""
    section = ""
    out = []
    for line in text.splitlines(keepends=True):
        content = line.partition(";")[0].strip()
        if content.startswith("["):
            section = content.strip("[] ").lower()
        elif content.startswith("#include"):
            line = re.sub(r'(["<])posre_[^">]*\.itp([">])', r'\1posre_LIG.itp\2', line)
        elif content and not content.startswith("#"):
            if section in {"moleculetype", "molecules"}:
                line = _replace_field(line, 0, residue)
            elif section == "atoms":
                line = _replace_field(line, 3, residue)
        out.append(line)
    return "".join(out)


def rename_gro(text, residue="LIG"):
    lines = text.splitlines(keepends=True)
    if len(residue) > 5 or len(lines) < 4 or int(lines[1]) != len(lines) - 3:
        raise ValueError("Expected a complete GRO and a residue id of at most five characters")
    for i in range(2, len(lines) - 1):
        if len(lines[i].rstrip()) < 44:
            raise ValueError("Incomplete GRO coordinate record")
        lines[i] = f"{lines[i][:5]}{residue:<5}{lines[i][10:]}"
    return "".join(lines)


def atom_rows(text):
    section = ""
    rows = []
    for idx, line in enumerate(text.splitlines()):
        content = line.partition(";")[0].strip()
        if content.startswith("["):
            section = content.strip("[] ").lower()
        elif section == "atoms" and content and not content.startswith("#"):
            cols = content.split()
            if len(cols) < 7 or int(cols[0]) != len(rows) + 1 or not math.isfinite(float(cols[6])):
                raise ValueError(f"Invalid or unordered ligand atom record at line {idx + 1}")
            rows.append((idx, cols))
    if not rows:
        raise ValueError("No ligand [ atoms ] section")
    return rows


def normalize_roundoff(file, expected, tolerance=0.001):
    """Correct only a small rounding residual. A large error invalidates the file."""
    file = Path(file)
    text = file.read_text()
    lines = text.splitlines(keepends=True)
    rows = atom_rows(text)
    charges = [float(row[6]) for _, row in rows]
    delta = expected - math.fsum(charges)
    if abs(delta) > tolerance + 1e-10:
        raise ValueError(f"Charge mismatch: expected {expected} e, found {expected - delta:.8f} e")
    if abs(delta) <= 1e-10:
        return
    major = max(range(len(charges)), key=lambda k: abs(charges[k]))
    idx = rows[major][0]
    lines[idx] = _replace_field(lines[idx], 6, f"{charges[major] + delta:.12g}")
    revised = "".join(lines)
    if abs(math.fsum(float(row[6]) for _, row in atom_rows(revised)) - expected) > 1e-8:
        raise ValueError("Failed to correct the rounding residual")
    file.write_text(revised)


def validate_amber_output(path, expected):
    """Check the files ACPYPE wrote independently of the requested tool arguments."""
    path = Path(path)
    rows = atom_rows((path / "LIG.itp").read_text())
    gro = (path / "LIG.gro").read_text().splitlines()
    if int(gro[1]) != len(rows) or len(gro) != len(rows) + 3:
        raise ValueError("GAFF coordinate and topology counts differ")
    total = 0.0
    types = set()
    for line in (path / "atomtypes_LIG.itp").read_text().splitlines():
        line = line.partition(";")[0].strip()
        if line and not line.startswith(("[", "#")):
            cols = line.split()
            if len(cols) < 6 or not all(math.isfinite(float(x)) and float(x) >= 0 for x in cols[-2:]):
                raise ValueError(f"Invalid GAFF atom type: {line}")
            types.add(cols[0])
    for (_, row), line in zip(rows, gro[2:-1]):
        if row[1] not in types or row[3] != "LIG" or row[4][:5] != line[10:15].strip():
            raise ValueError(f"GAFF atom name or type mismatch at index {row[0]}")
        if len(row) < 8 or not math.isfinite(float(row[7])) or float(row[7]) <= 0:
            raise ValueError(f"Invalid GAFF atom mass at index {row[0]}")
        if not all(math.isfinite(float(line[k:k + 8])) for k in (20, 28, 36)):
            raise ValueError(f"Invalid GAFF coordinate at index {row[0]}")
        total += float(row[6])
    if abs(total - expected) > 1e-4 + 1e-10:
        raise ValueError(f"GAFF charge mismatch: expected {expected} e, generated {total:.8f} e")



def synchronize_amber_charges(directory, *, resp=False):
    """Keep the optional OFF library and charged MOL2 consistent with ACPYPE.

    ACPYPE compensates a residual net charge after reading the AMBER topology.
    Preserve the original lookup input under a distinct name in the bundle.
    Charge replacement may also be requested after a validated RESP transfer.
    """
    root = Path(directory)
    table = [cols for _, cols in atom_rows((root / "LIG.itp").read_text())]
    q = [float(row[6]) for row in table]
    total = math.fsum(q)
    if abs(total - round(total)) > 1e-4 + 1e-10:
        raise ValueError(f"Invalid effective ligand charge {total}")
    top = root / "LIG.top"
    if top.exists():
        text = top.read_text()
        if re.search(r"(?im)^\s*\[\s*atoms\s*\]", text):
            peer = [row for _, row in atom_rows(text)]
            if len(table) != len(peer) or any(
                a[:6] != b[:6] or float(a[6]) != float(b[6]) for a, b in zip(table, peer)
            ):
                raise ValueError("Charges or identities differ between the ligand ITP and TOP")
    file = root / "ligand.mol2"
    lines = file.read_text().splitlines(keepends=True)
    atom = False
    indices = []
    for i, line in enumerate(lines):
        if line.strip().startswith("@<TRIPOS>"):
            atom = line.strip() == "@<TRIPOS>ATOM"
        elif atom and line.strip() and not line.lstrip().startswith("#"):
            indices.append(i)
    if len(indices) != len(table):
        raise ValueError("Charged MOL2 and ITP atom counts differ")
    raw = []
    for (j, row), idx in zip(enumerate(table), indices):
        fields = lines[idx].split()
        if (len(fields) < 9 or int(fields[0]) != j + 1 or fields[1].upper() != row[4].upper()
                or fields[5] != row[1] or not math.isfinite(float(fields[8]))):
            raise ValueError(f"Changed Amber MOL2 atom identity at {j + 1}")
        raw.append(float(fields[8]))
        lines[idx] = _replace_field(lines[idx], 8, row[6])
    adjustments = [a - b for a, b in zip(q, raw)]
    if not resp and (abs(math.fsum(raw) - round(total)) > 0.0100001
                     or math.fsum(map(abs, adjustments)) > 0.0100001):
        raise ValueError("Excessive charge change during GAFF conversion")
    if resp:
        first = next(i for i, line in enumerate(lines) if line.strip() == "@<TRIPOS>MOLECULE")
        lines[first + 4] = "RESP\n"
    else:
        original = root / "ligand.source.mol2"
        original.write_bytes(file.read_bytes())
    file.write_text("".join(lines))
    for lib in root.glob("*.lib"):
        lines = lib.read_text().splitlines(keepends=True)
        entries = [i for i, line in enumerate(lines) if line.startswith("!entry.") and ".unit.atoms table " in line]
        if len(entries) != 1:
            raise ValueError("Unrecognized Amber OFF library layout")
        first = entries[0] + 1
        end = next((i for i in range(first, len(lines)) if lines[i].startswith("!")), len(lines))
        if end - first != len(table):
            raise ValueError("Ligand OFF library and ITP counts differ")
        for idx, row in enumerate(table, first):
            fields = lines[idx].split()
            if (len(fields) != 8 or fields[0].strip('"').upper() != row[4].upper()
                    or fields[1].strip('"') != row[1] or int(fields[5]) != int(row[0])):
                raise ValueError("Ligand OFF library and ITP atom identities differ")
            lines[idx] = _replace_field(lines[idx], 7, row[6])
        lib.write_text("".join(lines))
    report = dict(source_total_e=math.fsum(raw), effective_total_e=total, resp=resp,
                  corrections_e={i: d for i, d in enumerate(adjustments, 1) if abs(d) > 1.e-10})
    filename = "resp_charges.json" if resp else "amber_charges.json"
    (root / filename).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
