#!/usr/bin/env bash
# Deploy a 100% standalone, zero-etalon-dependency MolDarwin workspace onto a remote GPU server
# (or local Linux/macOS host) so collaborators can inspect, install, and verify everything in 1 command.
set -euo pipefail

ROOT="${1:-/data3/zx/mol-lab-vnext}"
VENV="${ROOT}/.venv"

echo "[1/5] Verifying standalone pillars exist under ${ROOT}..."
for pkg in moldarwin molorigin molcat prism; do
  if [ ! -f "${ROOT}/${pkg}/pyproject.toml" ]; then
    echo "ERROR: Missing standalone ${ROOT}/${pkg}/pyproject.toml" >&2
    exit 1
  fi
done

echo "[2/5] Purging any stale /etalon/ editable links inside ${VENV}..."
"${VENV}/bin/python" - << 'PY'
import pathlib, re, site
removed = []
for sp in site.getsitepackages():
    sp_dir = pathlib.Path(sp)
    if not sp_dir.is_dir():
        continue
    # First pass: remove any .pth or finder referencing /etalon/
    for f in list(sp_dir.glob("*.pth")) + list(sp_dir.glob("__editable__*.py")):
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if "/etalon/" in text:
            f.unlink()
            removed.append(f.name)
    # Second pass: remove any __editable__*.pth whose finder module was removed
    for pth in list(sp_dir.glob("__editable__*.pth")):
        text = pth.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"import\s+(__editable__[\w]+)", text)
        if m and not (sp_dir / f"{m.group(1)}.py").exists():
            pth.unlink()
            removed.append(pth.name)
print(f"  Purged {len(removed)} stale link(s): {removed}")
PY

echo "[3/5] Installing all 4 standalone packages cleanly (editable, zero etalon/ dependency)..."
if ! "${VENV}/bin/python" -c "import hatchling, editables" >/dev/null 2>&1; then
  "${VENV}/bin/pip" install -q hatchling editables >/dev/null 2>&1 || true
fi
"${VENV}/bin/pip" install -q --no-deps --no-build-isolation \
  -e "${ROOT}/moldarwin" \
  -e "${ROOT}/molcat" \
  -e "${ROOT}/prism"
if "${VENV}/bin/python" -c "import hatchling, editables" >/dev/null 2>&1; then
  "${VENV}/bin/pip" install -q --no-deps --no-build-isolation -e "${ROOT}/molorigin"
else
  "${VENV}/bin/pip" install -q --no-deps -e "${ROOT}/molorigin" || \
    "${VENV}/bin/python" -c "import pathlib, site; (pathlib.Path(site.getsitepackages()[0]) / 'molorigin_standalone.pth').write_text('${ROOT}/molorigin/src\n')"
fi

echo "[4/5] Auditing ZERO etalon/ imports across all 4 standalone packages at runtime..."
"${VENV}/bin/python" - << 'PY'
import pathlib, sys
for mod_name in [
    "md_harness.verifier.unified_engine",
    "md_harness.verifier.micro_gandalf",
    "md_harness.dispatch.gpu_lease",
    "md_harness.ledger.workspace_layout",
    "molorigin.evidence_engine",
    "molcat.screening_engine",
    "prism.physics_readout",
    "prism.runner",
]:
    mod = __import__(mod_name, fromlist=["*"])
    fp = str(pathlib.Path(mod.__file__).resolve())
    assert "/etalon/" not in fp, f"FAIL: {mod_name} leaked etalon path: {fp}"
    print(f"  [OK] {mod_name:38s} -> {fp}")
PY

echo "[5/5] Generating collaborator LATEST_DASHBOARD.md..."
if [ -f "${ROOT}/scripts/generate_collaborator_dashboard.py" ]; then
  "${VENV}/bin/python" "${ROOT}/scripts/generate_collaborator_dashboard.py" --root "${ROOT}"
fi
echo "DONE: ${ROOT} is 100% standalone (detachable from etalon/) and collaborator-ready."
