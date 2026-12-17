"""Render the correct rank option for the GROMACS binary on the execution host."""

import re


def portable_mdrun(script: str, *, assigned_binary: bool = False) -> str:
    """Use -ntmpi only for thread-MPI. External MPI controls its own ranks."""
    if " -ntmpi 1 -ntomp" not in script:
        return script
    anchor = r"^GMX=.*$" if assigned_binary else r"^(?:[ \t]*set -euo pipefail|# module load gromacs/.*)$"
    at = re.search(anchor, script, re.M)
    if not at:
        raise ValueError("No GROMACS initialization in generated script")
    command = '"$GMX"' if assigned_binary else "gmx"
    setup = (
        "\nPRISM_RANK_ARGS=''\n"
        f"if {command} --version 2>&1 | grep -Ei '^MPI library:[[:space:]]*thread[-_ ]mpi' >/dev/null; then\n"
        "    PRISM_RANK_ARGS='-ntmpi 1'\n"
        "fi"
    )
    script = script[:at.end()] + setup + script[at.end():]
    return script.replace(" -ntmpi 1 -ntomp", " ${PRISM_RANK_ARGS} -ntomp")
