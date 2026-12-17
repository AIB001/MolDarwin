"""Soluble-system NPT restraint taper for the native GROMACS driver.

Keep the total equilibration duration fixed. Scale only preprocessed type 1
positional force constants, which can be literals in a generated include.
The production topology is always the original, with restraints disabled.
"""

from __future__ import annotations

import re
from pathlib import Path


def _one(mdp: str, name: str) -> str:
    hits = re.findall(rf"^[ \t]*{name}[ \t]*=[ \t]*([^;\n]*)", mdp, re.I | re.M)
    if len(hits) != 1:
        raise ValueError(f"Expected one NPT {name} setting")
    return hits[0].strip()


def write_release_stages(root: Path) -> dict[str, int]:
    """Generate a 50/25/25 duration split with 100/25/5 percent of original force."""
    source = (root / "npt.mdp").read_text(encoding="utf-8")
    steps = int(_one(source, "nsteps"))
    if steps < 4:
        raise ValueError("Restraint taper requires at least four NPT steps")
    flags = _one(source, "define").split()
    if "-DPOSRES" not in flags or "-DPOSRES_WATER" in flags:
        raise ValueError("Restraint taper requires solute-only -DPOSRES")
    if re.search(r"(?im)^[ \t]*gen[-_]vel[ \t]*=[ \t]*yes\b", source):
        raise ValueError("Cannot redraw velocities during a restraint taper")
    if re.search(r"(?im)^[ \t]*pcoupl[ \t]*=[ \t]*no\b", source):
        raise ValueError("The NPT restraint taper requires pressure coupling")
    portion = steps // 4
    split = {"npt_hold": steps - 2 * portion, "npt_taper": portion, "npt_release": portion}
    for stage, n in split.items():
        fragment = re.sub(r"(?im)^[ \t]*nsteps[ \t]*=.*$", f"nsteps = {n}", source)
        if stage != "npt_hold":
            # The first stage expands all topology macros with grompp -pp.
            fragment = re.sub(r"(?im)^[ \t]*define[ \t]*=.*$", "", fragment)
            fragment = re.sub(r"(?im)^[ \t]*continuation[ \t]*=.*$", "", fragment)
            fragment = fragment.rstrip() + "\ncontinuation = yes\n"
        (root / f"{stage}.mdp").write_text(fragment, encoding="utf-8")
    (root / "scale_posres.awk").write_text(_SCALE, encoding="utf-8")
    return split


# Consume only the resolved GROMACS topology. Never edit the source ITPs or
# assume which heavy atoms belong to the ligand, protein, or cofactors.
_SCALE = r"""BEGIN {
    if (factor != 0.25 && factor != 0.05) exit 1
}
{
    data = $0
    sub(/;.*/, "", data)
    if (data ~ /^[ \t]*\[/) {
        posre = (tolower(data) ~ /^[ \t]*\[[ \t]*position_restraints[ \t]*\][ \t]*$/)
    } else if (posre && data !~ /^[ \t]*$/) {
        $0 = data
        if (NF != 5 || $1 !~ /^[0-9]+$/ || $2 != 1) exit 2
        for (i = 3; i <= 5; i++) {
            if ($i !~ /^([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?$/) exit 3
            $i = sprintf("%.12g", $i * factor)
            if ($i > 0) changed++
        }
    }
    print
}
END {
    if (!changed) exit 4
}
"""


def render_driver(*, binary: str, em_mdp: str, em_pme: str, start_gro: str, taper: bool) -> str:
    """Write one stage chain with explicit coordinates, checkpoints and output files."""
    from shlex import quote

    from prism.gromacs_runtime import portable_mdrun

    settings = {
        "@GMX@": quote(binary) if binary and binary != "gmx" else '"${GMX_BIN:-gmx}"',
        "@EM_MDP@": em_mdp,
        "@START@": start_gro,
        "@EM_PME@": em_pme,
        "@TAPER@": "1" if taper else "0",
    }
    script = _DRIVER
    for key, value in settings.items():
        script = script.replace(key, value)
    return portable_mdrun(script, assigned_binary=True)


_DRIVER = r"""#!/usr/bin/env bash
set -eu -o pipefail
GMX=@GMX@
NTOMP="${GMX_NTOMP:-8}"
OUT_PREFIX="${GMX_OUT_PREFIX:-}"
export OMP_NUM_THREADS="$NTOMP" GMX_MAXBACKUP=-1
export LC_ALL=C
if ! [[ "$NTOMP" =~ ^[1-9][0-9]*$ && "$OUT_PREFIX" =~ ^[A-Za-z0-9_.-]*$ ]]; then
    echo "Invalid GMX_NTOMP or GMX_OUT_PREFIX" >&2
    exit 2
fi
case "${PRISM_MD_CPU_ONLY:-0}" in
    0) em_flags=(-nb gpu -pme @EM_PME@)
       md_flags=(-nb gpu -pme gpu -bonded gpu -update gpu) ;;
    1) em_flags=(-nb cpu -pme cpu)
       md_flags=(-nb cpu -pme cpu) ;;
    *) echo "PRISM_MD_CPU_ONLY must be 0 or 1" >&2; exit 2 ;;
esac

seed="${GMX_GEN_SEED:-}"
if [[ -n "$seed" ]] && { ! [[ "$seed" =~ ^[1-9][0-9]{0,9}$ ]] || (( seed > 2147483639 )); }; then
    echo "GMX_GEN_SEED must be an integer from 1 to 2147483639" >&2
    exit 2
fi

check_log() {
    if [[ -f "$1.log" ]] && grep -Eqi 'LINCS WARNING|SETTLE failed|Fatal error|Segmentation fault' "$1.log"; then
        echo "Invalid integration in $1.log" >&2
        exit 1
    fi
}

file_hashes() {
    local file
    for file in "$@"; do
        if [[ -f "$file" ]]; then
            if command -v sha256sum >/dev/null; then sha256sum -- "$file"; else shasum -a 256 -- "$file"; fi
        fi
    done
}

production_inputs() {
    printf "seed=%s taper=@TAPER@\n" "$seed"
    file_hashes "${OUT_PREFIX}md.tpr" @START@ topol.top @EM_MDP@ nvt.mdp npt.mdp md.mdp \
        npt_hold.mdp npt_taper.mdp npt_release.mdp scale_posres.awk \
        ./*.itp ../*.amb2gmx/*.itp ../Ligand_Forcefield/*.amb2gmx_*/*.itp
}

# mdrun can write a GRO, checkpoint and normal footer on a clean early stop.
# Only an actual terminal step with the scheduled time completes a stage.
stage_complete() {
    [[ -s "$1.log" && -s "$1.gro" && -s "$1.cpt" ]] || return 1
    awk '
        $1=="nsteps" && $2=="=" { n=$3 }
        $1=="dt" && $2=="=" { dt=$3 }
        $1=="tinit" && $2=="=" { t0=$3 }
        $1=="init-step" && $2=="=" { start=$3 }
        $1=="Step" && $2=="Time" {
            footer=0; last=-1
            if (getline > 0 && $1 ~ /^[0-9]+$/) { last=$1; time=$2 }
        }
        /Finished mdrun/ { footer=1 }
        END {
            err=time-t0-(start+n)*dt
            exit !(n>0 && dt>0 && last==start+n && err>=-0.001 && err<=0.001 && footer)
        }
    ' "$1.log"
}

require_complete() {
    check_log "$1"
    if [[ -f "$1.tpr" ]] && ! stage_complete "$1"; then
        echo "Interrupted or incomplete stage $1. Resume with the same inputs." >&2
        exit 1
    fi
}

stage_inputs() {
    printf "stage=%s seed=%s taper=@TAPER@\n" "$out" "$seed"
    file_hashes "$out.tpr" "$out.effective.mdp" "$mdp" "$name.mdp" "$prev" "$top" \
        ${checkpoint[@]+"${checkpoint[@]}"} "$@" @START@ topol.top ./*.itp \
        ../*.amb2gmx/*.itp ../Ligand_Forcefield/*.amb2gmx_*/*.itp
}

stage_outputs() {
    file_hashes "$1.log" "$1.gro" "$1.cpt" "$1.xtc" "$1.trr" "$1.edr"
}

# Keep the former production input receipt readable. A checkpoint from an
# older driver must never trigger a fresh equilibration over its inputs.
out="${OUT_PREFIX}md"
if [[ -f "$out.cpt" ]]; then
    if [[ ! -s "$out.tpr" || ! -s "$out.inputs" ]] || ! production_inputs | cmp -s - "$out.inputs"; then
        echo "Production checkpoint lacks matching inputs. Use a fresh output directory." >&2
        exit 1
    fi
    if [[ ! -f "$out.stage-inputs" && ! -f "$out.stage-outputs" ]]; then
        if ! stage_complete "$out"; then
            "$GMX" mdrun -deffnm "$out" -cpi "$out.cpt" -ntmpi 1 -ntomp "$NTOMP" "${md_flags[@]}" -pin off
        fi
        require_complete "$out"
        exit 0
    fi
fi

em_receipt() {
    file_hashes @EM_MDP@ @START@ topol.top ./*.itp ../*.amb2gmx/*.itp \
        ../Ligand_Forcefield/*.amb2gmx_*/*.itp em.gro em.log em.tpr em_cg.tpr
}

# EM uses an explicit reference and leaves the original input intact.
if [[ -e em.gro || -e em.inputs ]]; then
    if [[ ! -f em.gro || ! -s em.inputs ]] || ! em_receipt | cmp -s - em.inputs; then
        echo "Changed or unverified minimization. Use a fresh output directory." >&2
        exit 1
    fi
else
    "$GMX" grompp -f @EM_MDP@ -c @START@ -r @START@ -p topol.top -o em.tpr -po em.effective.mdp
    "$GMX" mdrun -deffnm em -ntmpi 1 -ntomp "$NTOMP" "${em_flags[@]}" -pin off
    check_log em
    if grep -q "did not reach the requested Fmax" em.log; then
        sed -E 's/^([[:space:]]*integrator[[:space:]]*=).*/\1 cg/; s/^([[:space:]]*emtol[[:space:]]*=).*/\1 1000.0/; s/^([[:space:]]*nsteps[[:space:]]*=).*/\1 5000/' @EM_MDP@ > em_cg.mdp
        "$GMX" grompp -f em_cg.mdp -c em.gro -r @START@ -p topol.top -o em_cg.tpr -po em_cg.effective.mdp
        "$GMX" mdrun -deffnm em_cg -ntmpi 1 -ntomp "$NTOMP" "${em_flags[@]}" -pin off
        check_log em_cg
        grep -q "converged to Fmax <" em_cg.log
        cp em_cg.gro em.gro
        cp em_cg.log em.log
    fi
    em_receipt > em.inputs.tmp
    mv em.inputs.tmp em.inputs
fi
check_log em
if [[ -f em.log ]] && grep -q "did not reach the requested Fmax" em.log; then
    echo "Unconverged minimization" >&2
    exit 1
fi

prev=em.gro
# Under Bash 3.2 with nounset, an empty array must be expanded conditionally.
checkpoint=()
run_stage() {
    local name="$1" top="$2" offset="$3" out="$OUT_PREFIX$1" mdp="$1.mdp"
    shift 3
    if [[ -n "$seed" ]]; then mdp="$out.seeded.mdp"; fi
    if [[ -f "$out.stage-inputs" ]]; then
        if [[ ! -s "$out.tpr" ]] || ! stage_inputs "$@" | cmp -s - "$out.stage-inputs"; then
            echo "Changed inputs for stage $out. Use a fresh output directory." >&2
            exit 1
        fi
        if [[ -f "$out.stage-outputs" ]]; then
            if ! stage_complete "$out" || ! stage_outputs "$out" | cmp -s - "$out.stage-outputs"; then
                echo "Changed outputs for completed stage $out." >&2
                exit 1
            fi
        elif [[ -s "$out.cpt" ]]; then
            if ! stage_complete "$out"; then
                "$GMX" mdrun -deffnm "$out" -cpi "$out.cpt" -ntmpi 1 -ntomp "$NTOMP" "${md_flags[@]}" -pin off
            fi
        elif [[ -e "$out.log" || -e "$out.gro" || -e "$out.edr" || -e "$out.xtc" ]]; then
            echo "Partial stage $out has no checkpoint. Use a fresh output directory." >&2
            exit 1
        else
            "$GMX" mdrun -deffnm "$out" -ntmpi 1 -ntomp "$NTOMP" "${md_flags[@]}" -pin off
        fi
    else
        if [[ -e "$out.cpt" || -e "$out.gro" || -e "$out.log" || -e "$out.edr" || -e "$out.xtc" \
            || -e "$out.stage-outputs" ]]; then
            echo "Stage $out lacks matching inputs. Use a fresh output directory." >&2
            exit 1
        fi
        if [[ -n "$seed" ]]; then
            sed -E '/^[[:space:]]*ld[-_]seed[[:space:]]*=/d; s/^([[:space:]]*gen[-_]seed[[:space:]]*=).*/\1 '"$seed"'/' "$name.mdp" > "$mdp"
            if grep -Eiq '^[[:space:]]*gen[-_]vel[[:space:]]*=[[:space:]]*yes' "$mdp" \
                && ! grep -Eiq '^[[:space:]]*gen[-_]seed[[:space:]]*=' "$mdp"; then
                printf '\ngen-seed = %d\n' "$seed" >> "$mdp"
            fi
            printf '\nld-seed = %d\n' "$((seed + offset))" >> "$mdp"
        fi
        "$GMX" grompp -f "$mdp" -c "$prev" ${checkpoint[@]+"${checkpoint[@]}"} "$@" -p "$top" -o "$out.tpr" -po "$out.effective.mdp"
        if [[ -f "$out.tpr" ]]; then
            if [[ "$name" == md ]]; then production_inputs > "$out.inputs"; fi
            stage_inputs "$@" > "$out.stage-inputs.tmp"
            mv "$out.stage-inputs.tmp" "$out.stage-inputs"
        fi
        "$GMX" mdrun -deffnm "$out" -ntmpi 1 -ntomp "$NTOMP" "${md_flags[@]}" -pin off
    fi
    require_complete "$out"
    if [[ ! -f "$out.stage-outputs" ]] && stage_complete "$out"; then
        stage_outputs "$out" > "$out.stage-outputs.tmp"
        mv "$out.stage-outputs.tmp" "$out.stage-outputs"
    fi
    prev="$out.gro"
    checkpoint=(-t "$out.cpt")
}

if [[ -f nvt.mdp ]]; then
    run_stage nvt topol.top 1 -r "$prev"
fi
if [[ @TAPER@ == 1 ]]; then
    reference="$prev"
    full="${OUT_PREFIX}npt_hold.processed.top"
    run_stage npt_hold topol.top 2 -r "$reference" -pp "$full"
    for part in taper release; do
        if [[ "$part" == taper ]]; then scale=0.25; index=3; else scale=0.05; index=4; fi
        top="${OUT_PREFIX}npt_$part.processed.top"
        if [[ ! -f "${OUT_PREFIX}npt_$part.stage-inputs" ]]; then
            awk -v factor="$scale" -f scale_posres.awk "$full" > "$top"
        fi
        run_stage "npt_$part" "$top" "$index" -r "$reference"
    done
elif [[ -f npt.mdp ]]; then
    run_stage npt topol.top 2 -r "$prev"
fi
run_stage md topol.top 5
"""
