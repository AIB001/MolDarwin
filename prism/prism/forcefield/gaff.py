#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
GAFF force field generator wrapper for PRISM
"""

import os
import subprocess
import shutil
import re
import tempfile
from pathlib import Path
import importlib.util
import copy
import math
import json
import warnings

if __package__:
    from .ligand_files import rename_gro, rename_topology, synchronize_amber_charges, validate_amber_output
    from .parameter_cache import REQUIRED, generate_bundle, ligand_request
else:
    from ligand_files import rename_gro, rename_topology, synchronize_amber_charges, validate_amber_output
    from parameter_cache import REQUIRED, generate_bundle, ligand_request

# Import the base class
try:
    from .base import ForceFieldGeneratorBase
except ImportError:
    from base import ForceFieldGeneratorBase

# Import color utilities
try:
    from ..utils.colors import print_success, print_info, print_warning, success, path, number
except ImportError:
    try:
        from prism.utils.colors import print_success, print_info, print_warning, success, path, number
    except ImportError:
        # Fallback if colors not available
        def print_success(x, **kwargs):
            prefix = kwargs.get("prefix", "")
            print(f"{prefix}✓ {x}")

        def print_info(x, **kwargs):
            prefix = kwargs.get("prefix", "")
            print(f"{prefix}ℹ {x}")

        def print_warning(x, **kwargs):
            prefix = kwargs.get("prefix", "")
            print(f"{prefix}⚠ {x}")

        def success(x):
            return f"✓ {x}"

        def path(x):
            return x

        def number(x):
            return x


class GAFFForceFieldGenerator(ForceFieldGeneratorBase):
    """GAFF force field generator wrapper"""

    #: Default residue name used for the AMBER ligand library (.lib unit name).
    LIGAND_RESNAME_DEFAULT = "LIG"

    #: A PDB residue name only occupies columns 18-20; anything longer overflows
    #: into the chain-ID column and silently corrupts downstream residue parsing.
    _RESNAME_PATTERN = re.compile(r"^[A-Z0-9]{1,3}$")

    def __init__(self, ligand_path, output_dir, overwrite=False, charge_mode="bcc", build_bilayer_lib=False):
        """
        Initialize GAFF force field generator.

        Parameters
        ----------
        ligand_path : str
            Path to ligand file (MOL2 or SDF)
        output_dir : str
            Output directory for generated files
        overwrite : bool
            Whether to overwrite existing files
        charge_mode : str
            Charge calculation method: 'bcc' for AM1-BCC (default), 'gas' for fast
            gas-phase charges (useful when RESP charges will be applied later)
        build_bilayer_lib : bool
            Whether to generate AMBER frcmod/lib files for PACKMOL-Memgen bilayer embedding.
        """
        super().__init__(ligand_path, output_dir, overwrite)
        if charge_mode not in ("bcc", "gas"):
            raise ValueError("charge_mode must be 'bcc' or 'gas'")
        self.charge_mode = charge_mode
        self.build_bilayer_lib = bool(build_bilayer_lib)

        # Check if RDKit is available
        self.rdkit_available = self._check_rdkit()

        # Detect file format
        self.file_format = self._detect_file_format()

        # Extract ligand information
        self.ligand_id = self._extract_ligand_id()

        # Auto-detect molecule net charge
        self.net_charge = self._auto_detect_net_charge()

        print(f"\n{'='*60}")
        print_info(f"Initialized {self._get_atom_type_flag().upper()} Force Field Generator")
        print(f"{'='*60}")
        print(f"  Ligand: {path(self.ligand_path)}")
        print(f"  File format: {self.file_format.upper()}")
        print(f"  Ligand ID: {self.ligand_id}")
        print(f"  Net charge: {number(self.net_charge)}")
        print(f"  Charge mode: {self.charge_mode.upper()}")
        print(f"  Output directory: {path(self.output_dir)}")
        print(f"  RDKit available: {success('Yes') if self.rdkit_available else '❌ No'}")

    def get_output_dir_name(self):
        """Get the output directory name for GAFF"""
        return "LIG.amb2gmx"

    @property
    def capabilities(self):
        """GAFF force field capabilities"""
        return {
            "supports_fep": True,
            "supports_pmf": True,
            "requires_external": False,
            "has_protein_ff": False,
            "charge_method": "AM1-BCC" if self.charge_mode == "bcc" else "gas-phase",
        }

    def _get_atom_type_flag(self):
        """Get the atom type flag for antechamber (-at). GAFF2 overrides this."""
        return "gaff"

    def _get_leaprc(self):
        """Get the appropriate leaprc file for tleap. GAFF2 overrides this."""
        return "leaprc.gaff"

    def run(self):
        """Build the requested GAFF variant in isolation and verify every cached file."""
        name = self.get_output_dir_name()
        model = self._get_atom_type_flag()
        bilayer = self.build_bilayer_lib or os.environ.get("PRISM_BUILD_BILAYER_LIB") == "1"
        resname = self._validate_resname(getattr(self, "ligand_resname", None) or self.LIGAND_RESNAME_DEFAULT)
        identity = ligand_request(
            self.ligand_path, model, charge_mode=self.charge_mode, net_charge=self.net_charge,
            bilayer=bilayer, residue=resname, protocol=3, parmchk_input="prepi", wildcards=True,
        )
        extra = (f"{resname}.frcmod", f"{resname}.lib", f"{resname}_amber.pdb") if bilayer else ()

        def build(work):
            generator = copy.copy(self)
            generator.output_dir = str(work)
            # Keep external command filenames independent of potentially long
            # or whitespace-containing SDF titles and input filenames.
            generator.ligand_name = "ligand"
            generated = generator.generate_amber_parameters()
            result = generator.standardize_to_LIG(generator.find_acpype_output(generated))
            validate_amber_output(result, self.net_charge)
            for suffix in ("mol2", "prep", "frcmod", "parmchk.json"):
                artifact = Path(generated) / f"ligand.{suffix}"
                shutil.copy2(artifact, Path(result) / artifact.name)
            if bilayer:
                generator.generate_amber_ligand_library(resname)
            synchronize_amber_charges(result)
            return result

        result = generate_bundle(
            Path(self.output_dir) / name, self.ligand_path, identity, build, overwrite=self.overwrite,
            required=REQUIRED + (
                "ligand.mol2", "ligand.source.mol2", "ligand.prep", "ligand.frcmod",
                "ligand.parmchk.json", "amber_charges.json",
            ) + extra,
            share=not getattr(self, "disable_shared_cache", False),
        )
        if bilayer:
            self._amber_ligand_resname = resname
            self._amber_ligand_params = tuple(os.path.join(result, file) for file in extra)
        return result

    def _check_rdkit(self):
        """Check if RDKit is available"""
        return importlib.util.find_spec("rdkit") is not None and importlib.util.find_spec("rdkit.Chem") is not None

    def _detect_file_format(self):
        """Detect input file format (MOL2, SDF, or PDB)."""
        file_ext = os.path.splitext(self.ligand_path)[1].lower()

        if file_ext == ".mol2":
            return "mol2"
        elif file_ext in [".sdf", ".sd"]:
            return "sdf"
        elif file_ext == ".pdb":
            return "pdb"
        else:
            raise ValueError(f"Unsupported GAFF ligand format: {file_ext}")

    def _extract_ligand_id(self):
        """Extract ligand ID from MOL2 or SDF file"""
        try:
            if self.file_format == "mol2":
                with open(self.ligand_path, "r") as f:
                    for line in f:
                        if line.startswith("@<TRIPOS>MOLECULE"):
                            ligand_id = next(f).strip()
                            return ligand_id
            elif self.file_format == "sdf":
                if self.rdkit_available:
                    from rdkit import Chem

                    suppl = Chem.SDMolSupplier(self.ligand_path)
                    for mol in suppl:
                        if mol is not None:
                            if mol.HasProp("_Name"):
                                return mol.GetProp("_Name")
                            break
                else:
                    with open(self.ligand_path, "r") as f:
                        first_line = f.readline().strip()
                        if first_line:
                            return first_line
        except Exception as e:
            print(f"Failed to extract ligand ID from {self.file_format.upper()} file: {e}")

        return self.ligand_name

    def _auto_detect_net_charge(self):
        if self.file_format == "mol2":
            return self._detect_charge_from_mol2()
        if self.file_format == "sdf":
            lines = Path(self.ligand_path).read_text().splitlines()
            if "$$$$" in lines and any(line.strip() for line in lines[lines.index("$$$$") + 1:]):
                raise ValueError("Expected exactly one SDF molecule")
            if self.rdkit_available:
                return self._detect_charge_from_sdf()
        return self._detect_charge_with_antechamber()

    def _detect_charge_from_mol2(self):
        text = Path(self.ligand_path).read_text()
        if text.count("@<TRIPOS>MOLECULE") != 1 or text.count("@<TRIPOS>ATOM") != 1:
            raise ValueError("Expected exactly one MOL2 molecule")
        header = text.split("@<TRIPOS>MOLECULE", 1)[1].split("@<TRIPOS>ATOM", 1)[0].splitlines()
        count = int(header[2].split()[0])
        lines = text.split("@<TRIPOS>ATOM", 1)[1].split("@<TRIPOS>", 1)[0].splitlines()
        rows = [line.split() for line in lines if line.strip() and not line.lstrip().startswith("#")]
        if not count or len(rows) != count or any(len(row) < 9 for row in rows):
            raise ValueError("MOL2 requires a partial charge for every atom")
        if any(line.strip().upper() == "NO_CHARGES" for line in header):
            raise ValueError("MOL2 lacks charges. Supply a structure with a defined net charge.")
        total = math.fsum(float(row[8]) for row in rows)
        if not math.isfinite(total) or abs(total - round(total)) > 0.01:
            raise ValueError(f"Nonintegral or invalid MOL2 charge: {total}")
        return round(total)

    def _detect_charge_from_sdf(self):
        from rdkit import Chem

        supplier = Chem.SDMolSupplier(self.ligand_path, removeHs=False)
        if len(supplier) != 1 or supplier[0] is None:
            raise ValueError("Expected one readable SDF molecule with a formal charge")
        return Chem.GetFormalCharge(supplier[0])

    def _detect_charge_with_antechamber(self):
        with tempfile.TemporaryDirectory(dir=self.output_dir, prefix=".charge-") as work:
            filename = "input." + self.file_format
            shutil.copy2(self.ligand_path, Path(work) / filename)
            result = self.run_command(
                ["antechamber", "-i", filename, "-fi", self.file_format, "-o", "check.mol2",
                 "-fo", "mol2", "-at", self._get_atom_type_flag(), "-s", "2"],
                cwd=work,
            )
            charges = re.findall(r"Net charge:\s*([+-]?\d+(?:\.\d+)?)", result, re.IGNORECASE)
            if charges and len(set(map(float, charges))) == 1 and float(charges[0]).is_integer():
                return int(float(charges[0]))
        raise ValueError(f"Could not determine net charge for {self.ligand_path}")

    def run_command(self, cmd, cwd=None, check=True):
        """Run a shell command and return its output"""
        print(f"Running: {' '.join(cmd) if isinstance(cmd, list) else cmd}")

        try:
            result = subprocess.run(cmd, cwd=cwd, check=check, text=True, capture_output=True)

            # Print full stdout if available
            if result.stdout.strip():
                print(f"STDOUT:\n{result.stdout}")

            # Print stderr even on success (antechamber often writes important info to stderr)
            if result.stderr.strip():
                print(f"STDERR:\n{result.stderr}")

            return result.stdout

        except subprocess.CalledProcessError as e:
            print(f"\n{'='*60}")
            print("ERROR executing command:")
            print(f"  Command: {' '.join(cmd) if isinstance(cmd, list) else cmd}")
            print(f"  Return code: {e.returncode}")
            print(f"  Working directory: {cwd if cwd else 'current directory'}")
            print(f"{'='*60}")

            if e.stdout and e.stdout.strip():
                print(f"\nSTDOUT:\n{e.stdout}")

            if e.stderr and e.stderr.strip():
                print(f"\nSTDERR:\n{e.stderr}")
            else:
                print("\nNo error output captured from stderr")

            print(f"{'='*60}\n")

            if check:
                raise
            return e.stdout

    def check_command_exists(self, command):
        return shutil.which(command) is not None

    def generate_amber_parameters(self):
        """Keep the charge model fixed, and use one GAFF generation for all stages."""
        required = ["antechamber", "parmchk2", "tleap", "acpype"]
        if self.charge_mode == "bcc":
            required.append("sqm")
        missing = [tool for tool in required if not self.check_command_exists(tool)]
        if missing:
            raise RuntimeError(f"Missing required {self.charge_mode} components: {', '.join(missing)}")
        directory = Path(self.output_dir) / "forcefield"
        directory.mkdir(exist_ok=False)
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+", self.ligand_name):
            raise ValueError("Use run() to stage ligand inputs with arbitrary filenames")
        model = self._get_atom_type_flag()
        source = "input." + self.file_format
        shutil.copy2(self.ligand_path, directory / source)
        mol2, frcmod, prmtop, rst = (self.ligand_name + ext for ext in (".mol2", ".frcmod", ".prmtop", ".rst7"))
        self.run_command(
            ["antechamber", "-i", source, "-fi", self.file_format, "-o", mol2, "-fo", "mol2",
             "-c", self.charge_mode, "-at", model, "-nc", str(self.net_charge), "-rn", "LIG", "-s", "2"],
            cwd=str(directory),
        )
        if not self._is_non_empty(directory / mol2):
            raise RuntimeError(f"antechamber produced no {model}/{self.charge_mode} parameters")
        self._write_frcmod(directory, mol2, frcmod)
        self._create_topology_with_tleap(*(str(directory / f) for f in (mol2, frcmod, prmtop, rst)))
        if not all(self._is_non_empty(directory / f) for f in (prmtop, rst)):
            raise RuntimeError("tleap did not produce a complete topology and coordinate pair")
        self.run_command(["acpype", "-p", prmtop, "-x", rst, "-d"], cwd=str(directory))
        return str(directory)

    def _write_frcmod(self, directory, mol2, frcmod, *, all_terms=False):
        """Keep the PREPI lookup path fixed across charge modes and library exports."""
        directory = Path(directory)
        model = self._get_atom_type_flag()
        prep = Path(frcmod).with_suffix(".prep").name
        # No second -c request. Reuse the charges from the typed MOL2.
        self.run_command(
            ["antechamber", "-i", mol2, "-fi", "mol2", "-o", prep, "-fo", "prepi",
             "-at", model, "-nc", str(self.net_charge)],
            cwd=str(directory),
        )
        if not self._is_non_empty(directory / prep):
            raise RuntimeError("antechamber produced no PREPI input for parmchk2")
        cmd = ["parmchk2", "-i", prep, "-f", "prepi", "-o", frcmod,
               "-s", "2" if model == "gaff2" else "1", "-w", "Y"]
        if all_terms:
            cmd.extend(["-a", "Y"])
        self.run_command(cmd, cwd=str(directory))
        if not self._is_non_empty(directory / frcmod):
            raise RuntimeError("parmchk2 produced no frcmod")
        text = (directory / frcmod).read_text()
        if re.search(r"ATTN\s*,?\s*need\s+revision", text, re.I):
            raise ValueError("parmchk2 reported missing parameters requiring manual review")
        penalties, defaults = [], []
        for line in text.splitlines():
            match = re.search(r"penalty\s+score\s*=\s*([\d.+-]+)", line, re.I)
            if match and float(match[1]) > 0:
                penalties.append({"score": float(match[1]), "term": line.strip()})
            if re.search(r"using (?:the )?default", line, re.I):
                defaults.append(line.strip())
        report = dict(command=cmd, defaults=defaults, penalties=penalties)
        (directory / frcmod).with_suffix(".parmchk.json").write_text(json.dumps(report, indent=2) + "\n")
        if defaults or penalties:
            highest = max((p["score"] for p in penalties), default=0)
            warnings.warn(
                f"{model} parmchk2 assigned {len(defaults)} defaults and {len(penalties)} terms "
                f"with nonzero penalties (maximum {highest:g}). Review {frcmod} and the parameter report.",
                RuntimeWarning, stacklevel=2,
            )

    def _create_topology_with_tleap(self, amber_mol2, frcmod_file, prmtop_file, rst7_file):
        """Create AMBER topology using tleap"""
        ff_dir = os.path.dirname(amber_mol2)
        tleap_input = os.path.join(ff_dir, f"tleap_{self.ligand_name}.in")

        with open(tleap_input, "w") as f:
            f.write(f"""source leaprc.protein.ff14SB
source {self._get_leaprc()}

LIG = loadmol2 {os.path.basename(amber_mol2)}
loadamberparams {os.path.basename(frcmod_file)}

saveamberparm LIG {os.path.basename(prmtop_file)} {os.path.basename(rst7_file)}

quit
""")

        self.run_command(["tleap", "-f", os.path.basename(tleap_input)], cwd=ff_dir)

    # ------------------------------------------------------------------
    # AMBER ligand library (.frcmod + .lib) -- used to embed the ligand in a
    # lipid bilayer via PACKMOL-Memgen's "--ligand_param FRCMOD:LIB" option.
    # ------------------------------------------------------------------

    @classmethod
    def _validate_resname(cls, resname):
        """
        Validate and normalise an AMBER/PDB residue name.

        A PDB residue name lives in columns 18-20, so it must be 1-3 characters.
        A longer name overflows into the chain-ID column and silently corrupts
        every downstream residue-name based classifier.

        Parameters
        ----------
        resname : str
            Candidate residue name. Case is normalised to upper.

        Returns
        -------
        str : The validated, uppercased residue name.

        Raises
        ------
        ValueError : If the name is not 1-3 uppercase alphanumeric characters.
        """
        if not isinstance(resname, str):
            raise ValueError(f"Ligand residue name must be a string, got {type(resname).__name__}: {resname!r}")

        candidate = resname.strip().upper()
        if not cls._RESNAME_PATTERN.match(candidate):
            raise ValueError(
                f"Invalid ligand residue name {resname!r}: must be 1-3 uppercase alphanumeric "
                f"characters (it occupies PDB columns 18-20; a longer name overflows into the "
                f"chain-ID column)."
            )
        return candidate

    @staticmethod
    def _is_non_empty(file_path):
        """True if the path exists and holds at least one byte."""
        return os.path.isfile(file_path) and os.path.getsize(file_path) > 0

    def generate_amber_ligand_library(self, resname=None):
        """
        Generate AMBER ligand-library files so the ligand can be embedded in a bilayer.

        PACKMOL-Memgen embeds a ligand given ``--ligand_param FRCMOD:LIB``, i.e. an
        AMBER frcmod file and an OFF library. Use the charged MOL2 in the
        private workspace without a second charge fit.

        Products in the published parameter directory include

        * ``<RESNAME>.frcmod``
        * ``<RESNAME>.lib``       -- OFF library whose unit is named ``RESNAME``
        * ``<RESNAME>_amber.pdb`` -- ``savepdb`` of that unit, so atom names and
          ordering are guaranteed to match the ``.lib``

        The residue-name trap
        ---------------------
        There are two independent names. The ``.lib`` *unit* name comes from the
        tleap variable; the *residue* name inside that unit comes from the MOL2
        substructure record (e.g. ``BNZ201`` -> ``BNZ``) and ``saveOff`` does not
        change it. ``loadpdb`` matches a PDB residue name against the **unit**
        name, and tleap exits 0 while writing a zero-byte topology when it fails
        to match. Both names are therefore forced to ``RESNAME``: the residue name
        via ``antechamber -rn`` and the unit name via the tleap variable.

        Parameters
        ----------
        resname : str, optional
            Residue/unit name to force. Defaults to the ``ligand_resname``
            attribute if a caller set one, else ``LIGAND_RESNAME_DEFAULT``
            (``"LIG"``). Must be 1-3 uppercase alphanumeric characters.

        Returns
        -------
        tuple or None
            ``(frcmod_path, lib_path, pdb_path)`` on success, or ``None`` if the
            library could not be produced. Failure is never fatal: the GROMACS
            outputs the soluble workflow needs are already complete by the time
            this runs, so a membrane-only extra must not break a working build.
        """
        if resname is None:
            resname = getattr(self, "ligand_resname", None) or self.LIGAND_RESNAME_DEFAULT
        resname = self._validate_resname(resname)
        self._amber_ligand_resname = resname

        print("\n=== Generating AMBER ligand library (frcmod + lib) ===")

        lig_dir = os.path.join(self.output_dir, self.get_output_dir_name())
        source_mol2 = os.path.join(self.output_dir, "forcefield", f"{self.ligand_name}.mol2")

        frcmod_file = os.path.join(lig_dir, f"{resname}.frcmod")
        lib_file = os.path.join(lig_dir, f"{resname}.lib")
        pdb_file = os.path.join(lig_dir, f"{resname}_amber.pdb")

        work_dir = None
        step = "initialization"
        try:
            if not self._is_non_empty(source_mol2):
                raise FileNotFoundError(f"charged/typed MOL2 is missing or empty: {source_mol2}")

            os.makedirs(lig_dir, exist_ok=True)

            # Work in a scratch directory so antechamber/tleap droppings
            # (ANTECHAMBER_*, ATOMTYPE.INF, leap.log, ...) never land in the
            # published output directory, which nothing cleans up afterwards.
            work_dir = tempfile.mkdtemp(prefix=".amber_lib_", dir=self.output_dir)

            atom_type = self._get_atom_type_flag()  # "gaff" or "gaff2" (GAFF2 subclass hook)

            local_mol2 = f"input_{resname}.mol2"
            renamed_mol2 = f"{resname}_{atom_type}.mol2"
            shutil.copy2(source_mol2, os.path.join(work_dir, local_mol2))

            # 1) Force the residue name inside the MOL2.
            #    No -c flag at all: "-rn" fails with "Cannot open file ()" when
            #    combined with "-c rc", and the charges already present in the
            #    input MOL2 are preserved anyway, so nothing needs refitting.
            step = f"antechamber (-rn {resname})"
            self.run_command(
                [
                    "antechamber",
                    "-i", local_mol2,
                    "-fi", "mol2",
                    "-o", renamed_mol2,
                    "-fo", "mol2",
                    "-at", atom_type,
                    "-dr", "no",
                    "-rn", resname,
                ],
                cwd=work_dir,
            )
            if not self._is_non_empty(os.path.join(work_dir, renamed_mol2)):
                raise RuntimeError(f"antechamber produced no MOL2 ({renamed_mol2})")

            # 2) Missing-parameter frcmod for the renamed molecule.
            step = "parmchk2"
            self._write_frcmod(work_dir, renamed_mol2, f"{resname}.frcmod", all_terms=True)

            # 3) saveOff/savepdb. The tleap VARIABLE name becomes the unit name,
            #    so it must equal RESNAME for loadpdb to match later.
            step = "tleap (saveOff/savepdb)"
            tleap_input = os.path.join(work_dir, f"tleap_{resname}_lib.in")
            with open(tleap_input, "w") as f:
                f.write(f"""source {self._get_leaprc()}

{resname} = loadmol2 {renamed_mol2}
loadamberparams {resname}.frcmod

saveOff {resname} {resname}.lib
savepdb {resname} {resname}_amber.pdb

quit
""")
            self.run_command(["tleap", "-f", os.path.basename(tleap_input)], cwd=work_dir)

            # tleap exits 0 even when it fails, so validate the products instead
            # of trusting the return code.
            step = "validation"
            produced = {
                "frcmod": (os.path.join(work_dir, f"{resname}.frcmod"), frcmod_file),
                "lib": (os.path.join(work_dir, f"{resname}.lib"), lib_file),
                "pdb": (os.path.join(work_dir, f"{resname}_amber.pdb"), pdb_file),
            }
            for label, (built, _dest) in produced.items():
                if not self._is_non_empty(built):
                    raise RuntimeError(f"tleap produced a missing or empty {label} file: {os.path.basename(built)}")

            self._verify_lib_unit_name(produced["lib"][0], resname)

            for built, dest in produced.values():
                shutil.copy2(built, dest)

            self._amber_ligand_params = (frcmod_file, lib_file, pdb_file)
            print_success(f"  AMBER ligand library generated (unit '{resname}')")
            for _label, (_built, dest) in sorted(produced.items()):
                print(f"    - {os.path.basename(dest)}")
            return self._amber_ligand_params

        except Exception as e:
            # Membrane-only extra: never turn a working ligand build into a failure.
            print_warning(
                f"AMBER ligand library generation failed during {step}: {e}\n"
                f"  The GROMACS outputs for the soluble workflow are unaffected.\n"
                f"  Membrane embedding (packmol-memgen --ligand_param) will not be available."
            )
            self._amber_ligand_params = None
            return None
        finally:
            if work_dir:
                shutil.rmtree(work_dir, ignore_errors=True)

    @staticmethod
    def _verify_lib_unit_name(lib_file, resname):
        """
        Assert that an OFF library really declares the expected unit.

        An AMBER ``.lib`` starts with ``!!index array str`` followed by the
        quoted unit name, so the second line must be ``"<RESNAME>"``.
        """
        with open(lib_file, "r") as f:
            lines = f.read().splitlines()

        if len(lines) < 2:
            raise RuntimeError(f"{os.path.basename(lib_file)} is truncated ({len(lines)} lines)")

        declared = lines[1].strip()
        if declared != f'"{resname}"':
            raise RuntimeError(
                f'{os.path.basename(lib_file)} declares unit {declared} but "{resname}" was expected; '
                f"the tleap variable name and the unit name are out of sync"
            )

    def get_amber_ligand_params(self, resname=None):
        """
        Return the AMBER ligand-library files produced for membrane embedding.

        Returns
        -------
        tuple or None
            ``(frcmod_path, lib_path, pdb_path)`` if all three exist and are
            non-empty, otherwise ``None``. The paths are also resolved from disk,
            so a cached run that short-circuited regeneration still reports the
            files left by a previous run.
        """
        last_resname = getattr(self, "_amber_ligand_resname", None)
        if resname is None:
            resname = last_resname or getattr(self, "ligand_resname", None) or self.LIGAND_RESNAME_DEFAULT
        resname = self._validate_resname(resname)

        # Only trust the in-memory result when it belongs to the requested residue
        # name, otherwise an explicit resname would be shadowed by a stale cache.
        cached = getattr(self, "_amber_ligand_params", None)
        if cached and resname == last_resname and all(self._is_non_empty(p) for p in cached):
            return cached

        lig_dir = os.path.join(self.output_dir, self.get_output_dir_name())
        candidates = (
            os.path.join(lig_dir, f"{resname}.frcmod"),
            os.path.join(lig_dir, f"{resname}.lib"),
            os.path.join(lig_dir, f"{resname}_amber.pdb"),
        )
        if all(self._is_non_empty(p) for p in candidates):
            return candidates
        return None

    def find_acpype_output(self, ff_dir):
        """Find the acpype output directory and files"""
        print("\n=== Locating acpype output ===")

        possible_dirs = []
        for item in os.listdir(ff_dir):
            item_path = os.path.join(ff_dir, item)
            if os.path.isdir(item_path) and (item.endswith(".acpype") or item.endswith(".amb2gmx")):
                possible_dirs.append(item_path)
        if len(possible_dirs) != 1:
            raise RuntimeError("Expected exactly one ACPYPE output directory")

        acpype_dir = possible_dirs[0]
        print(f"Found acpype directory: {acpype_dir}")

        files = {}
        for filename in os.listdir(acpype_dir):
            filepath = os.path.join(acpype_dir, filename)
            if filename.endswith("_GMX.itp"):
                files["itp"] = filepath
            elif filename.endswith("_GMX.gro"):
                files["gro"] = filepath
            elif filename.endswith("_GMX.top"):
                files["top"] = filepath
            elif filename.startswith("posre_") and filename.endswith(".itp"):
                files["posre"] = filepath

        print(f"Found files: {list(files.keys())}")
        return files

    def standardize_to_LIG(self, ff_files):
        """Standardize all files to use 'LIG' as molecule name"""
        print("\n=== Standardizing to LIG naming ===")

        lig_dir = os.path.join(self.output_dir, "LIG.amb2gmx")

        os.makedirs(lig_dir, exist_ok=False)

        std_files = {}

        if "gro" in ff_files and ff_files["gro"]:
            std_files["gro"] = os.path.join(lig_dir, "LIG.gro")
            self._standardize_file(ff_files["gro"], std_files["gro"])

        if "top" in ff_files and ff_files["top"]:
            std_files["top"] = os.path.join(lig_dir, "LIG.top")
            self._standardize_file(ff_files["top"], std_files["top"])

        std_files["itp"] = os.path.join(lig_dir, "LIG.itp")
        if "itp" in ff_files and ff_files["itp"]:
            self._standardize_file(ff_files["itp"], std_files["itp"], add_posre=True)
        elif "top" in ff_files and ff_files["top"]:
            self._extract_itp_from_top(ff_files["top"], std_files["itp"])

        if "posre" in ff_files and ff_files["posre"]:
            std_files["posre"] = os.path.join(lig_dir, "posre_LIG.itp")
            self._standardize_file(ff_files["posre"], std_files["posre"])

        if "top" in ff_files and ff_files["top"]:
            std_files["atomtypes"] = os.path.join(lig_dir, "atomtypes_LIG.itp")
            self._extract_atomtypes(ff_files["top"], std_files["atomtypes"])

        print(f"Standardization complete. Files in: {lig_dir}")
        return lig_dir

    def _standardize_file(self, source, target, add_posre=False):
        content = Path(source).read_text()
        if Path(target).suffix == ".gro":
            content = rename_gro(content)
        else:
            content = rename_topology(content)
        if add_posre and "#ifdef POSRES" not in content:
            content += '\n#ifdef POSRES\n#include "posre_LIG.itp"\n#endif\n'
        Path(target).write_text(content)

    def _extract_itp_from_top(self, top_file, itp_file):
        content = Path(top_file).read_text()
        mol_match = re.search(r"\[\s*moleculetype\s*\].*?(?=\[\s*system\s*\]|\Z)", content, re.DOTALL)
        if not mol_match:
            raise ValueError("ACPYPE topology has no [ moleculetype ]")
        text = rename_topology(mol_match.group()).rstrip() + "\n"
        if "#ifdef POSRES" not in text:
            text += '\n#ifdef POSRES\n#include "posre_LIG.itp"\n#endif\n'
        Path(itp_file).write_text(text)

    def _extract_atomtypes(self, top_file, atomtypes_file):
        """Extract atomtypes section from TOP file"""
        with open(top_file, "r") as f:
            content = f.read()

        atomtypes_match = re.search(r"\[ *atomtypes *\](.*?)(?=\[ *[a-zA-Z]|\Z)", content, re.DOTALL)

        if atomtypes_match:
            atomtypes_content = "[ atomtypes ]\n" + atomtypes_match.group(1).strip() + "\n"
            with open(atomtypes_file, "w") as f:
                f.write(atomtypes_content)
        else:
            print("Warning: Could not extract atomtypes from TOP file")
