# PRISM (Pillar 3: Standalone Explicit-Solvent MD & Alchemical RBFE FEP Physics Engine)

- **100% Standalone & Installable**: Self-contained `pyproject.toml`, `setup.py`, `prism/` (GROMACS system builder, force-field parameterization, MD/FEP/MM-PBSA/3D generation), MolDarwin physics hardening and readout kernel ([`physics_readout.py`](physics_readout.py), re-exported as `prism.physics_readout`), and thin runner ([`runner.py`](runner.py), re-exported as `prism.runner`). Operates cleanly with zero `etalon/` runtime dependency.
- **MolDarwin Native Physics Kernel ([`physics_readout.py`](physics_readout.py))**:
  - `patch_prism_fep_for_hardware`: Integrates with `md-gpu plan` to auto-adapt to Blackwell `sm_120`, enforcing bidirectional coupled soft-core lambda schedules (`0.00..1.00`, `sc-coul=yes`, `sc-sigma=0.3`), `dt=0.001` under `constraints=none`, `C-rescale`, invariant dummy masses, GPU ID pinning, and `-cpi` checkpoint resumption.
  - Automatic 2-stage energy minimization (`steep` -> `cg` fallback when `Fmax > 1000`) and `-pin off` multi-slot GPU packing safety.
  - Biophysical stability classification distinguishing `STABLE_BOUND`, `PROTEIN_CONFORMATIONAL_DRIFT`, `POSE_UNBINDING`, and `KINETIC_TRAP_CONTACT_LOSS`.
  - Two-replica crystal positive-control gate (`control_gate`), BAR/TI/MBAR (`alchemlyb`), phase-space overlap, forward/reverse hysteresis, and weighted-MLE thermodynamic cycle closure.
- **Install**: `pip install -e ./prism`
