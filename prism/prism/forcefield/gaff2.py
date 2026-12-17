"""GAFF2 uses the same isolated charge, topology and cache path as GAFF."""

if __package__:
    from .gaff import GAFFForceFieldGenerator
else:
    from gaff import GAFFForceFieldGenerator


class GAFF2ForceFieldGenerator(GAFFForceFieldGenerator):
    """Use GAFF2 throughout antechamber, parmchk2, and tleap."""

    def _get_atom_type_flag(self):
        return "gaff2"

    def _get_leaprc(self):
        return "leaprc.gaff2"
