"""Content identities for registered bundles and mutable external stage inputs.

Do not strip arbitrary paths: most plugin paths still name mutable inputs.
Only the registered-bundle adapters pin their inputs sufficiently to separate
the locator from identity. Their current locators are verified before lookup.
"""
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from molcat.artifacts.hashing import sha256_file
from molcat.artifacts.store import LocalArtifactStore
from molcat.assets import is_asset_reference, resolve_reference
from molcat.errors import PluginError

REGISTERED_INPUT_PLUGINS = frozenset({
    'source.registered_parents', 'docking.registered_conformers',
})

# Only input files, never arbitrary strings, output paths, scratch directories or
# a source's original locator (completed source stages resume from their artifact).
_FILE_INPUTS = {
    "applicability.rdkit_reference_similarity": ("reference_path",),
    "applicability.fpsim2_reference_similarity": ("reference_path",),
    "docking.gnina": ("receptor_path",),
    "docking.unidock": ("receptor_path", "receptor_pdbqt_path"),
    "docking.karmadock": (
        "receptor_path", "reference_ligand_path", "pocket_pdb_path", "weights_path",
    ),
    "synthesis.scscore": ("weights_path",),
    "synthesis.aizynthfinder": ("config_path",),
    "prediction.boltz2": ("target_fasta_path", "msa_a3m_path"),
}


def external_input_digests(plugin_id: str, config: Mapping[str, Any]) -> dict[str, str]:
    """Resolve actual bytes before lookup, even when the user supplied a pin."""
    if plugin_id == "chemistry.rd_filters_alerts":
        from molcat.plugins.builtin.rd_filters_alerts import (
            DEFAULT_ALERTS_REFERENCE,
            _read_alert_bytes,
        )

        _, _, digest = _read_alert_bytes(
            config.get("alerts_path", DEFAULT_ALERTS_REFERENCE),
            config.get("expected_alerts_sha256"),
        )
        return {"alerts_path": digest}
    if plugin_id == "chemistry.medchem_alerts":
        from molcat.plugins.builtin.medchem_alerts import _resolve_alerts_db
        from molcat.plugins.builtin.medchem_support import hash_data_file, import_medchem

        if config.get("alerts_db_path") is None:
            import_medchem()
        path = _resolve_alerts_db(config.get("alerts_db_path"))
        return {"alerts_db_path": hash_data_file(path, code="MEDCHEM_ALERTS_DB_INVALID")}
    if plugin_id == "chemistry.lilly_medchem":
        from molcat.plugins.builtin.lilly_medchem import (
            LillyMedchemConfig,
            _queries_digest,
            _resolve_queries,
        )

        queries = _resolve_queries(LillyMedchemConfig.model_validate(dict(config)))
        return {"queries_dir": _queries_digest(*queries)}

    files = {field: config[field] for field in _FILE_INPUTS.get(plugin_id, ()) if config.get(field)}
    if plugin_id == "synthesis.aizynthfinder":
        for role, path in config.get("dependency_files", {}).items():
            files[f"dependency_files.{role}"] = path
    if plugin_id == "derived.specificity_panel":
        for index, item in enumerate(config.get("panel", ())):
            for field in ("structure_path", "prepared_pdbqt_path", "reference_ligand_path"):
                if item.get(field):
                    files[f"panel.{index}.{field}"] = item[field]

    digests = {}
    for field, value in files.items():
        try:
            path = Path(value).expanduser()
            if plugin_id == "synthesis.scscore" and is_asset_reference(value):
                path = resolve_reference(value)
            digests[field] = sha256_file(path)
        except (OSError, ValueError) as error:
            raise PluginError(
                f"cannot verify external input {field}", code="RUNTIME_EXTERNAL_INPUT_INVALID",
                context={"plugin_id": plugin_id, "field": field, "path": value},
            ) from error
    for field, pin, code in (
        ("receptor_path", "receptor_sha256", "DOCKING_RECEPTOR_DIGEST_MISMATCH"),
        ("reference_path", "reference_sha256", "REFERENCE_SET_HASH_MISMATCH"),
        ("weights_path", "expected_weights_sha256", "SCSCORE_WEIGHTS_DIGEST_MISMATCH"),
    ):
        if field in digests and config.get(pin) and digests[field] != config[pin]:
            raise PluginError(f"{field} does not match its pinned digest", code=code)
    return digests


def configuration_identity(plugin_id, config):
    """Compare declared configuration without opening paths from a saved manifest."""
    identity = dict(config)
    if plugin_id not in REGISTERED_INPUT_PLUGINS:
        return identity
    from rdkit import rdBase

    # artifact_id names the complete immutable bundle, including its producer.
    identity.pop('path', None)
    selection = identity.pop('selection_path', None)
    if selection is not None:
        suffix = Path(selection).suffix.lower()
        # Parsing is semantic: equal bytes interpreted as CSV/TSV need not agree.
        identity['selection_format'] = ('parquet' if suffix == '.parquet'
            else 'tsv' if suffix in {'.tsv', '.tab'} else 'csv')
    identity['input_identity_schema'] = 'molcat.registered-content/v1'
    identity['runtime_rdkit_version'] = rdBase.rdkitVersion
    return identity


def verify_cache_inputs(stage):
    """Check the supplied locations even when a cached result already exists."""
    if stage.descriptor.id not in REGISTERED_INPUT_PLUGINS:
        return
    config = stage.config
    LocalArtifactStore(config['path'], create=False).verify(config['artifact_id'])
    selection = config.get('selection_path')
    if selection is not None and sha256_file(Path(selection)) != config['selection_sha256']:
        raise PluginError('parent selection changed', code='REGISTERED_SELECTION_CHANGED')
