"""Cross-pillar fail-closed artifact bridges (MolOrigin <-> MolCat <-> PRISM)."""

from __future__ import annotations

from .campaign import CAMPAIGN_SCHEMA, run_dmta_campaign
from .cat_to_origin import (
    BRIDGE_SCHEMA as CAT_TO_ORIGIN_SCHEMA,
)
from .cat_to_origin import (
    build_cat_to_origin_manifest,
)
from .cat_to_prism import (
    BRIDGE_SCHEMA as CAT_TO_PRISM_SCHEMA,
)
from .cat_to_prism import (
    DEFAULT_MIN_Z_SPREAD,
    UNCERTAINTY_ROUTER_SCHEMA,
    ParsedMolRecord,
    parse_molblock,
    route_candidates_by_uncertainty,
    sha256_bytes,
    sha256_file,
    split_sdf_records,
    summarize_rejection_codes,
    validate_cat_to_prism,
    validate_pdb_file,
)
from .origin_to_cat import (
    BRIDGE_SCHEMA as ORIGIN_TO_CAT_SCHEMA,
)
from .origin_to_cat import (
    build_origin_to_cat_manifest,
)
from .prism_to_cat import (
    BRIDGE_SCHEMA as PRISM_TO_CAT_SCHEMA,
)
from .prism_to_cat import (
    DMTA_FEEDBACK_SCHEMA,
    EVIDENCE_CLASS_MEASURED,
    build_prism_to_cat_handoff,
    extract_prism_measurements,
    validate_prism_generation,
)

__all__ = [
    "CAMPAIGN_SCHEMA",
    "CAT_TO_ORIGIN_SCHEMA",
    "CAT_TO_PRISM_SCHEMA",
    "DEFAULT_MIN_Z_SPREAD",
    "DMTA_FEEDBACK_SCHEMA",
    "EVIDENCE_CLASS_MEASURED",
    "ORIGIN_TO_CAT_SCHEMA",
    "PRISM_TO_CAT_SCHEMA",
    "ParsedMolRecord",
    "UNCERTAINTY_ROUTER_SCHEMA",
    "build_cat_to_origin_manifest",
    "build_origin_to_cat_manifest",
    "build_prism_to_cat_handoff",
    "extract_prism_measurements",
    "parse_molblock",
    "route_candidates_by_uncertainty",
    "run_dmta_campaign",
    "sha256_bytes",
    "sha256_file",
    "split_sdf_records",
    "summarize_rejection_codes",
    "validate_cat_to_prism",
    "validate_pdb_file",
    "validate_prism_generation",
]
