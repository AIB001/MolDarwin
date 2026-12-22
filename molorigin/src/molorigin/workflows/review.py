"""Validate an agent's explicit curation against a collected dossier and retain conflicts."""

import hashlib
import json
from collections import defaultdict
from decimal import Decimal
from typing import Literal

from pydantic import Field, model_validator

from ..models import InputModel

ReferenceSource = Literal["europepmc", "chembl", "rcsb", "bindingdb", "pubchem"]


class EvidenceReference(InputModel):
    source: ReferenceSource
    record_id: str
    locator: str = Field(min_length=1)
    url: str = Field(pattern=r"^https://")


class Measurement(InputModel):
    endpoint: str = Field(min_length=1)
    value: float = Field(allow_inf_nan=False)
    unit: str
    relation: Literal["=", "<", ">", "<=", ">=", "~"] = "="
    error: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    assay: str = Field(min_length=1)
    context: str = Field(min_length=1)
    reference: EvidenceReference
    comparison_group: str | None = None


class Candidate(InputModel):
    candidate_id: str = Field(min_length=1)
    label: str
    modality: Literal["small_molecule", "peptide", "other"]
    activity_direction: Literal[
        "inhibitor", "agonist", "antagonist", "positive_modulator", "negative_modulator", "unknown"
    ] = "unknown"
    mechanism: Literal[
        "ppi_disruption",
        "rna_binding_inhibition",
        "nuclease_inhibition",
        "direct_target_inhibition",
        "binding_only",
        "indirect",
        "computational",
        "receptor_activation",
        "positive_allosteric_modulation",
    ]
    status: Literal[
        "supported",
        "screening_hit",
        "weak",
        "binding_only",
        "indirect",
        "computational_only",
        "needs_review",
    ]
    evidence_level: Literal["fulltext_reviewed", "abstract_reviewed", "database_only"]
    target_accessions: list[str]
    references: list[EvidenceReference] = Field(min_length=1)
    measurements: list[Measurement] = Field(default_factory=list)
    identities: list[dict] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def separate_predictions(self):
        if self.mechanism == "computational" and self.status != "computational_only":
            raise ValueError(
                "Computational-only evidence cannot be labeled experimentally supported"
            )
        return self


class PaperReview(InputModel):
    pmid: str
    decision: Literal["included", "excluded", "duplicate_evidence", "needs_review"]
    reason: str


class Knowledge(InputModel):
    """Agent-authored synthesis; useful conditions stay beside the conclusion."""
    statement: str = Field(min_length=1)
    conditions: dict
    implications: list[str]
    limitations: list[str]
    references: list[EvidenceReference] = Field(min_length=1)
    basis: Literal["reported_observation", "authors_interpretation", "agent_inference"]


class Curation(InputModel):
    schema_version: Literal["1"] = "1"
    reviewed_at: str
    method: str = "Agent review of primary abstracts/full text; not automatic extraction."
    candidates: list[Candidate]
    papers_reviewed: list[PaperReview]
    limitations: list[str]
    knowledge: list[Knowledge] = Field(default_factory=list)


def normalized_measurement(measurement: Measurement):
    row = measurement.model_dump()
    factors = {
        "M": "1",
        "mM": "0.001",
        "uM": "0.000001",
        "µM": "0.000001",
        "μM": "0.000001",
        "nM": "0.000000001",
        "pM": "0.000000000001",
    }
    if measurement.unit in factors:
        factor = Decimal(factors[measurement.unit])
        row["value_molar"] = float(Decimal(str(measurement.value)) * factor)
        row["error_molar"] = (
            float(Decimal(str(measurement.error)) * factor)
            if measurement.error is not None
            else None
        )
    return row


def reference_index(dossier):
    index = set()
    for p in dossier["papers"]:
        if p["source"] == "MED":
            index.add(("europepmc", p["id"]))
    for pmcid, passages in dossier["fulltexts"].items():
        if passages:
            index.add(("europepmc", pmcid))
    for section, field in [
        ("assay", "assay_chembl_id"),
        ("document", "document_chembl_id"),
        ("molecule", "molecule_chembl_id"),
    ]:
        for row in dossier["chembl_details"][section]:
            index.add(("chembl", row[field]))
    for row in [*dossier["activities"], *dossier.get("assay_mention_activities", [])]:
        index.add(("chembl", str(row["record"]["activity_id"])))
    for row in dossier["structures"]:
        index.add(("rcsb", row["rcsb_id"]))
    for row in dossier["ccd_ligands"]:
        index.add(("rcsb", row["chem_comp"]["id"]))
    for row in dossier.get("pubchem", []):
        index.add(("pubchem", str(row["CID"])))
    for row in dossier["bindingdb"]:
        index.add(("bindingdb", bindingdb_evidence_id(row["record"])))
    # Optional agent follow-ups retain the same QueryResult contract.
    for result in dossier.get("followups", []):
        if result["source"] == "pubchem":
            for row in result["records"]:
                if "CID" in row:
                    index.add(("pubchem", str(row["CID"])))
    return index


def bindingdb_evidence_id(record):
    """REST has no unique measurement ID; label this explicitly as a local row hash."""
    return "row-sha256:" + hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def reference_target_index(dossier):
    """Map target-bound records to their retrievals, not the whole search scope.

    An empty set means the source target could not be resolved. Papers and
    chemical identity records have no target constraint and are absent.
    """
    names = defaultdict(set)
    for target in dossier["targets"]:
        accession = target["accession"]
        names[accession].add(accession)
        if target.get("input"):
            names[target["input"]].add(accession)

    def resolve(name):
        matches = names.get(name, set())
        return matches if len(matches) == 1 else set()

    chembl_targets = defaultdict(set)
    for item in dossier.get("chembl_targets", []):
        if item.get("accepted"):
            target_id = item["record"]["target_chembl_id"]
            chembl_targets[target_id].update(resolve(item["input_target"]))

    scopes = defaultdict(set)
    for section in ("activities", "assay_mention_activities"):
        for item in dossier.get(section, []):
            record = item["record"]
            mapped = chembl_targets.get(record.get("target_chembl_id"))
            accessions = resolve(item.get("input_target"))
            if mapped is not None:
                accessions = accessions & mapped if item.get("input_target") else mapped
            scopes["chembl", str(record["activity_id"])].update(accessions)
            if record.get("assay_chembl_id"):
                scopes["chembl", record["assay_chembl_id"]].update(accessions)
    for item in dossier.get("bindingdb", []):
        key = ("bindingdb", bindingdb_evidence_id(item["record"]))
        scopes[key].update(resolve(item.get("input_target")))
    for pdb_id, inputs in dossier.get("structure_hits", {}).items():
        for name in inputs:
            scopes["rcsb", pdb_id].update(resolve(name))
    return dict(scopes)


def integrate_review(dossier, curation: Curation):
    """Link reviewed assertions to fetched records, without pretending to validate their science."""
    index = reference_index(dossier)
    scopes = reference_target_index(dossier)
    for item in curation.knowledge:
        for ref in item.references:
            if (ref.source, ref.record_id) not in index:
                raise ValueError(f"Unfetched knowledge basis: {ref.source}:{ref.record_id}")
            if ref.source == "europepmc" and ref.record_id.startswith("PMC"):
                passages = dossier["fulltexts"][ref.record_id]
                if not any(ref.locator in {p["block_id"], p["locator"]} for p in passages):
                    raise ValueError(f"Unknown full-text locator: {ref.record_id}:{ref.locator}")
    targets = {t["accession"] for t in dossier["targets"]}
    candidates, conflicts, identities, ids = [], [], defaultdict(list), set()
    for candidate in curation.candidates:
        if candidate.candidate_id in ids:
            raise ValueError("Duplicate candidate_id; use DOI-scoped labels")
        ids.add(candidate.candidate_id)
        declared = set(candidate.target_accessions)
        if not declared <= targets:
            raise ValueError(f"{candidate.label}: target is outside the resolved search scope")
        refs = [*candidate.references, *(m.reference for m in candidate.measurements)]
        for ref in refs:
            if (ref.source, ref.record_id) not in index:
                raise ValueError(f"Unfetched evidence: {ref.source}:{ref.record_id}")
            scope = scopes.get((ref.source, ref.record_id))
            if scope is not None and declared.isdisjoint(scope):
                raise ValueError(
                    f"{candidate.candidate_id}: target mismatch for {ref.source}:{ref.record_id}; "
                    f"declared {sorted(declared)}, retrieved for {sorted(scope)}"
                )
            if ref.source == "europepmc" and ref.record_id.startswith("PMC"):
                passages = dossier["fulltexts"][ref.record_id]
                if not any(ref.locator in {p["block_id"], p["locator"]} for p in passages):
                    raise ValueError(f"Unknown full-text locator: {ref.record_id}:{ref.locator}")
        row = candidate.model_dump()
        row["measurements"] = [normalized_measurement(m) for m in candidate.measurements]
        groups = defaultdict(list)
        for m in row["measurements"]:
            ref = m["reference"]
            scope = scopes.get((ref["source"], ref["record_id"]))
            if scope is not None:
                m["target_accessions"] = sorted(declared & scope)
            if m["comparison_group"] and m["relation"] == "=" and m.get("value_molar", 0) > 0:
                scope_key = tuple(m.get("target_accessions", sorted(declared)))
                groups[(m["comparison_group"], m["endpoint"], scope_key)].append(m)
        for (group, endpoint, scope_key), ms in groups.items():
            values = [m["value_molar"] for m in ms]
            if len(values) > 1 and max(values) / min(values) >= 100:
                conflicts.append(
                    {
                        "candidate_id": candidate.candidate_id,
                        "target_accessions": list(scope_key),
                        "endpoint": endpoint,
                        "comparison_group": group,
                        "fold_difference": max(values) / min(values),
                        "status": "unresolved",
                        "action": "Retain both; review source units/assay.",
                        "measurements": ms,
                    }
                )
        for identity in candidate.identities:
            key = identity.get("inchikey")
            if key and identity.get("status") == "verified":
                identities[key].append(candidate.candidate_id)
        candidates.append(row)
    reviewed = {p.pmid for p in curation.papers_reviewed}
    if len(reviewed) != len(curation.papers_reviewed):
        raise ValueError("Each paper must have one review decision")
    for pmid in reviewed:
        if ("europepmc", pmid) not in index:
            raise ValueError(f"Unfetched reviewed paper: {pmid}")
    remaining = [
        p for p in dossier["review_queue"] if p["source"] != "MED" or p["id"] not in reviewed
    ]
    return {
        "schema_version": "1",
        "reviewed_at": curation.reviewed_at,
        "method": curation.method,
        "candidates": candidates,
        "conflicts": conflicts,
        "identity_groups": dict(identities),
        "papers_reviewed": [p.model_dump() for p in curation.papers_reviewed],
        "unreviewed_paper_count": len(remaining),
        "limitations": curation.limitations,
        "coverage": dossier["coverage"],
        "claim": "Reviewed candidates within declared coverage; not all known inhibitors.",
        **(
            {"knowledge": [k.model_dump() for k in curation.knowledge]}
            if curation.knowledge
            else {}
        ),
    }


def knowledge_context(reviewed):
    """Deliver the host's synthesis without re-emitting every assay or source row."""
    return {
        "knowledge": [{k: v for k, v in item.items() if k != "references"}
                      for item in reviewed.get("knowledge", [])],
        "limitations": reviewed["limitations"],
        "conflicts": [{k: v for k, v in row.items() if k != "measurements"}
                      for row in reviewed["conflicts"]],
        "unreviewed_paper_count": reviewed["unreviewed_paper_count"],
        "coverage": reviewed["coverage"],
        "basis": "agent-authored synthesis; full reviewed material retains source references",
    }
