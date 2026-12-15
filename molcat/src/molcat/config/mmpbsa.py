"""Validate comparable, source-backed MM/PBSA scores before shortlist allocation."""

from typing import Annotated, Any

from pydantic import Field, field_validator

from molcat.config.models import StrictFrozenModel


class MMPBSAScore(StrictFrozenModel):
    parent_id: str = Field(pattern=r"\S")
    score_kcal_mol: float
    protocol_id: str = Field(pattern=r"\S")
    n_observations: int = Field(ge=1)
    source_sha256: tuple[Annotated[str, Field(pattern=r"^[a-fA-F0-9]{64}$")], ...] = Field(
        min_length=1
    )

    @field_validator("source_sha256", mode="before")
    @classmethod
    def _sources(cls, value: Any) -> Any:
        return tuple(value) if isinstance(value, list) else value


def parse_mmpbsa_scores(value: object) -> tuple[MMPBSAScore, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError("mmpbsa_scores must be an array")
    rows = [MMPBSAScore.model_validate(item) for item in value]
    for row in rows:
        sources = {sha.lower() for sha in row.source_sha256}
        if len(sources) != row.n_observations or len(sources) != len(row.source_sha256):
            raise ValueError("mmpbsa_scores require one distinct source per observation")
    if len({r.protocol_id for r in rows}) > 1:
        raise ValueError("mmpbsa_scores require a single comparable protocol_id")
    if len({r.parent_id for r in rows}) != len(rows):
        raise ValueError("mmpbsa_scores require a unique record per parent_id")
    return tuple(sorted(rows, key=lambda row: row.parent_id))
