"""Typed models for semantic mapping of reported rows to accounting concepts."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.statement_models import (
    MeasurePresentation,
    ReportedAttribution,
    StatementType,
    UnitKind,
    ValidationStatus,
)


class SemanticDecision(str, Enum):
    EQUIVALENT = "equivalent"
    NOT_EQUIVALENT = "not_equivalent"
    AMBIGUOUS = "ambiguous"
    INSUFFICIENT_CONTEXT = "insufficient_context"


class MappingConfidence(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class FinancialConceptDefinition(BaseModel):
    """Versioned accounting meaning and objective compatibility constraints."""

    model_config = ConfigDict(frozen=True)

    concept_id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    display_name: str = Field(min_length=1)
    accounting_meaning: str = Field(min_length=1)
    statement_types: tuple[StatementType, ...] = Field(min_length=1)
    unit_kinds: tuple[UnitKind, ...] = Field(min_length=1)
    allowed_presentations: tuple[MeasurePresentation, ...] = Field(min_length=1)
    allowed_attributions: tuple[ReportedAttribution, ...] = Field(min_length=1)
    distinctions: tuple[str, ...] = ()


class FinancialConceptCatalog(BaseModel):
    model_config = ConfigDict(frozen=True)

    version: str = Field(min_length=1)
    definitions: tuple[FinancialConceptDefinition, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_concepts(self) -> "FinancialConceptCatalog":
        identifiers = [definition.concept_id for definition in self.definitions]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("concept IDs must be unique within a catalog version")
        return self


class ConceptMappingCandidate(BaseModel):
    """One GPT semantic decision; Python still validates all objective fields."""

    model_config = ConfigDict(frozen=True)

    reported_measure_id: str = Field(min_length=1)
    decision: SemanticDecision
    concept_id: str | None = None
    alternative_concept_ids: tuple[str, ...] = ()
    confidence: MappingConfidence
    explanation: str = Field(min_length=1)
    evidence_span_ids: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_decision_shape(self) -> "ConceptMappingCandidate":
        if self.decision == SemanticDecision.EQUIVALENT and not self.concept_id:
            raise ValueError("equivalent decisions require concept_id")
        if self.decision != SemanticDecision.EQUIVALENT and self.concept_id is not None:
            raise ValueError("only equivalent decisions may set concept_id")
        if self.decision == SemanticDecision.AMBIGUOUS and not self.alternative_concept_ids:
            raise ValueError("ambiguous decisions require alternatives")
        return self


class ConceptMappingBatch(BaseModel):
    model_config = ConfigDict(frozen=True)

    statement_id: str = Field(min_length=1)
    mappings: tuple[ConceptMappingCandidate, ...] = ()

    @model_validator(mode="after")
    def unique_measures(self) -> "ConceptMappingBatch":
        identifiers = [mapping.reported_measure_id for mapping in self.mappings]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("a reported measure may appear only once")
        return self


class ConceptMappingRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    mapping_id: str
    reported_measure_id: str
    original_label: str
    decision: SemanticDecision
    concept_id: str | None = None
    alternative_concept_ids: tuple[str, ...] = ()
    confidence: MappingConfidence
    explanation: str
    evidence_span_ids: tuple[str, ...]
    validation_status: ValidationStatus
    validation_issues: tuple[str, ...] = ()


class ConceptMappingRun(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: str
    cache_key: str
    statement_id: str
    statement_source_sha256: str
    company: str
    reporting_year: int
    catalog_version: str
    catalog_sha256: str
    mapper_provider: str
    mapper_model: str
    mapping_schema_version: str
    mapping_prompt_version: str
    validation_status: ValidationStatus
    validation_issues: tuple[str, ...] = ()
    mappings: tuple[ConceptMappingRecord, ...] = ()
    usage: dict[str, int] = Field(default_factory=dict)

