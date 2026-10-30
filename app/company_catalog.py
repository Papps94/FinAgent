"""Read-only company and year coverage assembled from existing stores."""

from __future__ import annotations

from pathlib import Path
import sqlite3

from pydantic import BaseModel, Field

from app.analysis_statements import read_statements
from app.data import COMPANIES
from app.document_store import DocumentJobStore
from app.fact_repository import FactRepository, company_id_for_name
from app.fact_store import FactVerificationStatus
from app.financial_facts import DataStatus
from app.knowledge_compatibility import convert_mapping_run_to_financial_facts
from app.statement_models import StatementInventory
from app.concept_models import ConceptMappingRun
from app.accounting_basis_models import AccountingBasisQualification
from app.statement_extraction import DEFAULT_KNOWLEDGE_DATABASE


class YearCoverage(BaseModel):
    fiscal_year: int
    document_ids: list[str] = Field(default_factory=list)
    indexed_document_count: int = 0
    verified_fact_count: int = 0
    validated_knowledge_fact_count: int = 0
    cached_statement_types: list[str] = Field(default_factory=list)
    readiness: str


class CompanyCatalogEntry(BaseModel):
    company_id: str
    name: str
    industry: str | None = None
    headquarters: str | None = None
    description: str | None = None
    has_profile: bool = False
    years: list[YearCoverage] = Field(default_factory=list)


def _cached_knowledge_facts(database: Path) -> tuple[dict[tuple[str, int], set[str]], dict[str, str]]:
    """Read already validated mappings in SQLite without creating tables or calling a model."""
    if not database.is_file():
        return {}, {}
    connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        inventories = connection.execute(
            "SELECT inventory_json FROM extraction_runs "
            "WHERE status='completed' AND inventory_json IS NOT NULL "
            "ORDER BY completed_at, created_at"
        ).fetchall()
        mappings = connection.execute(
            "SELECT statement_id, result_json FROM concept_mapping_runs "
            "WHERE status='completed' AND result_json IS NOT NULL "
            "ORDER BY completed_at, created_at"
        ).fetchall()
        qualifications = connection.execute(
            "SELECT statement_id, result_json FROM accounting_basis_qualification_runs "
            "WHERE validation_status='validated' ORDER BY created_at"
        ).fetchall()
    finally:
        connection.close()
    latest_inventory = {}
    for (payload,) in inventories:
        try:
            inventory = StatementInventory.model_validate_json(payload)
        except ValueError:
            continue
        latest_inventory[inventory.statement_id] = inventory
    latest_mapping = dict(mappings)
    latest_qualification = dict(qualifications)
    result: dict[tuple[str, int], set[str]] = {}
    names: dict[str, str] = {}
    for statement_id, inventory in latest_inventory.items():
        if statement_id not in latest_mapping:
            continue
        try:
            mapping = ConceptMappingRun.model_validate_json(latest_mapping[statement_id])
            qualification = (AccountingBasisQualification.model_validate_json(latest_qualification[statement_id])
                             if statement_id in latest_qualification else None)
            compatible = convert_mapping_run_to_financial_facts(
                inventory, mapping, accounting_basis_qualification=qualification)
        except ValueError:
            continue
        for fact in compatible.facts:
            company_id = company_id_for_name(fact.company)
            names.setdefault(company_id, fact.company)
            key = (company_id, fact.fiscal_period.fiscal_year)
            result.setdefault(key, set()).add(fact.fact_id)
    return result, names


def company_catalog(
    document_store: DocumentJobStore,
    *,
    repository: FactRepository | None = None,
    knowledge_database: Path = DEFAULT_KNOWLEDGE_DATABASE,
) -> list[CompanyCatalogEntry]:
    """Show coverage without starting extraction or inferring verified facts from indexing."""
    profiles = {company_id: data for company_id, data in COMPANIES.items()}
    names = {company_id: data["name"] for company_id, data in profiles.items()}
    pairs: dict[tuple[str, int], dict[str, object]] = {}
    for stored in document_store.list():
        document = stored.document
        company_id = company_id_for_name(document.company)
        names.setdefault(company_id, document.company)
        pair = pairs.setdefault((company_id, document.reporting_year),
                                {"document_ids": [], "verified_fact_ids": set()})
        if document.status.value == "completed":
            pair["document_ids"].append(document.document_id)

    for record in (repository or FactRepository()).records():
        if record.verification_status != FactVerificationStatus.VERIFIED or record.fact.status != DataStatus.AVAILABLE:
            continue
        company_id = company_id_for_name(record.company)
        names.setdefault(company_id, record.company)
        pair = pairs.setdefault((company_id, record.reporting_year),
                                {"document_ids": [], "verified_fact_ids": set()})
        pair["verified_fact_ids"].add(record.fact.fact_id)

    try:
        knowledge_facts, knowledge_names = _cached_knowledge_facts(knowledge_database)
    except (OSError, sqlite3.Error):
        knowledge_facts, knowledge_names = {}, {}
    for company_id, name in knowledge_names.items():
        names.setdefault(company_id, name)
    for (company_id, year), fact_ids in knowledge_facts.items():
        pair = pairs.setdefault((company_id, year),
                                {"document_ids": [], "verified_fact_ids": set()})
        pair["knowledge_fact_ids"] = fact_ids

    entries: list[CompanyCatalogEntry] = []
    for company_id, name in sorted(names.items(), key=lambda item: item[1].casefold()):
        profile = profiles.get(company_id)
        years: list[YearCoverage] = []
        for (pair_company, year), values in sorted(pairs.items(), reverse=True):
            if pair_company != company_id:
                continue
            document_ids = sorted(values["document_ids"])
            fact_count = len(values["verified_fact_ids"])
            knowledge_count = len(values.get("knowledge_fact_ids", ()))
            try:
                statement_types = sorted({item["statement_type"] for item in
                                          read_statements(knowledge_database, company_id, year).statements})
            except (OSError, ValueError, sqlite3.Error):
                statement_types = []
            readiness = ("validated_knowledge" if knowledge_count else
                         "validated_facts" if fact_count else
                         "statement_data" if statement_types else
                         "indexed_only" if document_ids else "no_indexed_report")
            years.append(YearCoverage(
                fiscal_year=year,
                document_ids=document_ids,
                indexed_document_count=len(document_ids),
                verified_fact_count=fact_count,
                validated_knowledge_fact_count=knowledge_count,
                cached_statement_types=statement_types,
                readiness=readiness,
            ))
        entries.append(CompanyCatalogEntry(
            company_id=company_id,
            name=profile["name"] if profile else name,
            industry=profile["industry"] if profile else None,
            headquarters=profile["headquarters"] if profile else None,
            description=profile["description"] if profile else None,
            has_profile=profile is not None,
            years=years,
        ))
    return entries
