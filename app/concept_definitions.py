"""Versioned, issuer-neutral accounting concept definitions.

Definitions describe accounting meaning. They intentionally contain no issuer
names, source labels, aliases, or regular expressions.
"""

from __future__ import annotations

import hashlib

from app.concept_models import FinancialConceptCatalog, FinancialConceptDefinition
from app.statement_models import (
    MeasurePresentation as Presentation,
    ReportedAttribution as Attribution,
    StatementType,
    UnitKind,
)


CONCEPT_CATALOG_VERSION = "income-statement-concepts-v1"

_PRIMARY = (Presentation.PRIMARY_REPORTED,)
_PRIMARY_OTHER = (Presentation.PRIMARY_REPORTED, Presentation.OTHER)
_TOTAL = (Attribution.TOTAL, Attribution.NOT_APPLICABLE)
_NA_TOTAL = (Attribution.NOT_APPLICABLE, Attribution.TOTAL)
_MONEY = (UnitKind.MONETARY,)
_INCOME = (StatementType.CONSOLIDATED_INCOME_STATEMENT,)


def _definition(
    concept_id: str,
    display_name: str,
    meaning: str,
    *,
    presentations: tuple[Presentation, ...] = _PRIMARY_OTHER,
    attributions: tuple[Attribution, ...] = _NA_TOTAL,
    unit_kinds: tuple[UnitKind, ...] = _MONEY,
    distinctions: tuple[str, ...] = (),
    statement_types: tuple[StatementType, ...] = _INCOME,
) -> FinancialConceptDefinition:
    return FinancialConceptDefinition(
        concept_id=concept_id,
        display_name=display_name,
        accounting_meaning=meaning,
        statement_types=statement_types,
        unit_kinds=unit_kinds,
        allowed_presentations=presentations,
        allowed_attributions=attributions,
        distinctions=distinctions,
    )


INCOME_STATEMENT_CONCEPTS = FinancialConceptCatalog(
    version=CONCEPT_CATALOG_VERSION,
    definitions=(
        _definition("revenue", "Revenue", "Primary revenue earned from the entity's ordinary operating activities, excluding a separately presented broader total.", presentations=_PRIMARY, distinctions=("total_revenue", "other_income")),
        _definition("total_revenue", "Total revenue", "Explicit aggregate revenue that includes primary revenue plus separately reported additions.", presentations=(Presentation.OTHER,), distinctions=("revenue",)),
        _definition("other_income", "Other income", "Income presented separately from primary revenue and operating profit."),
        _definition("income_from_operations_before_expenses", "Income from operations before expenses", "Revenue plus other operating income before the statement's operating expense rows."),
        _definition("cost_of_sales", "Cost of sales", "Costs directly attributed to revenue-generating goods or services."),
        _definition("gross_profit", "Gross profit or gross margin", "Revenue less cost of sales before other operating expenses."),
        _definition("selling_expenses", "Selling expenses", "Selling, distribution, or commercial expenses."),
        _definition("administrative_expenses", "Administrative expenses", "General and administrative expenses."),
        _definition("research_development_expenses", "Research and development expenses", "Research and development expense recognized in profit or loss."),
        _definition("change_in_inventories", "Change in inventories", "Income-statement change in finished goods and work in progress."),
        _definition("capitalized_production", "Capitalized production", "Own work or production capitalized during the period."),
        _definition("raw_materials_consumables", "Raw materials and consumables", "Raw materials and consumables used as operating expense."),
        _definition("personnel_costs", "Personnel costs", "Employee, staff, or personnel costs."),
        _definition("operating_taxes", "Operating taxes", "Taxes and levies presented as operating expenses, excluding income tax."),
        _definition("depreciation_amortization_provisions", "Depreciation, amortization and provisions", "Depreciation, amortization, impairment or provision charge presented as a combined operating row."),
        _definition("asset_impairment", "Asset impairment", "Impairment gains or losses presented as a distinct operating row."),
        _definition("operating_expenses", "Operating expenses", "Aggregate operating expenses before an operating profit subtotal."),
        _definition("share_profit_equity_method", "Share of profit from equity-accounted investments", "Share of profit or loss of associates, joint ventures, or other equity-accounted investments."),
        _definition("other_recurring_operating_items", "Other recurring operating items", "Other operating income or expense explicitly classified as recurring.", presentations=(Presentation.RECURRING,)),
        _definition("recurring_operating_profit", "Recurring operating profit", "Operating profit explicitly limited to recurring activities or items.", presentations=(Presentation.RECURRING,), distinctions=("operating_profit", "operating_profit_ordinary_activities")),
        _definition("other_non_recurring_operating_items", "Other non-recurring operating items", "Operating income or expense explicitly classified as non-recurring.", presentations=(Presentation.OTHER,)),
        _definition("operating_profit_ordinary_activities", "Operating profit from ordinary activities", "Operating profit explicitly defined for ordinary activities.", presentations=(Presentation.ORDINARY_ACTIVITIES,), distinctions=("operating_profit", "recurring_operating_profit")),
        _definition("operating_profit", "Operating profit", "Reported operating result after operating items, without a recurring, adjusted, segment, or ordinary-activities qualification.", presentations=_PRIMARY, distinctions=("recurring_operating_profit", "operating_profit_ordinary_activities")),
        _definition("share_based_payments", "Share-based payments", "Expense or income arising from share-based payment arrangements."),
        _definition("interest_income", "Interest income", "Interest income from financing or cash positions."),
        _definition("interest_expense", "Interest expense", "Interest expense on financing obligations."),
        _definition("cost_gross_financial_debt", "Cost of gross financial debt", "Finance cost measured before cash investment income."),
        _definition("financial_income_cash_investments", "Financial income from cash investments", "Finance income earned on cash investments."),
        _definition("cost_net_financial_debt", "Cost of net financial debt", "Net finance cost after specified finance income offsets."),
        _definition("foreign_exchange_result", "Foreign exchange result", "Foreign exchange gain or loss presented in finance results."),
        _definition("other_financial_result", "Other financial result", "Financial income or expense outside separately identified interest, debt, cash-investment, or foreign-exchange rows."),
        _definition("net_financial_result", "Net financial result", "Aggregate financial income or expense for the period."),
        _definition("profit_before_tax", "Profit before tax", "Profit or loss after operating and financial results but before income tax."),
        _definition("income_tax", "Income tax", "Income tax expense or benefit on profit for the period."),
        _definition("net_income_total", "Total net income", "Profit or loss for the period before allocation between owners and non-controlling interests.", attributions=(Attribution.TOTAL,), distinctions=("net_income_attributable_owners", "net_income_attributable_nci")),
        _definition("net_income_attributable_owners", "Net income attributable to owners", "Net income allocated to owners or equity holders of the parent.", attributions=(Attribution.OWNERS_OF_PARENT,), distinctions=("net_income_total", "net_income_attributable_nci")),
        _definition("net_income_attributable_nci", "Net income attributable to non-controlling interests", "Net income allocated to non-controlling interests.", attributions=(Attribution.NON_CONTROLLING_INTERESTS,), distinctions=("net_income_total", "net_income_attributable_owners")),
        _definition("basic_eps", "Basic earnings per share", "Basic earnings per ordinary share for the period.", attributions=(Attribution.OWNERS_OF_PARENT, Attribution.UNKNOWN), unit_kinds=(UnitKind.PER_SHARE,)),
        _definition("diluted_eps", "Diluted earnings per share", "Diluted earnings per ordinary share after potential dilution.", attributions=(Attribution.OWNERS_OF_PARENT, Attribution.UNKNOWN), unit_kinds=(UnitKind.PER_SHARE,)),
    ),
)


_BALANCE = (StatementType.CONSOLIDATED_BALANCE_SHEET,)
_CASH_FLOW = (StatementType.CONSOLIDATED_CASH_FLOW_STATEMENT,)


def _balance_definition(
    concept_id: str, display_name: str, meaning: str, *,
    attributions: tuple[Attribution, ...] = _NA_TOTAL,
    distinctions: tuple[str, ...] = (),
) -> FinancialConceptDefinition:
    return _definition(
        concept_id, display_name, meaning,
        statement_types=_BALANCE,
        attributions=attributions,
        distinctions=distinctions,
    )


BALANCE_SHEET_CONCEPTS = FinancialConceptCatalog(
    version="balance-sheet-concepts-v1",
    definitions=(
        _balance_definition("total_assets", "Total assets", "Aggregate assets of the consolidated group, including current and non-current assets.", distinctions=("current_assets", "noncurrent_assets")),
        _balance_definition("current_assets", "Current assets", "Aggregate assets expected to be realized or consumed in the operating cycle or within twelve months.", distinctions=("total_assets",)),
        _balance_definition("noncurrent_assets", "Non-current assets", "Aggregate assets outside current assets."),
        _balance_definition("cash_and_cash_equivalents", "Cash and cash equivalents", "Cash and highly liquid cash equivalents shown as an asset at the reporting date, excluding broader cash management assets."),
        _balance_definition("inventories", "Inventories", "Inventories or work in progress recognized as assets."),
        _balance_definition("trade_receivables", "Trade receivables", "Receivables from customers for goods or services, excluding unrelated financial assets."),
        _balance_definition("property_plant_equipment", "Property, plant and equipment", "Tangible operating property, plant and equipment assets."),
        _balance_definition("intangible_assets", "Intangible assets", "Non-physical assets excluding separately reported goodwill."),
        _balance_definition("goodwill", "Goodwill", "Goodwill from business combinations."),
        _balance_definition("total_equity", "Total equity", "Aggregate equity of owners and non-controlling interests.", attributions=_TOTAL, distinctions=("equity_attributable_to_owners",)),
        _balance_definition("equity_attributable_to_owners", "Equity attributable to owners", "Consolidated equity attributable to the parent company's owners only.", attributions=(Attribution.OWNERS_OF_PARENT,), distinctions=("total_equity",)),
        _balance_definition("non_controlling_interests_equity", "Non-controlling interests in equity", "Equity attributable to non-controlling interests.", attributions=(Attribution.NON_CONTROLLING_INTERESTS,)),
        _balance_definition("total_liabilities", "Total liabilities", "All consolidated obligations excluding equity.", distinctions=("current_liabilities", "noncurrent_liabilities")),
        _balance_definition("current_liabilities", "Current liabilities", "Aggregate obligations due within the operating cycle or twelve months.", distinctions=("total_liabilities",)),
        _balance_definition("noncurrent_liabilities", "Non-current liabilities", "Aggregate obligations outside current liabilities."),
        _balance_definition("total_debt", "Total interest-bearing debt", "An explicitly reported aggregate of interest-bearing borrowing obligations; do not infer by summing selected debt rows.", distinctions=("current_borrowings", "noncurrent_borrowings")),
        _balance_definition("current_borrowings", "Current borrowings", "Short-term interest-bearing borrowings and current debt, excluding non-debt current liabilities."),
        _balance_definition("noncurrent_borrowings", "Non-current borrowings", "Long-term interest-bearing borrowing obligations, excluding non-debt liabilities."),
        _balance_definition("total_equity_and_liabilities", "Total equity and liabilities", "Balance-sheet control total combining equity and liabilities, distinct from total liabilities."),
    ),
)


CASH_FLOW_CONCEPTS = FinancialConceptCatalog(
    version="cash-flow-concepts-v1",
    definitions=(
        _definition("operating_cash_flow", "Net cash from operating activities", "Net cash provided by or used in operating activities after operating cash adjustments, distinct from cash generated before working capital.", statement_types=_CASH_FLOW, distinctions=("cash_generated_before_working_capital",)),
        _definition("investing_cash_flow", "Net cash from investing activities", "Net cash provided by or used in investing activities, not an individual capital expenditure row.", statement_types=_CASH_FLOW),
        _definition("financing_cash_flow", "Net cash from financing activities", "Net cash provided by or used in financing activities.", statement_types=_CASH_FLOW),
        _definition("cash_generated_before_working_capital", "Cash generated before working capital", "Cash generated from operations before changes in working capital and other operating cash flow adjustments.", statement_types=_CASH_FLOW, distinctions=("operating_cash_flow",)),
        _definition("capital_expenditure", "Capital expenditure", "Cash paid to acquire property, plant, equipment or intangible assets, excluding broader investing cash flow totals.", statement_types=_CASH_FLOW),
        _definition("income_taxes_paid", "Income taxes paid", "Cash income taxes paid during the period.", statement_types=_CASH_FLOW),
        _definition("interest_paid", "Interest paid", "Cash interest paid during the period.", statement_types=_CASH_FLOW),
        _definition("dividends_paid_owners", "Dividends paid to owners", "Cash dividends distributed to owners of the parent.", statement_types=_CASH_FLOW, attributions=(Attribution.OWNERS_OF_PARENT, Attribution.TOTAL, Attribution.NOT_APPLICABLE)),
        _definition("cash_beginning_period", "Cash at beginning of period", "Cash and cash equivalents at the beginning of the cash flow period.", statement_types=_CASH_FLOW),
        _definition("cash_end_period", "Cash at end of period", "Cash and cash equivalents at the end of the cash flow period.", statement_types=_CASH_FLOW),
        _definition("net_change_cash", "Net change in cash", "Net increase or decrease in cash and cash equivalents during the period.", statement_types=_CASH_FLOW),
    ),
)


def catalog_for_statement_type(statement_type: StatementType) -> FinancialConceptCatalog:
    return {
        StatementType.CONSOLIDATED_INCOME_STATEMENT: INCOME_STATEMENT_CONCEPTS,
        StatementType.CONSOLIDATED_BALANCE_SHEET: BALANCE_SHEET_CONCEPTS,
        StatementType.CONSOLIDATED_CASH_FLOW_STATEMENT: CASH_FLOW_CONCEPTS,
    }[statement_type]


def catalog_sha256(catalog: FinancialConceptCatalog = INCOME_STATEMENT_CONCEPTS) -> str:
    payload = catalog.model_dump_json(exclude_none=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

