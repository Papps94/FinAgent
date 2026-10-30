"""Small, account-verified catalog for chat-capable Responses models."""

from __future__ import annotations

import os
from functools import lru_cache
from time import monotonic

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from pydantic import BaseModel

load_dotenv()

# Curated Responses/function-calling models. The Models API gates which of
# these documented IDs the account can actually select. GPT-5 Mini's three
# levels were also confirmed with minimal Responses calls; xhigh was rejected.
STANDARD_EFFORTS = ("low", "medium", "high", "xhigh")
MODEL_SPECS: dict[str, tuple[str, tuple[str, ...]]] = {
    "gpt-6-astra": ("GPT-6 Astra", STANDARD_EFFORTS),
    "gpt-6.1-sol": ("GPT-6.1 Sol", STANDARD_EFFORTS),
    "gpt-6.1-terra": ("GPT-6.1 Terra", STANDARD_EFFORTS),
    "gpt-6-sol": ("GPT-6 Sol", STANDARD_EFFORTS),
    "gpt-6-luna": ("GPT-6 Luna", STANDARD_EFFORTS),
    "gpt-5.6-sol": ("GPT-5.6 Sol", STANDARD_EFFORTS),
    "gpt-5.6-terra": ("GPT-5.6 Terra", STANDARD_EFFORTS),
    "gpt-5.6-luna": ("GPT-5.6 Luna", STANDARD_EFFORTS),
    "gpt-5.5": ("GPT-5.5", STANDARD_EFFORTS),
    "gpt-5-mini": ("GPT-5 Mini", ("low", "medium", "high")),
}
DEFAULT_MODEL = "gpt-5.6-terra"


class ModelChoiceError(ValueError):
    """A requested conversation model is not available for this account."""


class ModelOption(BaseModel):
    id: str
    label: str
    verified: bool
    reasoning_efforts: list[str]


class ModelCatalog(BaseModel):
    models: list[ModelOption]
    default_model: str
    report_model: str | None
    report_reasoning_effort: str | None
    verification_available: bool


def configured_default() -> str:
    return os.getenv("OPENAI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def configured_report_model() -> str | None:
    return os.getenv("OPENAI_REPORT_MODEL", "").strip() or None


def configured_report_effort() -> str | None:
    return os.getenv("OPENAI_REPORT_REASONING_EFFORT", "").strip() or None


def supported_efforts(model: str) -> tuple[str, ...]:
    return MODEL_SPECS.get(model, ("", ()))[1]


@lru_cache(maxsize=2)
def _account_models(_window: int) -> frozenset[str] | None:
    """Read-only Models API lookup; cache avoids a network call per request."""
    if not os.getenv("OPENAI_API_KEY"):
        return None
    try:
        return frozenset(item.id for item in OpenAI(timeout=5, max_retries=0).models.list().data)
    except OpenAIError:
        return None


def model_catalog() -> ModelCatalog:
    available = _account_models(int(monotonic() // 600))
    default = configured_default()
    options = [ModelOption(id=model, label=label, verified=True,
                           reasoning_efforts=list(efforts))
               for model, (label, efforts) in MODEL_SPECS.items()
               if available is not None and model in available]
    if default not in {option.id for option in options}:
        label, efforts = MODEL_SPECS.get(default, (default, ()))
        options.insert(0, ModelOption(id=default, label=label,
                                      verified=available is not None and default in available,
                                      reasoning_efforts=list(efforts)))
    return ModelCatalog(models=options, default_model=default,
                        report_model=configured_report_model(),
                        report_reasoning_effort=configured_report_effort(),
                        verification_available=available is not None)


def validate_selected_model(model: str | None) -> str | None:
    """None means use the configured default; explicit choices must be verified."""
    if model is None:
        return None
    if model == configured_default():
        return model
    if model not in MODEL_SPECS or model not in {
        option.id for option in model_catalog().models if option.verified
    }:
        raise ModelChoiceError("The selected model is not available for this account")
    return model


def validate_selection(model: str | None, effort: str | None) -> tuple[str | None, str | None]:
    model = validate_selected_model(model)
    effective_model = model or configured_default()
    if effort is None:
        effort = "medium" if "medium" in supported_efforts(effective_model) else None
    if effort is not None and effort not in supported_efforts(effective_model):
        raise ModelChoiceError("The selected reasoning effort is not supported by this model")
    return model, effort
