"""Request and response models for the FinAgent API."""

from pydantic import BaseModel, Field

from app.tool_trace import ToolTrace
from app.financial_report_models import ReportJob


class HealthResponse(BaseModel):
    status: str


class CompanySummary(BaseModel):
    id: str
    name: str
    industry: str


class Company(CompanySummary):
    headquarters: str
    description: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    conversation_id: str | None = None


class AnswerSource(BaseModel):
    source_id: str
    chunk_id: str
    company: str
    reporting_year: int
    document_type: str
    source_filename: str
    page_numbers: list[int]
    section_path: list[str]
    content_type: str
    similarity_score: float
    document_title: str | None = None
    statement_type: str | None = None
    evidence_text: str | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list[AnswerSource] = Field(default_factory=list)
    tool_trace: list[ToolTrace] | None = None
    conversation_id: str | None = None
    report_job: ReportJob | None = None
    model_used: str | None = None
    reasoning_effort_used: str | None = None


class ConversationRename(BaseModel):
    title: str = Field(min_length=1, max_length=120)


class ConversationCreate(BaseModel):
    model: str | None = None
    reasoning_effort: str | None = None


class ConversationModelUpdate(BaseModel):
    model: str | None = None
    reasoning_effort: str | None = None


class ConversationSummary(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int
    model: str | None = None
    reasoning_effort: str | None = None


class ConversationMessage(BaseModel):
    id: str
    sequence: int
    role: str
    content: str
    created_at: str
    sources: list[AnswerSource] = Field(default_factory=list)
    tool_trace: list[ToolTrace] | None = None
    report_job: ReportJob | None = None
    model_used: str | None = None
    reasoning_effort_used: str | None = None


class ConversationDetail(ConversationSummary):
    messages: list[ConversationMessage]
