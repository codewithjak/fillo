from pathlib import Path

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, HttpUrl, field_validator

from app.agent.schemas import FormInspection, GoalPlan, IntakeProposal, ProposalEvidence


class DocOutput(BaseModel):
    source_id: str
    job_id: str
    total: int
    status: str = "pending"


class SourceInput(BaseModel):
    path: str

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        path = Path(value.strip()).expanduser()
        if not path.is_absolute():
            raise ValueError("path must be an absolute folder path")
        return str(path)


class AgentIntakeInput(BaseModel):
    url: HttpUrl
    goal: str = Field(
        default="Inspect this link and prepare its contents for document intake.",
        min_length=1,
        max_length=1000,
    )
    source_path: str | None = None
    source_ids: list[str] = Field(default_factory=list, max_length=10)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)

    @field_validator("source_ids")
    @classmethod
    def validate_source_ids(cls, value: list[str]) -> list[str]:
        normalized = [item.strip() for item in value]
        if any(not item or len(item) > 100 for item in normalized):
            raise ValueError("source_ids must contain non-empty source identifiers")
        if len(normalized) != len(set(normalized)):
            raise ValueError("source_ids must not contain duplicates")
        return normalized

    @field_validator("source_path")
    @classmethod
    def validate_source_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        path = Path(value.strip()).expanduser()
        if not path.is_absolute():
            raise ValueError("source_path must be an absolute folder path")
        return str(path)


class AgentToolActivity(BaseModel):
    tool: str
    status: str
    details: dict[str, Any] = Field(default_factory=dict)


class AgentIntakeOutput(BaseModel):
    run_id: str
    goal_plan: GoalPlan
    response: str
    tool_activity: list[AgentToolActivity]
    proposal: IntakeProposal | None = None
    form_inspection: FormInspection | None = None


class AgentRunAccepted(BaseModel):
    run_id: str
    status: Literal["pending", "running", "completed", "failed", "interrupted", "deleting"]


class AgentModelProvenance(BaseModel):
    goal_planner_provider: str
    goal_planner_model: str
    tool_agent_provider: str
    tool_agent_model: str
    proposal_evaluator_provider: str
    proposal_evaluator_model: str
    ocr_engine: str
    ocr_model: str | None = None
    ocr_language: str | None = None


class AgentRunSummary(BaseModel):
    run_id: str
    status: Literal["pending", "running", "completed", "failed", "interrupted", "deleting"]
    created_at: datetime
    updated_at: datetime | None = None
    goal: str
    destination_host: str | None = None
    action: str | None = None
    execution_status: Literal[
        "not_started", "executing", "submitted", "unconfirmed", "failed"
    ] | None = None


class FieldOverride(BaseModel):
    field_id: str = Field(min_length=1, max_length=100)
    value: str = Field(max_length=4000)
    form_value: str | None = Field(default=None, max_length=1000)
    form_values: list[str] = Field(default_factory=list, max_length=100)


class AgentDraftRequest(BaseModel):
    overrides: list[FieldOverride] = Field(default_factory=list, max_length=200)
    submit_control_id: str | None = Field(default=None, max_length=100)

    @field_validator("overrides")
    @classmethod
    def validate_unique_override_ids(cls, value: list[FieldOverride]) -> list[FieldOverride]:
        ids = [item.field_id for item in value]
        if len(ids) != len(set(ids)):
            raise ValueError("Each field_id may be overridden only once")
        return value


class AgentDraftField(BaseModel):
    field_id: str
    field_name: str
    value: str
    form_value: str | None = None
    form_values: list[str] = Field(default_factory=list)
    evidence: list[ProposalEvidence] = Field(default_factory=list)
    origin: Literal["proposal", "user"]


class AgentDraftResult(BaseModel):
    status: Literal["ready", "needs_review", "failed"]
    revision: str
    created_at: datetime
    fields: list[AgentDraftField] = Field(default_factory=list)
    submit_control_id: str | None = None
    submit_button_label: str | None = None
    submit_action: str | None = None
    submit_method: str | None = None
    errors: list[str] = Field(default_factory=list)
    screenshot_available: bool = False


class AgentApprovalRequest(BaseModel):
    approved: bool
    revision: str = Field(min_length=1, max_length=100)


class AgentExecutionResult(BaseModel):
    status: Literal["not_started", "executing", "submitted", "unconfirmed", "failed"]
    started_at: datetime | None = None
    finished_at: datetime | None = None
    confirmation: str | None = None
    record_reference: str | None = None
    error: str | None = None


class DeletionResult(BaseModel):
    resource_id: str
    resource_type: Literal["agent_run", "source"]
    deleted: bool
    details: str


class AgentRunStatus(BaseModel):
    run_id: str
    status: Literal["pending", "running", "completed", "failed", "interrupted", "deleting"]
    created_at: datetime
    started_at: datetime | None = None
    updated_at: datetime | None = None
    finished_at: datetime | None = None
    goal_plan: GoalPlan | None = None
    response: str | None = None
    tool_activity: list[AgentToolActivity] = Field(default_factory=list)
    proposal: IntakeProposal | None = None
    form_inspection: FormInspection | None = None
    draft: AgentDraftResult | None = None
    approved_at: datetime | None = None
    execution: AgentExecutionResult | None = None
    model_provenance: AgentModelProvenance | None = None
    error: str | None = None
