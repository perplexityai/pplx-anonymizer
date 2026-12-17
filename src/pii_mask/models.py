"""Validated boundaries shared by adapters, detectors and model stages."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Function(Model):
    name: str
    arguments: str


class ToolCall(Model):
    id: str
    type: Literal["function"] = "function"
    function: Function


class Message(Model):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None

    @property
    def is_context(self) -> bool:
        return self.role in {"system", "developer"}


class Trajectory(Model):
    sample_id: str = Field(min_length=1)
    messages: tuple[Message, ...]
    tools: tuple[dict[str, JsonValue], ...] = ()


class TextField(Model):
    id: int
    message: int
    kind: Literal["content", "reasoning_content", "arguments"]
    text: str
    call: int | None = None
    inner_path: tuple[str | int | None, ...] = ()
    json_value: bool = False
    content_part: int | None = None


class Edit(Model):
    field_id: int
    original: str = Field(min_length=1)
    replacement: str
    reason: str


class Finding(Model):
    category: str
    explanation: str


class Review(Model):
    verdict: Literal["acceptable", "needs_fix", "review"]
    issues: tuple[Finding, ...] = ()
    edits: tuple[Edit, ...] = ()


class Occurrence(Model):
    field_id: int
    start: int
    end: int


class Candidate(Model):
    id: int
    value: str
    labels: tuple[str, ...]
    occurrences: tuple[Occurrence, ...]
    contexts: tuple[str, ...]


class Decision(Model):
    id: int
    action: Literal["preserve", "mask", "review"]
    replacement: str = ""
    occurrences: Literal["all"] | tuple[int, ...] = ()
    reason: str


class Decisions(Model):
    decisions: tuple[Decision, ...]


class RecallValue(Model):
    value: str = Field(min_length=1)
    label: str


class Recall(Model):
    candidates: tuple[RecallValue, ...]


class ReviewRoute(Model):
    stage: Literal["review", "review_confirmation"]
    model: str
    flex: bool
    request_key: str


class Result(Model):
    status: Literal["complete", "repaired_unreviewed", "held"]
    trajectory: Trajectory
    context_key: str
    review: Review
    deterministic_edits: int
    local_edits: int
    repair_edits: int
    rejected_recall_candidates: int = 0
    confirmation: Review | None = None
    review_routes: tuple[ReviewRoute, ...] = ()
