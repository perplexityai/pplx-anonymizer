"""Coordinate independent context auditing, candidate-local masking, and single-pass review."""

import asyncio
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import JsonValue

from pii_mask import policy, program
from pii_mask.detection import Detector, batches, candidates, chunks, lexical
from pii_mask.execution import bounded_map, validated_complete
from pii_mask.inference import Inference, capture_review_routes
from pii_mask.models import (
    Candidate,
    Decisions,
    Edit,
    Message,
    Recall,
    RecallValue,
    Result,
    Review,
    Trajectory,
)
from pii_mask.projection import PROJECTION_VERSION
from pii_mask.rules import (
    DEFAULT_REDACTED_PREFIX,
    ProtectedSpanRule,
    Rule,
    resolve,
    verify_resolved,
)
from pii_mask.store import Store, digest
from pii_mask.text import JSON, apply_review, apply_spans, fields, replace_leaf


class ContextHeld(ValueError):
    """The shared context has not received grounded privacy clearance."""


@dataclass(frozen=True)
class ContextResult:
    key: str
    trajectory: Trajectory
    aliases: tuple[Edit, ...]


def context_source(
    source: Trajectory,
    *,
    rules: Sequence[Rule] = (),
    protected_rules: Sequence[ProtectedSpanRule] = (),
) -> Trajectory:
    context = Trajectory(
        sample_id="shared-context",
        messages=tuple(message for message in source.messages if message.is_context),
        tools=source.tools,
    )
    resolved, _, _ = resolve(
        context,
        aliases_from=source,
        rules=rules,
        protected_rules=protected_rules,
    )
    return resolved


def validate_review(review: Review) -> None:
    if review.verdict == "acceptable" and (review.edits or review.issues):
        raise ValueError("Acceptable verdict contains findings or edits")
    if review.verdict == "needs_fix" and (not review.issues or not review.edits):
        raise ValueError("Repair verdict lacks findings or repairs")


def parse_review(raw: str) -> Review:
    review = program.parse(raw)
    validate_review(review)
    return review


def payload_fields(
    trajectory: Trajectory,
    *,
    protected_rules: Sequence[ProtectedSpanRule] = (),
) -> list[JsonValue]:
    return [
        field.model_dump(mode="json")
        for field in fields(trajectory, protected_rules=protected_rules)
    ]


def review_payload(
    source: Trajectory,
    current: Trajectory,
    aliases: list[JsonValue],
    deferred: list[str],
    *,
    protected_rules: Sequence[ProtectedSpanRule] = (),
) -> dict[str, JsonValue]:
    paired: list[JsonValue] = []
    source_fields = fields(source, protected_rules=protected_rules)
    current_fields = fields(current, protected_rules=protected_rules)
    for old, new in zip(source_fields, current_fields, strict=True):
        item = new.model_dump(mode="json")
        if old.text != new.text:
            item["original_text"] = old.text
        paired.append(item)
    messages: list[JsonValue] = []
    call_refs: dict[str, str] = {}
    for index, message in enumerate(current.messages):
        calls: list[JsonValue] = []
        for call_index, call in enumerate(message.tool_calls):
            call_refs[call.id] = f"CALL[{index}:{call_index}]"
            arguments = JSON.validate_json(call.function.arguments)
            for field in current_fields:
                if (
                    field.message == index
                    and field.kind == "arguments"
                    and field.call == call_index
                ):
                    arguments = replace_leaf(
                        arguments, field.inner_path, f"FIELD[{field.id}]"
                    )
            calls.append(
                {
                    "id": call_refs[call.id],
                    "name": call.function.name,
                    "arguments": arguments,
                }
            )
        messages.append(
            {
                "role": message.role,
                "tool_call_id": call_refs.get(message.tool_call_id or "", "UNMATCHED")
                if message.tool_call_id is not None
                else None,
                "tool_calls": calls,
            }
        )
    return {
        "fields": paired,
        "messages": messages,
        "system_aliases": aliases,
        "unresolved_candidates": list(deferred),
    }


def preserve_placeholders(
    before: Trajectory,
    after: Trajectory,
    *,
    prefixes: Sequence[str] = (DEFAULT_REDACTED_PREFIX,),
    protected_rules: Sequence[ProtectedSpanRule] = (),
) -> None:
    if not prefixes:
        return
    pattern = re.compile(
        "(?:" + "|".join(re.escape(p) for p in prefixes) + ")[0-9a-f]{12}"
    )
    for old, new in zip(
        fields(before, protected_rules=protected_rules),
        fields(after, protected_rules=protected_rules),
        strict=True,
    ):
        if pattern.findall(old.text) != pattern.findall(new.text):
            raise ValueError("Model changed a deterministic placeholder")


def nonoverlapping(
    trajectory: Trajectory,
    spans: list[tuple[int, int, int, str]],
    *,
    protected_rules: Sequence[ProtectedSpanRule] = (),
) -> tuple[list[tuple[int, int, int, str]], list[str]]:
    source_fields = fields(trajectory, protected_rules=protected_rules)
    deferred: list[str] = []
    accepted: list[tuple[int, int, int, str]] = []
    for span in sorted(spans, key=lambda value: value[1] - value[2]):
        if any(
            span[0] == old[0] and span[1] < old[2] and old[1] < span[2]
            for old in accepted
        ):
            deferred.append(source_fields[span[0]].text[span[1] : span[2]])
        else:
            accepted.append(span)
    return accepted, deferred


class Pipeline:
    def __init__(
        self,
        detector: Detector | None,
        inference: Inference,
        store: Store,
        *,
        detector_parallelism: int = 8,
        local_parallelism: int = 3,
        recall_instruction: str = policy.RECALL,
        local_instruction: str = policy.LOCAL,
        review_instruction: str = policy.REVIEW,
        rules: Sequence[Rule] = (),
        protected_rules: Sequence[ProtectedSpanRule] = (),
        auto_audit_context: bool = False,
    ) -> None:
        if min(detector_parallelism, local_parallelism) < 1:
            raise ValueError("Pipeline parallelism must be positive")
        self.detector_parallelism = detector_parallelism
        self.local_parallelism = local_parallelism
        self.recall_instruction = recall_instruction
        self.local_instruction = local_instruction
        self.review_instruction = review_instruction
        self.detector = detector
        self.inference = inference
        self.store = store
        self.rules = tuple(rules)
        self.protected_rules = tuple(protected_rules)
        self.auto_audit_context = auto_audit_context
        self._redacted_prefixes = tuple(
            dict.fromkeys([DEFAULT_REDACTED_PREFIX, *(r.prefix for r in self.rules)])
        )
        self.context_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    async def context(
        self, trajectory: Trajectory, *, cached_only: bool = False
    ) -> ContextResult:
        """Audit a shared context, or require its prior approval without inference."""
        context = context_source(
            trajectory,
            rules=self.rules,
            protected_rules=self.protected_rules,
        )
        key = digest(
            {
                "context": context.model_dump(mode="json"),
                "policy": policy.CONTEXT,
                "projection_version": PROJECTION_VERSION,
                "inference": self.inference.fingerprint,
            }
        )
        async with self.context_locks[key]:
            cached = self.store.get("context:" + key)
            if cached is not None:
                result = Result.model_validate_json(cached)
                return ContextResult(key, result.trajectory, result.review.edits)
            if not context.messages and not context.tools:
                return ContextResult(key, context, ())

            if cached_only:
                raise ContextHeld(
                    "Shared context is not approved; run the contexts phase first"
                )

            def check_context(raw: str) -> tuple[Review, Trajectory, int]:
                review = parse_review(raw)
                masked, count = apply_review(
                    context, review.edits, protected_rules=self.protected_rules
                )
                preserve_placeholders(
                    context,
                    masked,
                    prefixes=self._redacted_prefixes,
                    protected_rules=self.protected_rules,
                )
                return review, masked, count

            review, masked, count = await validated_complete(
                self.inference,
                "context",
                policy.CONTEXT,
                {
                    "context": context.model_dump(mode="json"),
                    "editable_fields": payload_fields(
                        context, protected_rules=self.protected_rules
                    ),
                },
                check_context,
            )
            if review.verdict == "review":
                raise ContextHeld(
                    "Shared context requires human review; see model receipt"
                )
            if review.edits:
                confirmation = await validated_complete(
                    self.inference,
                    "context_confirmation",
                    policy.CONTEXT,
                    {
                        "original_context": context.model_dump(mode="json"),
                        "applied_edits": [
                            edit.model_dump(mode="json") for edit in review.edits
                        ],
                        "context": masked.model_dump(mode="json"),
                        "editable_fields": payload_fields(
                            masked, protected_rules=self.protected_rules
                        ),
                    },
                    parse_review,
                )
                if confirmation.verdict != "acceptable":
                    raise ContextHeld("Repaired context failed confirming audit")
            result = Result(
                status="complete",
                trajectory=masked,
                context_key=key,
                review=review,
                deterministic_edits=0,
                local_edits=0,
                repair_edits=count,
            )
            self.store.put("context:" + key, result.model_dump_json())
            return ContextResult(key, masked, review.edits)

    async def run(self, source: Trajectory) -> Result:
        with capture_review_routes() as routes:
            result = await self._run(source)
        return result.model_copy(update={"review_routes": tuple(routes)})

    async def _run(self, source: Trajectory) -> Result:
        """Mask the body using audited system/tool context, detector, local decisions, and review."""
        context = await self.context(
            source, cached_only=not self.auto_audit_context
        )
        source_fields = fields(source, protected_rules=self.protected_rules)
        proposals: list[RecallValue] = []
        detector_chunks = tuple(
            dict.fromkeys(
                chunk
                for field in source_fields
                if not source.messages[field.message].is_context
                for chunk in chunks(field.text)
            )
        )
        if self.detector is not None:
            detected = await bounded_map(
                self.detector.detect, detector_chunks, self.detector_parallelism
            )
            for chunk, values_found in zip(detector_chunks, detected, strict=True):
                proposals.extend(values_found)
                proposals.extend(lexical(chunk))
        else:
            for chunk in detector_chunks:
                proposals.extend(lexical(chunk))

        base, secrets, deterministic_count = resolve(
            source,
            rules=self.rules,
            protected_rules=self.protected_rules,
        )
        body = base.model_copy(
            update={
                "messages": tuple(
                    message for message in base.messages if not message.is_context
                ),
                "tools": (),
            }
        )
        body_fields = fields(body, protected_rules=self.protected_rules)
        proposals = [
            value
            for value in proposals
            if not any(token in value.value for token in secrets)
            and not any(prefix in value.value for prefix in self._redacted_prefixes)
        ]
        user_chunks = tuple(
            chunk
            for field in body_fields
            if body.messages[field.message].role == "user"
            for chunk in chunks(field.text)
        )

        async def recall_chunk(chunk: str) -> Recall:
            return await validated_complete(
                self.inference,
                "recall",
                self.recall_instruction,
                {"text": chunk},
                Recall.model_validate_json,
            )

        unique_chunks = tuple(dict.fromkeys(user_chunks))
        recalled = await bounded_map(
            recall_chunk, unique_chunks, self.local_parallelism
        )
        recall_by_chunk = dict(zip(unique_chunks, recalled, strict=True))
        rejected_recall = 0
        for chunk in user_chunks:
            recall = recall_by_chunk[chunk]
            grounded = tuple(
                value
                for value in recall.candidates
                if value.value in chunk
                and not any(prefix in value.value for prefix in self._redacted_prefixes)
            )
            rejected_recall += len(recall.candidates) - len(grounded)
            proposals.extend(grounded)

        values = candidates(body_fields, tuple(proposals))
        alias_payload: list[JsonValue] = [
            {"original": edit.original, "replacement": edit.replacement}
            for edit in context.aliases
        ]

        def decide(
            batch: tuple[Candidate, ...], raw: str
        ) -> tuple[list[tuple[int, int, int, str]], list[str]]:
            response = Decisions.model_validate_json(raw)
            spans: list[tuple[int, int, int, str]] = []
            deferred: list[str] = []
            ids = [decision.id for decision in response.decisions]
            if len(ids) != len(set(ids)) or set(ids) != {value.id for value in batch}:
                raise ValueError("Model did not decide every candidate exactly once")
            lookup = {value.id: value for value in batch}
            for decision in response.decisions:
                value = lookup[decision.id]
                if decision.action != "mask":
                    if decision.replacement or decision.occurrences:
                        raise ValueError("Preserve/review must not propose edits")
                    if decision.action == "review":
                        deferred.append(value.value)
                    continue
                if (
                    not decision.replacement
                    or decision.replacement == value.value
                    or any(
                        prefix in decision.replacement
                        for prefix in self._redacted_prefixes
                    )
                ):
                    # Fail-closed: defer invalid local replacements to the full-context review stage
                    deferred.append(value.value)
                    continue
                indices = (
                    tuple(range(len(value.occurrences)))
                    if decision.occurrences == "all"
                    else decision.occurrences
                )
                if (
                    not indices
                    or len(indices) != len(set(indices))
                    or any(
                        index < 0 or index >= len(value.occurrences)
                        for index in indices
                    )
                ):
                    raise ValueError("Invalid occurrence selection")
                for index in indices:
                    occurrence = value.occurrences[index]
                    spans.append(
                        (
                            occurrence.field_id,
                            occurrence.start,
                            occurrence.end,
                            decision.replacement,
                        )
                    )
            accepted, _ = nonoverlapping(
                body, spans, protected_rules=self.protected_rules
            )
            apply_spans(body, tuple(accepted), protected_rules=self.protected_rules)
            return spans, deferred

        async def local(
            batch: tuple[Candidate, ...],
        ) -> tuple[list[tuple[int, int, int, str]], list[str]]:
            return await validated_complete(
                self.inference,
                "local",
                self.local_instruction,
                {
                    "candidates": [value.model_dump(mode="json") for value in batch],
                    "system_aliases": alias_payload,
                },
                lambda raw: decide(batch, raw),
            )

        decisions = await bounded_map(local, batches(values), self.local_parallelism)
        spans = [span for edits, _ in decisions for span in edits]
        deferred = [value for _, pending in decisions for value in pending]
        accepted, overlaps = nonoverlapping(
            body, spans, protected_rules=self.protected_rules
        )
        deferred.extend(overlaps)
        initial = apply_spans(
            body, tuple(accepted), protected_rules=self.protected_rules
        )

        def check_review(raw: str) -> tuple[Review, Trajectory, int]:
            review = parse_review(raw)
            final, repairs = apply_review(
                initial, review.edits, protected_rules=self.protected_rules
            )
            preserve_placeholders(
                body,
                final,
                prefixes=self._redacted_prefixes,
                protected_rules=self.protected_rules,
            )
            verify_resolved(final, secrets, protected_rules=self.protected_rules)
            return review, final, repairs

        review, reviewed, repair_count = await validated_complete(
            self.inference,
            "review",
            self.review_instruction,
            review_payload(
                body,
                initial,
                alias_payload,
                deferred,
                protected_rules=self.protected_rules,
            ),
            check_review,
            fallback_instruction=policy.REVIEW,
        )
        confirmation = None
        if review.verdict == "review":
            final, repairs = initial, 0
            status = "held"
        else:
            final, repairs = reviewed, repair_count
            status = "complete"
            if repairs:
                payload = review_payload(
                    body,
                    final,
                    alias_payload,
                    deferred,
                    protected_rules=self.protected_rules,
                )
                payload["applied_review_edits"] = [
                    edit.model_dump(mode="json") for edit in review.edits
                ]
                confirmation = await validated_complete(
                    self.inference,
                    "review_confirmation",
                    self.review_instruction,
                    payload,
                    parse_review,
                    fallback_instruction=policy.REVIEW,
                )
                if confirmation.verdict != "acceptable":
                    status = "held"
        preserve_placeholders(
            base.model_copy(update={"messages": body.messages}),
            final,
            prefixes=self._redacted_prefixes,
            protected_rules=self.protected_rules,
        )
        verify_resolved(final, secrets, protected_rules=self.protected_rules)
        systems = iter(context.trajectory.messages)
        others = iter(final.messages)
        joined: tuple[Message, ...] = tuple(
            next(systems) if message.is_context else next(others)
            for message in base.messages
        )
        output = base.model_copy(
            update={"messages": joined, "tools": context.trajectory.tools}
        )
        return Result(
            status=status,
            trajectory=output,
            context_key=context.key,
            review=review,
            deterministic_edits=deterministic_count,
            local_edits=len(accepted),
            repair_edits=repairs,
            rejected_recall_candidates=rejected_recall,
            confirmation=confirmation,
        )
