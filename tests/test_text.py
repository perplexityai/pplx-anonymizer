"""Tests for text span application and overlapping review edit resolution."""

from __future__ import annotations

from pii_mask.models import Edit, Message, Trajectory
from pii_mask.program import parse as parse_review
from pii_mask.text import apply_review


def test_apply_review_resolves_overlapping_substring_edits() -> None:
    traj = Trajectory(
        sample_id="t-overlap",
        messages=(
            Message(
                role="user",
                content="Applicant John Smith filed an appeal. Later, Smith testified.",
            ),
        ),
    )
    edits = (
        Edit(field_id=0, original="John Smith", replacement="David Miller", reason="full name"),
        Edit(field_id=0, original="Smith", replacement="Miller", reason="surname"),
    )
    masked, count = apply_review(traj, edits)
    assert count == 2
    assert (
        masked.messages[0].content
        == "Applicant David Miller filed an appeal. Later, Miller testified."
    )


def test_apply_review_skips_ungrounded_and_checks_adjacent_field() -> None:
    traj = Trajectory(
        sample_id="t-adjacent",
        messages=(
            Message(role="user", content="Hello world."),
            Message(role="assistant", content="Contact alice@example.com for access."),
        ),
    )
    edits = (
        Edit(field_id=0, original="alice@example.com", replacement="[EMAIL_1]", reason="off-by-one field"),
        Edit(field_id=1, original="nonexistent_token", replacement="[MASK]", reason="stale"),
    )
    masked, count = apply_review(traj, edits)
    assert count == 1
    assert "[EMAIL_1]" in (masked.messages[1].content or "")


def test_parse_review_extracts_call_from_prose() -> None:
    raw = (
        "Here is the review:\n```python\n"
        'submit_review(verdict="acceptable", issues=[], edits=[])\n'
        "```\nDone."
    )
    review = parse_review(raw)
    assert review.verdict == "acceptable"
    assert review.edits == ()
