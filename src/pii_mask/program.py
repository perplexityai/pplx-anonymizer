"""Parse the literal review language without executing model-generated Python."""

import ast

from pii_mask.models import Edit, Finding, Review


class ProgramFormatError(ValueError):
    """The model answer is outside the supported literal review language."""


CONTRACT = """The supplied Python interface is:
class Edit(BaseModel):
    field_id: int
    original: str
    replacement: str
    reason: str

def submit_review(verdict: str, issues: list[str], edits: list[Edit]): ...

Return ONLY one Python expression:
submit_review(verdict="needs_fix", issues=["brief explanation"], edits=[
    Edit(field_id=0, original="exact nonempty substring of CURRENT FINAL field",
         replacement="...", reason="...")
])
verdict must be "acceptable", "needs_fix", or "review".
Use literal values and the keyword arguments shown. No imports, definitions,
assignments, other calls, variables, loops or surrounding commentary.
For acceptable use submit_review(verdict="acceptable", issues=[], edits=[]).
For uncertainty use verdict="review" and explain it in issues.
"""


def call_arguments(node: ast.expr, name: str, keys: set[str]) -> dict[str, ast.expr]:
    if not isinstance(node, ast.Call) or node.args:
        raise ValueError(f"Expected {name} with keyword arguments only")
    if (
        not isinstance(node.func, ast.Name)
        or node.func.id != name
        or len(node.keywords) != len(keys)
        or {keyword.arg for keyword in node.keywords} != keys
    ):
        raise ValueError(f"Expected {name} with exactly {sorted(keys)} keywords")
    return {
        keyword.arg: keyword.value
        for keyword in node.keywords
        if keyword.arg is not None
    }


def string(node: ast.expr) -> str:
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        raise ProgramFormatError("Expected a literal string")
    return node.value


def edit(node: ast.expr) -> Edit:
    arguments = call_arguments(
        node, "Edit", {"field_id", "original", "replacement", "reason"}
    )
    field = arguments["field_id"]
    if (
        not isinstance(field, ast.Constant)
        or not isinstance(field.value, int)
        or isinstance(field.value, bool)
        or field.value < 0
    ):
        raise ValueError("field_id must be a nonnegative integer literal")
    return Edit(
        field_id=field.value,
        original=string(arguments["original"]),
        replacement=string(arguments["replacement"]),
        reason=string(arguments["reason"]),
    )


def _extract_submit_review(text: str) -> str | None:
    """Extract a balanced submit_review(...) call from surrounding prose or fences."""
    start = text.find("submit_review(")
    if start < 0:
        return None
    depth = 0
    quote: str | None = None
    i = start + len("submit_review")
    n = len(text)
    while i < n:
        ch = text[i]
        if quote is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if text.startswith(quote, i):
                i += len(quote)
                quote = None
                continue
            i += 1
            continue
        if text[i : i + 3] in {'"""', "'''"}:
            quote = text[i : i + 3]
            i += 3
            continue
        if ch in {'"', "'"}:
            quote = ch
            i += 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
        i += 1
    return None


def parse(raw: str) -> Review:
    text = raw.strip()
    if len(text) > 2_000_000:
        raise ValueError("Review exceeds the structured output size limit")
    lines = text.splitlines()
    if (
        len(lines) >= 3
        and lines[0].strip() in {"```python", "```py", "```json", "```"}
        and lines[-1].strip() == "```"
    ):
        text = "\n".join(lines[1:-1])
    # Preserve readback of historical JSON responses during the contract migration.
    if text.startswith("{"):
        return Review.model_validate_json(text)
    try:
        node = ast.parse(text, mode="eval").body
    except (SyntaxError, ValueError, RecursionError) as error:
        extracted = _extract_submit_review(text)
        if extracted is None:
            raise ValueError("Expected one submit_review(...) expression") from error
        try:
            node = ast.parse(extracted, mode="eval").body
        except (SyntaxError, ValueError, RecursionError) as inner:
            raise ValueError("Expected one submit_review(...) expression") from inner
    arguments = call_arguments(node, "submit_review", {"verdict", "issues", "edits"})
    issues, edits = arguments["issues"], arguments["edits"]
    if not isinstance(issues, ast.List) or not isinstance(edits, ast.List):
        raise ProgramFormatError("issues and edits must be literal lists")
    return Review.model_validate(
        {
            "verdict": string(arguments["verdict"]),
            "issues": tuple(
                Finding(category="review", explanation=string(issue))
                for issue in issues.elts
            ),
            "edits": tuple(edit(item) for item in edits.elts),
        }
    )
