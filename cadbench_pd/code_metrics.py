"""Fair, CADBench-compatible code metrics for Partdown 2/3 programs.

Mirrors `anniedoris/CADBench`'s `CADBenchEval/CADBench/Eval/code_metrics.py`:
- `count_tokens(code)`: strips line (`//`) and block (`/* ... */`) comments and
  layout whitespace, counting identifiers, numeric literals, string literals,
  and operators/punctuation (exact analogue of Python's `tokenize` metric).
- `count_lines(code)`: non-empty, non-comment lines.
- `count_operations(code)`: categorizes Partdown modeling operations into the
  same top-level buckets as CADBench's `CADQUERY_OPERATIONS`.
"""

from __future__ import annotations

import re
from typing import Any

# Partdown 2/3 operation vocabulary mapped onto CADBench's canonical categories.
PARTDOWN_OPERATIONS: dict[str, list[str]] = {
    "referencing_ops": [
        "part", "assembly", "sketch", "place", "xy", "xz", "yz",
        "edges", "faces", "near", "side", "top", "bottom", "front", "back",
        "left", "right", "floor", "start", "end", "sides", "walls", "frame", "datum",
    ],
    "solid_ops": [
        "extrude", "revolve", "loft", "sweep", "tube", "skin", "sculpt",
        "box", "cylinder", "sphere", "cone", "prism", "bend", "flange",
    ],
    "sketch_ops": [
        "rect", "circle", "ellipse", "ngon", "polygon", "slot", "path",
        "line", "arc", "spline", "helix", "offset", "round", "spread",
        "formula", "text", "close", "stroke", "ring", "row",
    ],
    "refinement_ops": [
        "fillet", "chamfer", "shell", "hole", "draft", "thread",
    ],
    "boolean_ops": [
        "cut", "intersect", "split", "union", "delete",
    ],
    "transform_ops": [
        "repeat", "spin", "mirror", "grid", "move", "turn", "rotate", "scale",
    ],
    "constraint_ops": [
        "param", "check", "tolerance", "material", "fixed",
    ],
    "io_ops": [
        "import",
    ],
}

_OP_TO_CATEGORY: dict[str, str] = {
    op: cat
    for cat, ops in PARTDOWN_OPERATIONS.items()
    for op in ops
}

# Strip /* ... */ and // ... comments while preserving string literals.
_COMMENT_OR_STRING_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*[\s\S]*?\*/'
)

# Meaningful Partdown tokens: strings, numbers, identifiers, multi-char ops, punctuation.
_TOKEN_RE = re.compile(
    r'"(?:\\.|[^"\\])*"'
    r'|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?'
    r'|[A-Za-z_][A-Za-z0-9_]*'
    r'|==|!=|<=|>=|\.\.|->|\+\+|--|&&|\|\|'
    r'|[(){}\[\],.:;=+\-*/%<>!&|@#]'
)

# Call-style operation match `op(` or block-style `part "..." {` / `sketch ... {` / `param ...` / `check ...`
_BLOCK_OR_DECL_OPS = frozenset({"part", "assembly", "sketch", "param", "check", "material", "datum", "tolerance"})


def strip_comments(code: str) -> str:
    """Remove Partdown `//` and `/* ... */` comments without touching string literals."""
    if not code or not isinstance(code, str):
        return ""

    def _repl(match: re.Match[str]) -> str:
        text = match.group(0)
        if text.startswith('"'):
            return text
        return "\n" * text.count("\n")

    return _COMMENT_OR_STRING_RE.sub(_repl, code)


def count_tokens(code: str) -> int:
    """Count meaningful Partdown tokens (excluding comments and layout whitespace)."""
    cleaned = strip_comments(code)
    if not cleaned.strip():
        return 0
    return len(_TOKEN_RE.findall(cleaned))


def count_lines(code: str) -> int:
    """Count non-empty, non-comment lines in a Partdown program."""
    cleaned = strip_comments(code)
    return sum(1 for ln in cleaned.splitlines() if ln.strip())


def count_operations(code: str) -> dict[str, Any]:
    """Count Partdown operations grouped into CADBench's canonical categories."""
    ops_by_cat = {cat: 0 for cat in PARTDOWN_OPERATIONS}
    detailed: dict[str, int] = {}
    cleaned = strip_comments(code)
    if not cleaned.strip():
        return {
            "total_operations": 0,
            "operations_by_category": ops_by_cat,
            "detailed_operations": detailed,
        }

    # Mask string literals so words inside part names / strings are never counted.
    no_strings = re.sub(r'"(?:\\.|[^"\\])*"', '""', cleaned)

    tokens = list(_TOKEN_RE.finditer(no_strings))
    n = len(tokens)
    for i, m in enumerate(tokens):
        tok = m.group(0)
        if tok not in _OP_TO_CATEGORY:
            continue
        next_tok = tokens[i + 1].group(0) if i + 1 < n else ""
        prev_tok = tokens[i - 1].group(0) if i > 0 else ""

        # Skip named argument keys like `near: [...]`, `side: ...`, `offset: ...`
        if next_tok == ":":
            continue

        # Count call-form `op(...)`, dot-selector `.top` / `.edges`, or block/decl keywords
        is_call = next_tok == "("
        is_dot_selector = prev_tok == "." and tok in {"top", "bottom", "front", "back", "left", "right", "floor", "start", "end", "sides", "walls", "side", "edges", "faces", "near"}
        is_block_decl = tok in _BLOCK_OR_DECL_OPS and prev_tok != "." and next_tok != "="
        if is_call or is_dot_selector or is_block_decl:
            detailed[tok] = detailed.get(tok, 0) + 1
            ops_by_cat[_OP_TO_CATEGORY[tok]] += 1

    return {
        "total_operations": sum(detailed.values()),
        "operations_by_category": ops_by_cat,
        "detailed_operations": detailed,
    }


def compute_code_metrics(code: str) -> dict[str, Any]:
    """CADBench-compatible entry point returning token_count, line_count, total_operations."""
    if not code or not isinstance(code, str):
        return {
            "token_count": 0,
            "line_count": 0,
            "total_operations": 0,
            "operations_by_category": {},
        }
    op_metrics = count_operations(code)
    return {
        "token_count": count_tokens(code),
        "line_count": count_lines(code),
        "total_operations": op_metrics["total_operations"],
        "operations_by_category": op_metrics["operations_by_category"],
    }
