"""Pillar-2 tool-call grounding gate: verify tool arguments against the user's question before execution.

Schema validation only checks JSON types; small models still emit schema-valid calls containing
few-shot dates, hallucinated moduli, computed deltas, or natural-language fragments. This module
checks provenance and domain invariants deterministically before a tool executes, failing closed
with actionable repair verdicts (`WRONG_TOOL`, `UNGROUNDED`, `INVALID_ARGS`, `CERTIFIED`).
"""

import ast
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

CERTIFIED = "CERTIFIED"
WRONG_TOOL = "WRONG_TOOL"
UNGROUNDED = "UNGROUNDED"
INVALID_ARGS = "INVALID_ARGS"

_ISO_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_NUM_RE = re.compile(r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?(?![A-Za-z0-9_.])")
_ALPHA_RE = re.compile(r"[A-Za-z_]")
_FINANCE_CUES = ("percent", "%", "interest", "discount", "tax", "compound", "simple", "price")


@dataclass
class ToolVerdict:
    """One deterministic tool-call verification decision."""

    status: str
    reason: str
    tool: str
    ungrounded: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == CERTIFIED

    @property
    def reroute(self) -> bool:
        return self.status == WRONG_TOOL

    def __bool__(self) -> bool:
        return self.ok

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "ok": self.ok,
            "reroute": self.reroute,
            "reason": self.reason,
            "tool": self.tool,
            "ungrounded": list(self.ungrounded),
        }


def _extract_question_signals(question: str):
    q = question or ""
    q_low = q.lower()
    q_dates = _ISO_RE.findall(q)
    q_num_strs = _NUM_RE.findall(q)
    q_nums = {float(x) for x in q_num_strs}
    return q, q_low, q_dates, q_num_strs, q_nums


def _check_date_op(q_dates: List[str], args: Dict[str, Any]) -> Optional[ToolVerdict]:
    op = str(args.get("op", ""))
    if op not in ("days_between", "weekday", "add_days"):
        return None
    if not q_dates:
        return ToolVerdict(
            WRONG_TOOL,
            f"wrong tool 'date_op' ({op}): problem has no ISO YYYY-MM-DD dates; re-route tool",
            "date_op",
        )
    keys = ("a", "b") if op == "days_between" else ("a",)
    for key in keys:
        val = str(args.get(key, "")).strip()
        if val and val not in q_dates:
            return ToolVerdict(
                UNGROUNDED,
                f"ungrounded date '{val}' for '{key}'; allowed dates in problem: {q_dates}",
                "date_op",
                [val],
            )
    return None


def _check_check_tool(q: str, q_low: str, args: Dict[str, Any]) -> Optional[ToolVerdict]:
    if "valid" not in q_low:
        return ToolVerdict(
            WRONG_TOOL,
            "wrong tool 'check': problem does not ask a validity ('is ... valid') question; re-route tool",
            "check",
        )
    val = str(args.get("value", "")).strip()
    if val and val not in q:
        return ToolVerdict(
            UNGROUNDED,
            f"ungrounded value '{val}' not present in problem text",
            "check",
            [val],
        )
    return None


def _check_convert(q_nums: set, args: Dict[str, Any]) -> Optional[ToolVerdict]:
    try:
        v = float(args.get("value"))
    except Exception:
        return None
    if q_nums and v not in q_nums:
        return ToolVerdict(
            UNGROUNDED,
            f"ungrounded convert value {v}; pick quantity directly from numbers in problem",
            "convert",
            [str(args.get("value"))],
        )
    return None


def _check_finance(q_low: str, q_nums: set, args: Dict[str, Any]) -> Optional[ToolVerdict]:
    if not any(w in q_low for w in _FINANCE_CUES):
        return ToolVerdict(
            WRONG_TOOL,
            "wrong tool 'finance': problem is not a financial or percentage question; re-route tool",
            "finance",
        )
    kind = str(args.get("kind", ""))
    if kind == "percent_change":
        for key in ("old_value", "new_value", "principal", "extra"):
            if key in args and args[key] is not None:
                try:
                    fv = float(args[key])
                except Exception:
                    continue
                if q_nums and fv not in q_nums:
                    return ToolVerdict(
                        UNGROUNDED,
                        f"ungrounded '{key}={fv}' not in problem numbers {sorted(q_nums)}; pass original numbers",
                        "finance",
                        [str(args[key])],
                    )
        return None
    for key in ("principal", "rate_pct", "years", "extra"):
        if key in args and args[key] is not None:
            try:
                fv = abs(float(args[key]))
            except Exception:
                continue
            if fv != 0 and q_nums and fv not in q_nums:
                return ToolVerdict(
                    UNGROUNDED,
                    f"ungrounded '{key}={args[key]}' not in problem numbers {sorted(q_nums)}",
                    "finance",
                    [str(args[key])],
                )
    return None


def _check_base_op(q_low: str, q_nums: set, args: Dict[str, Any]) -> Optional[ToolVerdict]:
    op = str(args.get("op", ""))
    if op == "modpow":
        if "mod" not in q_low:
            return ToolVerdict(
                WRONG_TOOL,
                "wrong tool 'base_op' (modpow): problem has no modulo; use calc for plain powers",
                "base_op",
            )
        for key in ("a", "b", "m"):
            if key in args and args[key] is not None:
                try:
                    fv = float(args[key])
                except Exception:
                    continue
                if q_nums and fv not in q_nums:
                    return ToolVerdict(
                        UNGROUNDED,
                        f"ungrounded '{key}={fv}' not in problem numbers",
                        "base_op",
                        [str(args[key])],
                    )
    elif op in ("hex_to_dec", "bin_to_dec"):
        val = str(args.get("a", "")).strip()
        if val and val.lower() not in q_low:
            return ToolVerdict(
                UNGROUNDED,
                f"wrong tool or ungrounded '{val}' not found in problem text",
                "base_op",
                [val],
            )
    return None


def _check_prec(q_num_strs: List[str], q_nums: set, args: Dict[str, Any], max_repeat: int) -> Optional[ToolVerdict]:
    vals = args.get("vals")
    if isinstance(vals, list):
        for val in vals:
            try:
                fv = float(val)
            except Exception:
                continue
            if q_nums and fv not in q_nums:
                return ToolVerdict(
                    UNGROUNDED,
                    f"ungrounded prec value {val} not in problem numbers {q_num_strs}",
                    "prec",
                    [str(val)],
                )
    if args.get("count") is not None:
        try:
            cnt = int(args["count"])
        except Exception:
            return ToolVerdict(INVALID_ARGS, "prec count must be integer", "prec")
        if cnt < 1 or cnt > max_repeat:
            return ToolVerdict(
                UNGROUNDED,
                f"ungrounded prec count={cnt}; for single double conversion use op='as_double' without count",
                "prec",
                [str(args["count"])],
            )
    return None


def _check_calc(args: Dict[str, Any]) -> Optional[ToolVerdict]:
    expr = str(args.get("expr", "")).strip()
    if not expr:
        return ToolVerdict(INVALID_ARGS, "calc requires non-empty 'expr'", "calc")
    if _ALPHA_RE.search(expr):
        return ToolVerdict(
            WRONG_TOOL,
            f"wrong tool 'calc': expr '{expr}' contains non-math words; re-route tool",
            "calc",
            [expr],
        )
    try:
        ast.parse(expr.replace("^", "**"), mode="eval")
    except Exception as exc:
        return ToolVerdict(
            WRONG_TOOL,
            f"wrong tool 'calc': invalid arithmetic expr '{expr}' ({exc}); re-route tool",
            "calc",
            [expr],
        )
    return None


def verify_generic_spans(
    question: str,
    tool: str,
    args: Dict[str, Any],
    numeric_keys: Iterable[str] = (),
    date_keys: Iterable[str] = (),
    literal_keys: Iterable[str] = (),
) -> ToolVerdict:
    """Verify arbitrary custom-tool arguments against spans present in `question`."""
    if not isinstance(args, dict):
        return ToolVerdict(INVALID_ARGS, "'args' must be a JSON object", tool)
    q, _, q_dates, _, q_nums = _extract_question_signals(question)

    for key in date_keys:
        if key in args and args[key] is not None:
            val = str(args[key]).strip()
            if val and val not in q_dates:
                return ToolVerdict(UNGROUNDED, f"ungrounded date '{val}' for '{key}'", tool, [val])
    for key in literal_keys:
        if key in args and args[key] is not None:
            val = str(args[key]).strip()
            if val and val not in q:
                return ToolVerdict(UNGROUNDED, f"ungrounded value '{val}' for '{key}'", tool, [val])
    for key in numeric_keys:
        if key in args and args[key] is not None:
            try:
                fv = abs(float(args[key]))
            except Exception:
                return ToolVerdict(INVALID_ARGS, f"non-numeric '{key}={args[key]}'", tool)
            if fv != 0 and q_nums and fv not in q_nums:
                return ToolVerdict(UNGROUNDED, f"ungrounded number '{args[key]}' for '{key}'", tool, [str(args[key])])
    return ToolVerdict(CERTIFIED, "all checked tool arguments are grounded in question", tool)


def verify_tool_call(
    question: str,
    tool: str,
    args: Dict[str, Any],
    *,
    max_repeat: int = 1000,
) -> ToolVerdict:
    """Validate tool choice and argument provenance for a proposed tool call."""
    if not tool or not isinstance(tool, str):
        return ToolVerdict(INVALID_ARGS, "missing 'tool' name", str(tool or ""))
    if not isinstance(args, dict):
        return ToolVerdict(INVALID_ARGS, "'args' must be a JSON object", tool)

    q, q_low, q_dates, q_num_strs, q_nums = _extract_question_signals(question)
    verdict: Optional[ToolVerdict] = None
    if tool == "date_op":
        verdict = _check_date_op(q_dates, args)
    elif tool == "check":
        verdict = _check_check_tool(q, q_low, args)
    elif tool == "convert":
        verdict = _check_convert(q_nums, args)
    elif tool == "finance":
        verdict = _check_finance(q_low, q_nums, args)
    elif tool == "base_op":
        verdict = _check_base_op(q_low, q_nums, args)
    elif tool == "prec":
        verdict = _check_prec(q_num_strs, q_nums, args, max_repeat=max_repeat)
    elif tool == "calc":
        verdict = _check_calc(args)

    if verdict is not None:
        return verdict
    return ToolVerdict(CERTIFIED, "tool selection and argument provenance verified", tool)
