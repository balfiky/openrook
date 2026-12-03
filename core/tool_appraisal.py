"""Tool outcome appraisal — maps tool results back into cognition.

Converts a ToolResult into a ToolObservation with emotional deltas.
Pure function, zero LLM calls. Mood changes come solely from the receipt's
structured status (succeeded, failed, refused / machine refusal code), never
from words in error text or output, and no scripted self-labels are emitted.
"""

from __future__ import annotations

from core.tool_failures import is_operational_tool_failure, operational_issue_summary
from core.types import ToolCategory, ToolObservation, ToolResult


def is_refused_tool_result(result: ToolResult) -> bool:
    """Whether a failed receipt structurally reports that execution was refused.

    Reads only the receipt's structured metadata (``execution_started``,
    ``grant_denied``, ``resource_stop``, ``refused``, ``refusal_code``,
    ``policy``), never words in ``result.error`` or ``result.output``.
    """
    if result.success:
        return False
    metadata = result.metadata or {}
    return bool(
        metadata.get("execution_started") is False
        or metadata.get("grant_denied") is True
        or metadata.get("resource_stop") is True
        or metadata.get("refused") is True
        or metadata.get("refusal_code")
        or metadata.get("policy")
    )


def appraise_tool_result(
    result: ToolResult,
    category: ToolCategory,
) -> ToolObservation:
    """Appraise a tool result into a cognitive observation.

    Args:
        result: The structured execution output.
        category: The tool's declared category.

    Returns:
        ToolObservation with emotional deltas and a summary.
    """
    if is_operational_tool_failure(result):
        return ToolObservation(
            summary=f"{result.tool_name}: operational issue — {operational_issue_summary(result)}",
            emotional_delta={},
            certainty_delta=0.0,
            resolution_delta=0.0,
            self_observation=None,
            continue_tool_loop=False,
        )

    if not result.success:
        return _appraise_failure(result)

    if category == ToolCategory.DESTRUCTIVE:
        return _appraise_destructive_success(result)

    return _appraise_read_success(result)


def _appraise_read_success(result: ToolResult) -> ToolObservation:
    """Successful read/search/write — certainty up, mild energy cost."""
    has_output = bool(result.output and result.output.strip())

    if not has_output:
        # No useful result (e.g. empty search)
        return ToolObservation(
            summary=f"{result.tool_name}: no useful output",
            emotional_delta={
                "arousal": 0.03,
                "valence": -0.04,
                "certainty": -0.06,
                "energy": -0.01,
            },
            certainty_delta=-0.06,
            resolution_delta=0.05,
            self_observation=None,
            continue_tool_loop=False,
        )

    return ToolObservation(
        summary=f"{result.tool_name}: success",
        emotional_delta={
            "arousal": 0.02,
            "valence": 0.02,
            "certainty": 0.08,
            "energy": -0.01,
        },
        certainty_delta=0.08,
        resolution_delta=-0.05,
        self_observation=None,
        continue_tool_loop=False,
    )


def _appraise_destructive_success(result: ToolResult) -> ToolObservation:
    """Successful destructive action — higher arousal, energy cost."""
    return ToolObservation(
        summary=f"{result.tool_name}: destructive action completed",
        emotional_delta={
            "arousal": 0.04,
            "valence": 0.00,
            "certainty": 0.05,
            "energy": -0.03,
        },
        certainty_delta=0.05,
        resolution_delta=-0.03,
        self_observation=None,
        continue_tool_loop=False,
    )


def _appraise_failure(result: ToolResult) -> ToolObservation:
    """Failed or refused execution — classified strictly from receipt metadata."""
    error_msg = result.error or "unknown error"

    if is_refused_tool_result(result):
        return ToolObservation(
            summary=f"{result.tool_name}: blocked — {error_msg}",
            emotional_delta={
                "arousal": 0.05,
                "valence": -0.03,
                "certainty": -0.05,
                "energy": -0.01,
            },
            certainty_delta=-0.05,
            resolution_delta=0.06,
            self_observation=None,
            continue_tool_loop=False,
        )

    return ToolObservation(
        summary=f"{result.tool_name}: failed — {error_msg}",
        emotional_delta={
            "arousal": 0.08,
            "valence": -0.08,
            "certainty": -0.10,
            "energy": -0.02,
        },
        certainty_delta=-0.10,
        resolution_delta=0.10,
        self_observation=None,
        continue_tool_loop=False,
    )
