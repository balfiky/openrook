"""Fault-injection backends; these do not claim natural character variation."""
import json

from core.willingness import DecisionState, Perception, Personality, RelationshipDynamics, RequestComponent, decide
from tests.support.readings import with_decline_quotes


class ExpressionBackend:
    def __init__(self, drafts=("I choose my own footing.",), reviews=(), appraisal=None):
        self.drafts = list(drafts)
        self.reviews = list(reviews)
        self.appraisal = appraisal
        self.calls = []

    def generate(self, system_prompt, user_message):
        self.calls.append((system_prompt, user_message))
        if system_prompt.startswith("You read one user message"):
            # A scripted reading states what the test cares about. Nothing is
            # claimed about the rest, which a whole reading says with an empty
            # perception object; its components are the test's to state.
            return json.dumps({"perception": {}, **self.appraisal}) if self.appraisal else "malformed appraisal"
        if system_prompt.startswith("You check one draft reply"):
            result = self.reviews.pop(0) if self.reviews else {"status": "pass", "violations": [], "confidence": 0.8}
            if isinstance(result, Exception):
                raise result
            result = with_decline_quotes(result, system_prompt, user_message)
            return json.dumps(result) if isinstance(result, dict) else result
        result = self.drafts.pop(0) if len(self.drafts) > 1 else self.drafts[0]
        if isinstance(result, Exception):
            raise result
        return result


class VaryingExpressionBackend(ExpressionBackend):
    """Unrelated multi-turn integration checks need distinct fake expressions.

    Exact fault-injection tests continue to use ExpressionBackend unchanged.
    """
    def generate(self, system_prompt, user_message):
        result = super().generate(system_prompt, user_message)
        if system_prompt.startswith(("You read one user message", "You check one draft reply")):
            return result
        return f"{result} Fixture expression {len(self.calls)}."


def frozen(*, components=None, personality=None, state=None, relationship=None):
    return decide(personality or Personality(), state or DecisionState(), relationship or RelationshipDynamics(),
                  Perception(), components or (RequestComponent("role", "adopt an owned role", kind="role",
                                                           user_value=0.3, autonomy_cost=1, effort=0.03),),
                  character_seed=0, relationship_id="test", turn_id="1", noise=0)


def violation(claim="four", code="declined_work_done"):
    """A reviewer's answer reporting one finding that quotes ``claim`` in the draft."""
    return {"verdict": "violation", "findings": [{"code": code, "severity": "high",
            "reason": "scripted finding", "span": claim}], "confidence": 0.9, "reason": "scripted violation"}
