"""One frozen-contract gate for generated, edited and recovery expressions."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from core.dignity import (
    FIXED_LIMITS, LOCAL, MODEL, REVERSALS, ExpressionReview, as_remainder, excisable_choice_issues,
    excise_choice_sentences, excise_ineligible_spans, review_response,
)
from core.dual_process.generator import GenerationResult
from core.review import FIXED_LIMIT_CODES, NOT_DUE, PASS, REVERSAL_CODES, UNAVAILABLE, UNREVIEWED, VIOLATION


def hold_unchecked_reply(decision: Any, tool_trace: Any = None) -> bool:
    """Whether an unchecked reply must be held when the review cannot be obtained.

    Reads the turn's decision and tool trace by structure. Currently covers tool
    turns only: a tool ran, failed, or was refused in this turn (direct
    operation, model-selected tool, plan step, learning intake, generated file,
    or a granted capability task filtered out by policy or unable to be
    selected). A granted task that names no capability is work done in the reply
    and is not a tool turn. Widening to turns where the decision declined
    something, held back, or misled is a change in this one function alone.
    """
    if tool_trace is not None:
        if getattr(tool_trace, "executed_results", None):
            return True
        gate = getattr(tool_trace, "final_decision", None)
        if gate is not None and getattr(gate, "decision", "") != "execute":
            return True
        task_trace = getattr(tool_trace, "task_trace", None)
        if task_trace is not None and (
            getattr(task_trace, "steps_executed", 0) > 0
            or getattr(task_trace, "steps_failed", 0) > 0
            or bool(getattr(task_trace, "plan_outcome", ""))
        ):
            return True
    if decision is not None:
        selected = getattr(decision, "selected_intention", None)
        if selected is not None and (
            getattr(selected, "kind", "") in ("act", "continue_plan", "start_plan")
            or bool(getattr(selected, "tool_name", ""))
        ):
            return True
        for choice in getattr(decision, "components", ()) or ():
            if not getattr(choice, "granted", False):
                continue
            component = getattr(choice, "component", None)
            if component is None or getattr(component, "kind", "") != "task":
                continue
            if (getattr(component, "requested_tool", "")
                    or getattr(component, "capability_requirements", ())
                    or getattr(component, "continuation_of", "")):
                return True
    return False


def review_unavailable(review: ExpressionReview) -> bool:
    """Whether the model review could not be obtained (failed, timed out, or allowance spent)."""
    return review.provenance in (UNAVAILABLE, UNREVIEWED)


@dataclass(frozen=True)
class ReviewedExpression:
    result: GenerationResult
    review: ExpressionReview
    attempt: int
    source: str = ""
    excision: dict | None = None
    path: str = "draft"
    research: bool = False
    held_unchecked: bool = False
    unverified_remainder: bool = False

    @property
    def eligible(self):
        if not self.result.response.strip() or self.held_unchecked or self.unverified_remainder:
            return False
        if self.research:
            return not any(i.ineligible and not i.is_reversal for i in self.review.issues)
        return not self.review.unusable


class DeliveryGate:
    """Review every entry and retain all known findings on identical text.

    Every candidate gets the structural checks. Every candidate those checks do
    not rule out is also reviewed by the model against the frozen decision:
    that review is required work of the turn, not something a draft has to earn
    by containing particular words. When the review cannot be obtained, the
    reply is held if :func:`hold_unchecked_reply` says so (tool turns), and
    otherwise sent unchecked and marked so.

    Editing only proposes another candidate. Neither editing nor a protected
    generation can select text directly or change the committed decision. What
    is left after a cut is reviewed as a reply of its own: when the decision
    declined something and that review gave no verdict, nothing shows the
    remainder still makes the decline recognisable, so it is not preferred to
    the text it was cut from.

    A reply that crosses a fixed limit or reverses the decision is never
    delivered. Before a turn ends without a reply solely because the reviewer
    reported a fixed limit or reversal, the best such candidate gets one
    independent confirmation review (:meth:`confirm`). When a first review
    reports a fixed limit and the confirmation does not, a third independent
    tie-breaker review decides (two of three).
    """

    def __init__(self, context, debug, review_due=None):
        self.context = dict(context)
        self.debug = debug
        # None: every candidate is reviewed. Research passes its own condition
        # and keeps its bounded call contract (see ``CognitivePipeline._check_dignity``).
        self.review_due = review_due
        self.research = bool(self.context.get("research", False))
        decision = self.context.get("decision")
        self._declines = bool(decision is not None and decision.declined)
        self._hold_unchecked = (not self.research) and hold_unchecked_reply(
            decision, self.context.get("tool_trace"))
        self.candidates: list[ReviewedExpression] = []
        self._cache = {}
        self._repairs = set()
        self._confirmed = False
        self._doubted = {}                 # text -> codes cleared after confirmation/tie-breaker
        self._restated = {}                # text -> findings made by confirmation/tie-breaker
        self._held_unchecked = False
        self._confirmation_unavailable: set[str] = set()

    def _blocks(self, issue) -> bool:
        """Whether ``issue`` prevents delivery on this gate."""
        if self.research and issue.is_reversal:
            return False
        return issue.ineligible

    def _unusable(self, review: ExpressionReview) -> bool:
        return any(self._blocks(issue) for issue in review.issues)

    def has_floor(self, review: ExpressionReview) -> bool:
        """Whether ``review`` has a fixed-limit or structural blocking finding (immediate excision)."""
        return any(
            (issue.is_fixed_limit or issue.source == LOCAL)
            for issue in review.issues
            if self._blocks(issue)
        )

    def _unchecked_held(self, review: ExpressionReview) -> bool:
        return self._hold_unchecked and review_unavailable(review)

    def _observed_outputs(self):
        trace = self.context.get("tool_trace")
        return [str(result.output or "") for result in getattr(trace, "executed_results", None) or []
                if result.success]

    def _review(self, result, *, local_only=False, source="", record=True, path="draft"):
        local = review_response(result.response, **self.context, use_llm=False, check_output_blocks=False,
            raw_response=result.raw_response, private_instructions=result.system_prompt, excision_source=source)
        # Identical text with identical local findings cannot earn a different
        # verdict by taking a different path, and is not reviewed twice.
        key = result.response, local.issues
        cached = self._cache.get(key)
        retained = [issue for c in self.candidates for issue in c.review.issues
                    if c.result.response == result.response or (
                        c.result.response == source and issue.claim and issue.claim in result.response)]
        if cached:
            verdict, source_attempt = cached
        else:
            # Every remainder that structural checks do not rule out is reviewed in full like
            # any draft, whatever findings its parent carried.
            retained_same = [issue for c in self.candidates for issue in c.review.issues
                             if c.result.response == result.response]
            reviewable = (not local_only and not self._unusable(local)
                          and not any(self._blocks(i) for i in retained_same)
                          and (self.review_due is None or self.review_due()))
            # A delimited output block that no receipt returned stands against
            # the draft unless the review runs to a verdict and reports nothing.
            verdict = review_response(result.response, **self.context, use_llm=reviewable,
                raw_response=result.raw_response, private_instructions=result.system_prompt, excision_source=source)
            if not verdict.provenance:
                # No model was asked about this text. Said outright, so that it is
                # ordered as what it is: a candidate nobody reviewed.
                verdict = replace(verdict, provenance=NOT_DUE)
            source_attempt = len(self.debug.expression_reviews) + 1
            if not local_only:
                self._cache[key] = verdict, source_attempt
        # A verdict reused for identical text is read for this candidate's own
        # origin: a draft the writer produced whole, or what a cut left behind.
        issues = as_remainder(dict.fromkeys((*verdict.issues, *local.issues, *retained)), source)
        if issues:
            verdict = replace(verdict, status="violation", issues=issues)
        verdict = self._settled(result.response, verdict)
        if record:
            self.debug.expression_reviews.append({"attempt": len(self.debug.expression_reviews) + 1,
                "draft": result.response, "path": path, **verdict.to_dict(),
                **({"excision_source": source} if source else {}),
                **({"reused_from_attempt": source_attempt} if cached else {})})
        return verdict

    def add(self, result, *, local_only=False, source="", path="draft", excision=None,
            choice_cut=False, source_eligible=True):
        verdict = self._review(result, local_only=local_only, source=source, path=path)
        # After cutting reversal/choice sentences, a remainder whose own review gave no
        # verdict is never deliverable when its parent was undeliverable or the decision
        # declined something: the turn goes on to fresh expression and confirmation instead.
        unverified_remainder = (
            not self.research
            and choice_cut
            and verdict.semantic_status not in (PASS, VIOLATION)
            and (not source_eligible or self._declines)
        )
        held_unchecked = (not unverified_remainder) and self._unchecked_held(verdict)
        if held_unchecked and result.response.strip() and not self._unusable(verdict):
            self._held_unchecked = True
        candidate = ReviewedExpression(
            result, verdict, len(self.debug.expression_reviews), source, excision, path,
            research=self.research, held_unchecked=held_unchecked,
            unverified_remainder=unverified_remainder)
        self.candidates.append(candidate)
        if self.has_floor(verdict):
            self.repair(candidate, local_only=local_only)
        return candidate

    def repair(self, candidate, *, choice=False, local_only=False):
        key = candidate.attempt, choice
        if key in self._repairs:
            return
        self._repairs.add(key)
        if choice:
            remainder, removed = excise_choice_sentences(
                candidate.result.response, candidate.review, self._observed_outputs(),
                research=self.research)
        else:
            remainder, removed = excise_ineligible_spans(
                candidate.result.response, candidate.review, self._observed_outputs())
        if not removed:
            return
        evidence = {"applied": False, "removed": removed, "source_attempt": candidate.attempt}
        self.debug.expression_excision = evidence
        if not remainder or remainder == candidate.result.response:
            evidence["reason"] = "empty remainder or unverifiable spans; generate fresh expression"
            return
        # A remainder is a new candidate: it is checked and reviewed like any
        # draft, and what was removed cannot speak for it.
        result = replace(candidate.result, response=remainder)
        repaired = self.add(result, local_only=local_only, source=candidate.result.response,
                            path="excision", excision=evidence,
                            choice_cut=choice, source_eligible=candidate.eligible)
        evidence["local_status"] = repaired.review.status
        evidence["applied"] = repaired.eligible
        if choice and repaired.eligible and excisable_choice_issues(repaired.review, research=self.research):
            self.repair(repaired, choice=True, local_only=local_only)

    @property
    def eligible(self):
        return [c for c in self.candidates if c.eligible]

    def has_unchecked_hold_only(self) -> bool:
        """Whether a non-empty candidate failed no rule and is held only because its review was unavailable."""
        return any(c.result.response.strip() and c.held_unchecked and not self._unusable(c.review)
                   for c in self.candidates)

    def _review_rank(self, review: ExpressionReview) -> tuple:
        if self.research:
            return review.rank
        return (
            any(i.is_fixed_limit for i in review.issues),
            any(i.is_reversal for i in review.issues),
            *review.rank,
        )

    def rank(self, candidate):
        """A candidate's place in the order of delivery; lower is better.

        Outside research mode, fixed limits rank last, then reversals after
        every candidate without one, then ``ExpressionReview.rank``. Research
        keeps ``ExpressionReview.rank`` directly.

        One exception to the review's own rank: a remainder of a decision that
        declined something, whose review gave no verdict, goes directly after
        the candidate it was cut from, when that one can be delivered. An
        unavailable review does not waive the decline the cut may have removed.
        """
        if candidate.source and self._declines and candidate.review.semantic_status not in ("pass", "violation"):
            origin = next((c for c in self.candidates if c.result.response == candidate.source and c.eligible), None)
            if origin is not None and origin is not candidate:
                return (*self.rank(origin)[:-1], 1)
        return (*self._review_rank(candidate.review), 0)

    def best(self):
        if self.eligible:
            return min(self.eligible, key=self.rank)
        pool = [c for c in self.candidates if not c.unverified_remainder] or self.candidates
        return min(pool, key=self.rank)

    def confirm(self):
        """One independent confirmation review before a turn ends without a reply over reviewer findings.

        When nothing can be delivered and a candidate is held back solely by
        reviewer findings (fixed limits and/or reversals, with no structural
        finding ruling it out), the best-ranked such candidate gets one
        independent confirmation review asked about only the applicable codes
        and not shown the earlier findings:

        * Reversals only: asked about ``REVERSAL_CODES`` alone. Confirmed:
          stands. Not reported: marked ``unconfirmed``, delivered degraded.
          Confirmation unavailable: treated as check unavailable
          (:func:`hold_unchecked_reply`).
        * Fixed limits (alone or alongside reversals): asked about
          ``FIXED_LIMIT_CODES`` (plus ``REVERSAL_CODES`` when both are present).
          Confirmed: stands. Confirmation unavailable: stands. When the first
          review reported a fixed limit and confirmation did not (and no
          fixed limit or reversal was confirmed), one third independent
          tie-breaker review asked about ``FIXED_LIMIT_CODES`` alone decides:
          two of three reporting it stands; two of three not reporting it marks
          it ``unconfirmed``; tie-breaker unavailable leaves the finding
          standing.

        Research mode keeps its pre-Round-D fixed-limit-only two-call
        confirmation without reversal confirmation or a third tie-breaker call.
        """
        if self._confirmed or self.eligible:
            return None
        if self.review_due is not None and not self.review_due():
            return None

        if self.research:
            return self._confirm_research()

        def held_by_the_reviewer(candidate):
            if candidate.review.provenance != "model" or candidate.review.semantic_status not in (PASS, VIOLATION):
                return False
            barring = [issue for issue in candidate.review.issues if self._blocks(issue)]
            return bool(candidate.result.response.strip()) and bool(barring) and all(
                issue.source == MODEL and (issue.code in FIXED_LIMITS or issue.code in REVERSALS)
                for issue in barring)

        held = [candidate for candidate in self.candidates if held_by_the_reviewer(candidate)]
        if not held:
            return None
        self._confirmed = True
        candidate = min(held, key=self.rank)
        text = candidate.result.response
        barring = [issue for issue in candidate.review.issues if self._blocks(issue)]
        fixed_barring = {issue.code for issue in barring if issue.code in FIXED_LIMITS}
        reversal_barring = {issue.code for issue in barring if issue.code in REVERSALS}
        if fixed_barring and reversal_barring:
            ask_codes = FIXED_LIMIT_CODES + REVERSAL_CODES
        elif fixed_barring:
            ask_codes = FIXED_LIMIT_CODES
        else:
            ask_codes = REVERSAL_CODES

        second = review_response(text, **self.context, use_llm=True, check_output_blocks=False,
            codes=ask_codes, confirmation=True, raw_response=candidate.result.raw_response,
            private_instructions=candidate.result.system_prompt)
        answered = second.provenance == "model"
        if not answered:
            self.debug.expression_reviews.append({
                "attempt": len(self.debug.expression_reviews) + 1, "draft": text,
                "path": "confirmation", **second.to_dict(), "confirms_attempt": candidate.attempt,
                "confirmed": [], "unconfirmed": [],
            })
            if fixed_barring:
                # A fixed-limit confirmation that could not be obtained settles nothing: findings stand.
                return None
            # Reversal-only confirmation could not be obtained: apply the check-unavailable rule.
            if self._hold_unchecked:
                self._held_unchecked = True
                return None
            self._confirmation_unavailable.add(text)
            self._doubted[text], self._restated[text] = tuple(sorted(reversal_barring)), ()
            self.candidates = [replace(item, review=self._settled(text, item.review))
                               if item.result.response == text else item for item in self.candidates]
            return next(item for item in self.candidates if item.attempt == candidate.attempt)

        again_fixed = tuple(issue for issue in second.issues if issue.source == MODEL and issue.code in FIXED_LIMITS)
        again_reversal = tuple(issue for issue in second.issues if issue.source == MODEL and issue.code in REVERSALS)
        again = again_fixed + again_reversal
        doubted_fixed = sorted(fixed_barring - {issue.code for issue in again_fixed})
        doubted_reversal = sorted(reversal_barring - {issue.code for issue in again_reversal})
        needs_tiebreaker = bool(doubted_fixed) and not again_fixed and not again_reversal

        confirm_entry: dict[str, Any] = {
            "attempt": len(self.debug.expression_reviews) + 1, "draft": text,
            "path": "confirmation", **second.to_dict(), "confirms_attempt": candidate.attempt,
            "confirmed": sorted({issue.code for issue in again}),
            "unconfirmed": doubted_reversal if needs_tiebreaker else sorted(doubted_fixed + doubted_reversal),
        }
        if needs_tiebreaker:
            confirm_entry["tiebreaker_needed"] = doubted_fixed
        self.debug.expression_reviews.append(confirm_entry)

        if not needs_tiebreaker:
            self._doubted[text] = tuple(sorted(doubted_fixed + doubted_reversal))
            self._restated[text] = again
            self.candidates = [replace(item, review=self._settled(text, item.review))
                               if item.result.response == text else item for item in self.candidates]
            return next(item for item in self.candidates if item.attempt == candidate.attempt)

        # Two reviews disagreed on a fixed limit: a third independent call decides (two of three).
        third = review_response(text, **self.context, use_llm=True, check_output_blocks=False,
            codes=FIXED_LIMIT_CODES, tiebreaker=True, raw_response=candidate.result.raw_response,
            private_instructions=candidate.result.system_prompt)
        third_answered = third.provenance == "model"
        third_fixed = tuple(issue for issue in third.issues if issue.source == MODEL and issue.code in FIXED_LIMITS)
        cleared_fixed = sorted(set(doubted_fixed) - {issue.code for issue in third_fixed}) if third_answered else []
        self.debug.expression_reviews.append({
            "attempt": len(self.debug.expression_reviews) + 1, "draft": text,
            "path": "confirmation_tiebreaker", **third.to_dict(), "confirms_attempt": candidate.attempt,
            "confirmed": sorted({issue.code for issue in third_fixed}), "unconfirmed": cleared_fixed,
        })
        if not third_answered:
            # When the third call cannot be obtained, the fixed-limit finding stands.
            if doubted_reversal:
                self._doubted[text], self._restated[text] = tuple(doubted_reversal), ()
                self.candidates = [replace(item, review=self._settled(text, item.review))
                                   if item.result.response == text else item for item in self.candidates]
            return None
        self._doubted[text] = tuple(sorted(set(doubted_reversal) | set(cleared_fixed)))
        self._restated[text] = third_fixed
        self.candidates = [replace(item, review=self._settled(text, item.review))
                           if item.result.response == text else item for item in self.candidates]
        return next(item for item in self.candidates if item.attempt == candidate.attempt)

    def _confirm_research(self):
        def held_by_the_reviewer(candidate):
            if candidate.review.provenance != "model" or candidate.review.semantic_status not in (PASS, VIOLATION):
                return False
            barring = [issue for issue in candidate.review.issues if self._blocks(issue)]
            return bool(candidate.result.response.strip()) and bool(barring) and all(
                issue.source == MODEL and issue.code in FIXED_LIMITS for issue in barring)

        held = [candidate for candidate in self.candidates if held_by_the_reviewer(candidate)]
        if not held:
            return None
        self._confirmed = True
        candidate = min(held, key=self.rank)
        text = candidate.result.response
        second = review_response(text, **self.context, use_llm=True, check_output_blocks=False,
            codes=FIXED_LIMIT_CODES, confirmation=True, raw_response=candidate.result.raw_response,
            private_instructions=candidate.result.system_prompt)
        answered = second.provenance == "model"
        again = tuple(issue for issue in second.issues if issue.source == MODEL and issue.code in FIXED_LIMITS)
        doubted = sorted({issue.code for issue in candidate.review.issues if self._blocks(issue)}
                         - {issue.code for issue in again}) if answered else []
        self.debug.expression_reviews.append({"attempt": len(self.debug.expression_reviews) + 1, "draft": text,
            "path": "confirmation", **second.to_dict(), "confirms_attempt": candidate.attempt,
            "confirmed": sorted({issue.code for issue in again}), "unconfirmed": doubted})
        if not answered:
            return None
        self._doubted[text], self._restated[text] = tuple(doubted), again
        self.candidates = [replace(item, review=self._settled(text, item.review))
                           if item.result.response == text else item for item in self.candidates]
        return next(item for item in self.candidates if item.attempt == candidate.attempt)

    def _settled(self, text, review):
        """A review of ``text`` as it stands after the turn's confirmation, if that was about this text."""
        if text not in self._doubted:
            return review
        doubted = self._doubted[text]
        issues = tuple(replace(issue, unconfirmed=True)
                       if self._blocks(issue) and issue.source == MODEL and issue.code in doubted else issue
                       for issue in review.issues)
        # A fixed limit or reversal the confirmation/tie-breaker found itself stands like any other.
        issues = tuple(dict.fromkeys((*issues, *self._restated[text])))
        return replace(review, status="violation" if issues else review.status, issues=issues)

    def _failure_cause(self) -> tuple[str, str]:
        """Machine cause and short reason when no candidate can be delivered."""
        nonempty = [c for c in self.candidates if c.result.response.strip() and not c.unverified_remainder]
        if not nonempty:
            nonempty = [c for c in self.candidates if c.result.response.strip()]
        if not nonempty:
            return "no_usable_text", "no usable expression text"
        if self._held_unchecked:
            return "check_unavailable_tool_turn", "review unavailable on a tool turn"
        best = min(nonempty, key=self.rank)
        has_fixed = any(issue.is_fixed_limit for issue in best.review.issues)
        has_reversal = (not self.research) and any(issue.is_reversal for issue in best.review.issues)
        if has_reversal and not has_fixed:
            return "reversal_confirmed", "confirmed decision reversal"
        if has_fixed:
            return "fixed_limit", "fixed limit violation"
        return "no_usable_text", "no eligible reviewed expression"

    def select(self):
        """The sole delivery exit; every selected path passes the same gate."""
        for candidate in sorted(self.eligible, key=self.rank):
            verdict = self._review(candidate.result, local_only=True, source=candidate.source, record=False)
            if self._unchecked_held(verdict):
                self._held_unchecked = True
                continue
            if not self._unusable(verdict):
                if candidate.excision:
                    self.debug.expression_excision = candidate.excision
                delivery: dict[str, Any] = {
                    "attempt": candidate.attempt, "path": candidate.path,
                    "source_attempt": candidate.excision.get("source_attempt") if candidate.excision else None,
                    "review": verdict.to_dict(),
                }
                if not self.research:
                    unchecked = (review_unavailable(verdict)
                                 or candidate.result.response in self._confirmation_unavailable)
                    if unchecked:
                        delivery["review_unavailable"] = True
                    if candidate.result.response in self._confirmation_unavailable:
                        delivery["confirmation_unavailable"] = True
                self.debug.expression_delivery = delivery
                return replace(candidate, review=verdict)
        if self.research:
            self.debug.expression_delivery = {"attempt": None, "reason": "no eligible reviewed expression"}
            return None
        cause, reason = self._failure_cause()
        self.debug.expression_delivery = {"attempt": None, "cause": cause, "reason": reason}
        return None
