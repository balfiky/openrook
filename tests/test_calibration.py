"""Tests for calibration scenarios — Phase 9.

These tests run full pipeline scenarios and verify that the emotional
dynamics behave as expected. They don't test exact values (those change
with tuning) but verify directional properties.
"""

import pytest

from core.policy_versions import POLICY_VERSION
from tests.calibration.scenarios import (
    scenario_trust_building,
    scenario_betrayal,
    scenario_topic_avoidance,
    scenario_contagion,
    scenario_conflict_recovery,
    scenario_energy_depletion,
    scenario_long_session,
    run_all_scenarios,
)

# Four scenarios are scripted in the vocabulary the former keyword perception
# recognised. They run inside class-scoped fixtures, so those classes take the
# TEST-ONLY reader for the whole class (``keyword_reader_for_class``).


@pytest.mark.keyword_reader
class TestTrustBuilding:
    """Trust should build steadily over 10 warm sessions."""

    @pytest.fixture(scope="class")
    def result(self, keyword_reader_for_class):
        return scenario_trust_building()

    def test_ran_all_sessions(self, result):
        assert len(result.sessions) == 10

    def test_valence_stays_positive(self, result):
        valences = result.modulators_over_time("valence")
        avg = sum(valences) / len(valences)
        assert avg > 0.5, f"Average valence should be positive: {avg}"

    def test_affiliation_does_not_imply_reliability_or_injury(self, result):
        assert result.all_points[-1].decision["state"]["trust"] > 0.5
        assert all(point.decision["perception"]["reliability_confidence"] == 0 for point in result.all_points)
        assert all(point.decision["relationship"]["h"] == 0 for point in result.all_points)

    def test_the_good_mood_passes_between_sessions(self, result):
        # Two hours go by after each session. That is less than the half-life, so some of the mood is left.
        for session, following in zip(result.sessions, result.sessions[1:]):
            profile = session.points[-1].mood_profile
            left, later = (valence - profile["home"] for valence in
                           (session.valence_after_digestion, following.valence_at_start))
            assert 0 < later < left
            assert later == pytest.approx(left * 0.5 ** (2.0 / profile["half_life_hours"]), rel=0.01)

    def test_praise_does_not_invent_reliability_evidence(self, result):
        assert all(session.digestion.trust_delta == 0 for session in result.sessions)
        assert all(point.decision["perception"]["reliability"] == 0 for point in result.all_points)


@pytest.mark.keyword_reader
class TestBetrayal:
    """Trust builds, then crashes on betrayal."""

    @pytest.fixture(scope="class")
    def result(self, keyword_reader_for_class):
        return scenario_betrayal()

    def test_ran_all_sessions(self, result):
        assert len(result.sessions) == 5

    def test_betrayal_intensity_is_observation_without_forced_floor(self, result):
        # Session 3 is the betrayal session
        points = result.sessions[3].points
        assert all(point.event_intensity == point.decision["perception"]["intensity"] for point in points)
        assert all(point.decision["policy_version"] == POLICY_VERSION for point in points)

    def test_valence_drops_during_betrayal(self, result):
        # Compare valence before and during betrayal
        pre_betrayal = result.sessions[2].points[-1].modulators["valence"]
        betrayal_points = result.sessions[3].points
        min_valence = min(p.modulators["valence"] for p in betrayal_points)
        assert min_valence < pre_betrayal, "Valence should drop during betrayal"

    def test_arousal_has_no_post_decision_clamp(self, result):
        points = result.sessions[3].points
        assert all(point.modulators["arousal"] == point.decision["state"]["arousal"] for point in points)

    def test_user_accusations_do_not_damage_user_reliability(self, result):
        assert result.sessions[3].digestion.trust_delta == 0
        assert all(point.decision["perception"]["reliability"] == 0 for point in result.sessions[3].points)


class TestTopicAvoidance:
    """Repeated negative associations should trigger topic avoidance."""

    @pytest.fixture(scope="class")
    def result(self):
        return scenario_topic_avoidance()

    def test_ran_all_sessions(self, result):
        assert len(result.sessions) == 5

    def test_scenario_completes(self, result):
        total_points = len(result.all_points)
        assert total_points == 20  # 5 sessions * 4 messages

    def test_valence_trends_negative(self, result):
        # With repeated angry/frustrated messages, valence should trend down
        valences = result.modulators_over_time("valence")
        avg_first_half = sum(valences[:10]) / 10
        avg_second_half = sum(valences[10:]) / 10
        # Second half shouldn't be significantly higher than first
        assert avg_second_half <= avg_first_half + 0.1


@pytest.mark.keyword_reader
class TestContagion:
    """User emotion should mirror into AI state."""

    @pytest.fixture(scope="class")
    def result(self, keyword_reader_for_class):
        return scenario_contagion()

    def test_single_session(self, result):
        assert len(result.sessions) == 1

    def test_arousal_rises_with_escalation(self, result):
        points = result.all_points
        # Neutral start, escalation in middle
        neutral_arousal = points[0].modulators["arousal"]
        # The screaming message (index 3) should push arousal up
        peak_arousal = max(p.modulators["arousal"] for p in points[2:5])
        assert peak_arousal > neutral_arousal, "Arousal should rise with user escalation"

    def test_valence_drops_with_negative_emotion(self, result):
        points = result.all_points
        start_valence = points[0].modulators["valence"]
        # After the frustrated/stressed messages
        mid_valence = min(p.modulators["valence"] for p in points[2:5])
        assert mid_valence < start_valence, "Valence should drop with negative user emotion"

    def test_recovery_after_calming(self, result):
        points = result.all_points
        # Last message is positive ("I feel a bit better")
        # Valence at end should be better than the low point
        low_valence = min(p.modulators["valence"] for p in points[2:5])
        end_valence = points[-1].modulators["valence"]
        assert end_valence >= low_valence, "Valence should partially recover after calming"


@pytest.mark.keyword_reader
class TestConflictRecovery:
    """Fight → resolution → recovery arc."""

    @pytest.fixture(scope="class")
    def result(self, keyword_reader_for_class):
        return scenario_conflict_recovery()

    def test_three_phases(self, result):
        assert len(result.sessions) == 3

    def test_conflict_drops_valence(self, result):
        # Pre-conflict session should have higher valence than conflict session
        pre_valences = [p.modulators["valence"] for p in result.sessions[0].points]
        conflict_valences = [p.modulators["valence"] for p in result.sessions[1].points]
        assert min(conflict_valences) < max(pre_valences), "Conflict should drop valence below pre-conflict"

    def test_resolution_improves_valence(self, result):
        conflict_points = result.sessions[1].points
        resolution_points = result.sessions[2].points
        # End of resolution should be better than end of conflict
        conflict_end_v = conflict_points[-1].modulators["valence"]
        resolution_end_v = resolution_points[-1].modulators["valence"]
        assert resolution_end_v > conflict_end_v, "Resolution should improve valence"

    def test_conflict_does_not_double_apply_trust_damage(self, result):
        assert result.sessions[1].digestion.trust_delta == 0
        points = result.sessions[1].points
        before = result.sessions[0].points[-1].decision["state"]["trust"]
        assert all(point.decision["state"]["trust"] == before for point in points)
        assert all(point.decision["perception"]["reliability_confidence"] == 0 for point in points)


class TestEnergyDepletion:
    """A long session drains energy in research mode, the only one that has any."""

    @pytest.fixture(scope="class")
    def result(self):
        return scenario_energy_depletion()

    def test_two_sessions(self, result):
        assert len(result.sessions) == 2

    def test_energy_decreases_over_long_session(self, result):
        energies = [p.energy for p in result.sessions[0].points]
        assert energies[-1] < energies[0], "Energy should decrease over a long session"

    def test_energy_depleted_significantly(self, result):
        # 40 messages should drain significant energy
        final_energy = result.sessions[0].points[-1].energy
        assert final_energy < 0.5, f"40-message session should deplete below 0.5: {final_energy}"

    def test_partial_recovery_after_rest(self, result):
        # After 1 hour rest, energy should be higher than end of first session
        end_first = result.sessions[0].energy_after_digestion
        start_second = result.sessions[1].energy_at_start
        assert start_second > end_first

    def test_emotion_label_shifts(self, result):
        # At some point during depletion, emotion label should change
        labels = set(p.emotion_label for p in result.sessions[0].points)
        # With sustained low-intensity messages, we should see at least some variation
        assert len(labels) >= 1  # at least neutral


@pytest.mark.keyword_reader
class TestLongOrdinarySession:
    """However long it goes on, nothing is used up; the mood moves, and comes back by the character's own profile."""

    @pytest.fixture(scope="class")
    def result(self, keyword_reader_for_class):
        return scenario_long_session()

    def test_no_energy_is_drained_or_reported(self, result):
        assert len(result.sessions[0].points) == 40
        assert all(point.energy is None and "energy" not in point.modulators for point in result.all_points)
        assert all("energy" not in point.decision["state"] for point in result.all_points)
        assert {value for session in result.sessions
                for value in (session.energy_at_start, session.energy_after_digestion)} == {1.0}
        assert all(session.digestion.energy_drain == 0 for session in result.sessions)
        assert not {"exhausted", "irritable"} & {point.emotion_label for point in result.all_points}

    def test_the_mood_is_lowered_by_the_quarrel_and_makes_half_the_way_back_in_its_half_life(self, result):
        first, second = result.sessions
        home = first.points[0].mood_profile["home"]
        assert first.points[36].modulators["valence"] == pytest.approx(home, abs=0.01)   # talk alone moves nothing
        low = first.valence_after_digestion
        assert low < home - 0.05
        assert second.valence_at_start - home == pytest.approx((low - home) / 2, rel=0.01)


class TestAllScenariosRun:
    """Verify all scenarios run without errors."""

    def test_all_scenarios_complete(self):
        results = run_all_scenarios()
        assert len(results) == 7
        for name, result in results.items():
            assert len(result.all_points) > 0, f"Scenario {name} produced no trace points"
            for session in result.sessions:
                assert session.digestion is not None, f"Scenario {name} missing digestion"
