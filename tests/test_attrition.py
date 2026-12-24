import numpy as np
import pytest

from src.attrition_model import CalibrationError, calibrate, monthly_probability, yearly_hazard
from src.data_generator import generate_demo_data
from src.futures import draw_worlds, run_futures
from src.plan import World
from src.simulator import Roster
from tests.helpers import CALM, CERTAIN, QUIET, ROSTER


@pytest.mark.parametrize("rate", [0.12, 0.25, 0.60])
def test_the_rate_you_enter_is_the_rate_you_get(rate):
    world = CALM.with_(annual_attrition=rate, first_year_attrition=None)
    runs = run_futures(ROSTER, QUIET, draw_worlds(world, 150, 1, CERTAIN))
    realised = (runs["resignations"].sum(axis=1) / runs["headcount"].mean(axis=1)).mean()
    assert realised == pytest.approx(rate, rel=0.07)


def test_first_year_rate_is_what_a_new_joiner_faces():
    first, other = calibrate(ROSTER.tenure, ROSTER.ratio(), 0.18, 0.25)
    stay = (1 - monthly_probability(yearly_hazard(np.zeros(1), np.ones(1), first, other))) ** 12
    assert 1 - stay[0] == pytest.approx(0.25)


def test_groups_move_risk_around_but_not_the_total():
    for groups in (True, False):
        ratio = ROSTER.ratio(groups)
        first, other = calibrate(ROSTER.tenure, ratio, 0.18, 0.25)
        total = yearly_hazard(ROSTER.tenure, ratio, first, other).mean()
        assert total == pytest.approx(0.18)


def test_rates_that_cannot_both_be_true_are_refused():
    with pytest.raises(CalibrationError):
        calibrate(ROSTER.tenure, ROSTER.ratio(), 0.02, 0.60)


def test_gender_and_age_cannot_change_the_answer():
    df = generate_demo_data(100, 1)
    other = df.assign(gender="F", age=58)
    assert (Roster.from_frame(df).ratio() == Roster.from_frame(other).ratio()).all()


def test_unknown_labels_are_refused_not_guessed():
    df = generate_demo_data(20, 1)
    df.loc[0, "performance_rating"] = "Star"
    with pytest.raises(ValueError, match="Star"):
        Roster.from_frame(df)


def test_uncertain_rates_stay_possible():
    from src.futures import Uncertainty

    for w, _ in draw_worlds(World(), 2000, 1, Uncertainty(1.0, 0.5, 0.3, 0.3)):
        assert w.annual_attrition > 0
        assert 0 <= w.first_year_attrition < 1
        assert 0 <= w.offer_accept_rate <= 1
        assert 0 <= w.offer_dropout_rate <= 0.95
