import numpy as np
import pytest

from src import backtest
from src.futures import Uncertainty


def test_only_consecutive_years_are_paired():
    pairs = backtest.year_pairs(backtest.load())
    assert len(pairs) == 17
    assert set(pairs["company"]) == {"Infosys", "TCS", "HCLTech", "Wipro"}


def test_a_companys_range_never_uses_its_own_history():
    table = backtest.run()["table"]
    pairs = backtest.year_pairs(backtest.load())
    for company, rows in table.groupby("company"):
        width = np.log(rows["high_pct"] / rows["last_year_pct"]).iloc[0]
        others = pairs[pairs["company"] != company]
        assert width == pytest.approx(backtest.Z80 * backtest.spread(others))


def test_the_default_spread_is_the_measured_one():
    assert Uncertainty().attrition_spread == pytest.approx(backtest.run()["spread"], abs=0.005)


def test_published_result_in_the_docs_is_current():
    r = backtest.run()
    text = (backtest.DATA.parent.parent / "docs" / "BACKTEST.md").read_text()
    assert f"{r['inside']} of {r['pairs']}" in text
    assert f"{r['average_miss_points']:.1f} points" in text
