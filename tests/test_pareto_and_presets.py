from src.data_generator import generate_demo_data
from src.pareto import is_pareto_efficient, run_pareto_search
from src.presets import PRESETS
import pandas as pd


def test_three_executive_presets_exist():
    assert set(PRESETS) == {"Status Quo", "Growth", "Cost Optimization"}
    for preset in PRESETS.values():
        assert "planned_hires" in preset
        assert "recruiters" in preset


def test_pareto_search_seed_reproducible(demo_df, status_quo_params):
    a = run_pareto_search(demo_df, status_quo_params, n_trials=12, seed=5)
    b = run_pareto_search(demo_df, status_quo_params, n_trials=12, seed=5)
    assert a["results"].equals(b["results"])
    assert len(a["pareto"]) >= 1
    assert len(a["pareto"]) <= len(a["results"])


def test_pareto_filter_marks_dominated_points():
    df = pd.DataFrame(
        {
            "final_cost": [10.0, 12.0, 9.0],
            "final_hc": [100, 90, 110],
            "risk_pct": [20.0, 25.0, 18.0],
        }
    )
    pareto = is_pareto_efficient(df)
    # Row 1 is dominated by both cheaper/higher-HC alternatives.
    assert 1 not in pareto.index
    assert 2 in pareto.index


def test_growth_preset_increases_headcount_vs_status_quo():
    df = generate_demo_data(n=120, random_seed=42)
    from src.simulator import WorkforceSimulator

    sim = WorkforceSimulator(df, seed=42)

    def run(name):
        preset = PRESETS[name]
        hist, _, _, _ = sim.run_scenario(
            planned_hires_per_month=preset["planned_hires"],
            promotion_rate=preset["promotion_rate"],
            salary_inflation=preset["salary_inflation"],
            attrition_multiplier=preset["attrition_multiplier"],
            hire_dist={
                "L3": preset["hire_l3"],
                "L4": preset["hire_l4"],
                "L5": preset["hire_l5"],
                "L6": preset["hire_l6"],
            },
            promo_bump_pct=preset["promo_bump"],
            backfill_delay=preset["backfill_delay"],
            cost_per_hire_lakhs=preset["cost_per_hire"],
            promotion_cycle_months=preset["promotion_cycle"],
            recruiters=preset["recruiters"],
            req_per_recruiter=preset["req_per_recruiter"],
            offer_accept_rate=preset["offer_accept_rate"],
            revenue_per_fte_lakh=preset["revenue_per_fte_lakh"],
            enable_cascade=preset["enable_cascade"],
            seed=42,
        )
        return hist

    status = run("Status Quo")
    growth = run("Growth")
    assert growth["headcount"].iloc[-1] > status["headcount"].iloc[-1]
