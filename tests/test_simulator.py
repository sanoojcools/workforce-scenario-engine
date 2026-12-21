from src.data_generator import generate_demo_data
from src.simulator import WorkforceSimulator, annual_payroll_cr, monthly_run_rate_cr


def test_scenario_runs():
    df = generate_demo_data(n=10, random_seed=1)
    sim = WorkforceSimulator(df, seed=1)
    hist, final_df, sev, re = sim.run_scenario(
        planned_hires_per_month=2,
        promotion_rate=0.1,
        salary_inflation=5,
        attrition_multiplier=1.0,
        hire_dist={"L3": 0.5, "L4": 0.5},
        promo_bump_pct=10,
        backfill_delay=1,
        cost_per_hire_lakhs=1,
        promotion_cycle_months=6,
        restructuring=None,
    )
    assert len(hist) == 12
    assert hist["monthly_cost_cr"].min() >= 0
    assert len(final_df) == hist["headcount"].iloc[-1]
    assert sev >= 0
    assert re >= 0


def test_same_seed_identical_results(demo_df, status_quo_params):
    sim = WorkforceSimulator(demo_df, seed=99)
    a = sim.run_scenario(**status_quo_params, seed=99)
    b = sim.run_scenario(**status_quo_params, seed=99)
    assert a[0].equals(b[0])
    assert a[1]["employee_id"].tolist() == b[1]["employee_id"].tolist()
    c = sim.run_scenario(**status_quo_params, seed=100)
    assert not a[0]["headcount"].equals(c[0]["headcount"]) or not a[0]["attrition"].equals(
        c[0]["attrition"]
    )


def test_salary_inflation_changes_cost(demo_df, status_quo_params):
    sim = WorkforceSimulator(demo_df, seed=42)
    zero = dict(status_quo_params)
    zero["salary_inflation"] = 0
    high = dict(status_quo_params)
    high["salary_inflation"] = 12
    hist0, _, _, _ = sim.run_scenario(**zero, seed=42)
    hist12, _, _, _ = sim.run_scenario(**high, seed=42)
    assert hist12["annual_payroll_cr"].iloc[-1] > hist0["annual_payroll_cr"].iloc[-1]
    assert hist12["monthly_cost_cr"].iloc[-1] > hist0["monthly_cost_cr"].iloc[-1]


def test_annual_vs_monthly_cost_units(tiny_roster, status_quo_params):
    sim = WorkforceSimulator(tiny_roster, seed=1)
    params = dict(status_quo_params)
    params["salary_inflation"] = 0
    params["planned_hires_per_month"] = 0
    params["attrition_multiplier"] = 0.5
    hist, final_df, _, _ = sim.run_scenario(**params, seed=1)
    expected_annual = annual_payroll_cr(final_df["salary_lakhs"])
    expected_monthly = monthly_run_rate_cr(final_df["salary_lakhs"])
    # final_df salary is rounded to 4 decimals for display; allow that residue.
    assert abs(hist["annual_payroll_cr"].iloc[-1] - expected_annual) < 1e-5
    assert abs(hist["monthly_run_rate_cr"].iloc[-1] - expected_monthly) < 1e-5
    assert abs(hist["monthly_run_rate_cr"].iloc[-1] * 12 - hist["annual_payroll_cr"].iloc[-1]) < 1e-9
    # Monthly run-rate must not be mislabeled annual payroll.
    assert hist["monthly_run_rate_cr"].iloc[-1] < hist["annual_payroll_cr"].iloc[-1]


def test_vacancy_carry_forward(tiny_roster, status_quo_params):
    sim = WorkforceSimulator(tiny_roster, seed=3)
    params = dict(status_quo_params)
    params.update(
        {
            "planned_hires_per_month": 6,
            "recruiters": 1,
            "req_per_recruiter": 1,
            "offer_accept_rate": 1.0,
            "backfill_delay": 0,
            "attrition_multiplier": 0.5,
        }
    )
    hist, _, _, _ = sim.run_scenario(**params, seed=3)
    # Capacity is 1 hire/month, so backlog must persist and generally grow.
    assert hist["hiring_capacity"].iloc[0] == 1
    assert hist["unfilled_backlog"].iloc[-1] > 0
    assert hist["unfilled_backlog"].max() >= hist["unfilled_backlog"].iloc[0]
    for i in range(1, len(hist)):
        prev = int(hist["unfilled_backlog"].iloc[i - 1])
        demand = int(hist["demand"].iloc[i])
        planned = int(hist["planned_hires"].iloc[i])
        backfill = int(hist["backfill_due"].iloc[i])
        assert demand == planned + backfill + prev
        hired = int(hist["hires"].iloc[i])
        assert int(hist["unfilled_backlog"].iloc[i]) == max(0, demand - hired)


def test_status_quo_default_is_feasible():
    df = generate_demo_data(n=500, random_seed=42)
    sim = WorkforceSimulator(df, seed=42)
    from src.presets import PRESETS

    preset = PRESETS["Status Quo"]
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
    assert int(hist["unfilled_backlog"].max()) == 0
