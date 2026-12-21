"""Workforce Scenario Engine — thin Streamlit UI over the src/ package."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.comparison import comparison_table, scenario_kpis
from src.constants import (
    DEFAULT_SEED,
    MAX_UPLOAD_MB,
    MONTE_CARLO_RUNS,
    STREAMLIT_DEMO_URL,
)
from src.data_generator import generate_demo_data
from src.export import dataframe_csv_bytes, figure_png_bytes, report_bundle_bytes
from src.methodology import methodology_markdown
from src.monte_carlo import run_monte_carlo
from src.pareto import cheapest_pareto_hitting_target, run_pareto_search
from src.presets import DEFAULT_PRESET, PRESETS
from src.retention import retention_roi, select_retention_target
from src.simulator import WorkforceSimulator, hiring_capacity
from src.validation import CsvValidationError, validate_csv
from src.attrition_model import compute_attrition_probability

st.set_page_config(
    page_title="Workforce Scenario Engine",
    layout="wide",
    page_icon="🧬",
)


def _init_state():
    if st.session_state.get("_initialized"):
        return
    for key, value in PRESETS[DEFAULT_PRESET].items():
        st.session_state.setdefault(key, value)
    st.session_state.setdefault("seed", DEFAULT_SEED)
    st.session_state.setdefault("active_preset", DEFAULT_PRESET)
    st.session_state.setdefault("demo_n", 500)
    st.session_state._initialized = True


def _apply_preset(name: str):
    for key, value in PRESETS[name].items():
        st.session_state[key] = value
    st.session_state.active_preset = name
    st.session_state.pareto_results = None
    st.session_state.mc_results = None


_init_state()

st.info(
    "Privacy first: the default dataset is synthetic. Do not upload real PII. "
    "Uploads are validated in-session and never stored.",
    icon="🛡️",
)

with st.sidebar:
    st.header("Executive presets")
    st.button("Status Quo", width="stretch", on_click=_apply_preset, args=("Status Quo",))
    st.button("Growth", width="stretch", on_click=_apply_preset, args=("Growth",))
    st.button(
        "Cost Optimization", width="stretch", on_click=_apply_preset, args=("Cost Optimization",)
    )
    st.caption(f"Active preset: **{st.session_state.active_preset}**")

    st.header("Reproducibility")
    seed = st.number_input("Random seed", min_value=0, max_value=1_000_000, step=1, key="seed")

    st.header("Core levers")
    planned_hires = st.slider("Planned growth hires / month", 0, 50, key="planned_hires")
    promotion_rate = st.slider("Promotion rate", 0.0, 0.3, step=0.01, key="promotion_rate")
    salary_inflation = st.slider("Salary inflation %", 0, 20, key="salary_inflation")
    attrition_multiplier = st.slider(
        "Attrition multiplier", 0.5, 1.8, step=0.1, key="attrition_multiplier"
    )
    backfill_delay = st.slider("Backfill delay (months)", 0, 6, key="backfill_delay")
    promo_bump = st.slider("Promo bump %", 0, 30, key="promo_bump")
    cost_per_hire = st.slider("Cost per hire (lakhs)", 0, 10, key="cost_per_hire")
    promotion_cycle = st.slider("Promo cycle (months)", 1, 12, key="promotion_cycle")

    st.header("Talent supply chain")
    recruiters = st.slider("Recruiters", 1, 20, key="recruiters")
    req_per_recruiter = st.slider("Reqs / recruiter / month", 1, 10, key="req_per_recruiter")
    offer_accept_rate = st.slider(
        "Offer accept rate", 0.3, 1.0, step=0.05, key="offer_accept_rate"
    )
    revenue_per_fte_lakh = st.slider("Revenue / FTE / month (lakhs)", 1, 50, key="revenue_per_fte_lakh")
    enable_cascade = st.checkbox("Enable attrition cascade", key="enable_cascade")
    capacity = hiring_capacity(recruiters, req_per_recruiter, offer_accept_rate)
    st.caption(
        f"Hiring capacity = {recruiters} × {req_per_recruiter} × {offer_accept_rate:.0%} "
        f"= **{capacity} hires/month**"
    )

    st.header("Hiring mix")
    hire_l3 = st.slider("L3 %", 0, 100, key="hire_l3")
    hire_l4 = st.slider("L4 %", 0, 100, key="hire_l4")
    hire_l5 = st.slider("L5 %", 0, 100, key="hire_l5")
    hire_l6 = st.slider("L6 %", 0, 100, key="hire_l6")

    st.header("Restructuring")
    restructure_enabled = st.checkbox("Enable restructuring", key="restructure_enabled")
    cut_count = st.slider("Cut count", 0, 200, key="cut_count")
    severance_months = st.slider("Severance months", 0, 12, key="severance_months")

    st.header("Data source")
    uploaded_file = st.file_uploader(
        f"Upload CSV (max {MAX_UPLOAD_MB} MB)",
        type=["csv"],
        help="Required columns: level, department, tenure_months, performance_rating, salary_lakhs, promotion_readiness",
    )


@st.cache_data(show_spinner=False)
def _demo_frame(n: int, seed: int):
    return generate_demo_data(n=n, random_seed=seed)


data_error = None
if uploaded_file is not None:
    try:
        df = validate_csv(uploaded_file, max_upload_mb=MAX_UPLOAD_MB)
        df = compute_attrition_probability(df)
        st.sidebar.success(f"Loaded {len(df)} rows from CSV")
    except CsvValidationError as exc:
        data_error = str(exc)
        df = _demo_frame(500, int(seed))
        st.sidebar.error(data_error)
else:
    df = _demo_frame(500, int(seed))
    st.sidebar.success("Demo 500 loaded (synthetic)")

if data_error:
    st.error(f"CSV upload rejected: {data_error} Showing the synthetic demo instead.")

hire_dist = {"L3": hire_l3, "L4": hire_l4, "L5": hire_l5, "L6": hire_l6}
params = {
    "planned_hires_per_month": int(planned_hires),
    "promotion_rate": float(promotion_rate),
    "salary_inflation": float(salary_inflation),
    "attrition_multiplier": float(attrition_multiplier),
    "hire_dist": hire_dist,
    "promo_bump_pct": float(promo_bump),
    "backfill_delay": int(backfill_delay),
    "cost_per_hire_lakhs": float(cost_per_hire),
    "promotion_cycle_months": int(promotion_cycle),
    "recruiters": int(recruiters),
    "req_per_recruiter": int(req_per_recruiter),
    "offer_accept_rate": float(offer_accept_rate),
    "revenue_per_fte_lakh": float(revenue_per_fte_lakh),
    "enable_cascade": bool(enable_cascade),
}
restruct_cfg = (
    {
        "enabled": True,
        "cut_count": int(cut_count),
        "criteria": "performance",
        "protected_levels": [],
        "protected_depts": [],
        "severance_months": int(severance_months),
        "spread_months": 1,
        "backfill": False,
    }
    if restructure_enabled
    else None
)

sim = WorkforceSimulator(df, seed=int(seed))
hist, final_df, total_sev, total_re = sim.run_scenario(**params, restructuring=restruct_cfg)

baseline_preset = PRESETS["Status Quo"]
baseline_params = {
    "planned_hires_per_month": baseline_preset["planned_hires"],
    "promotion_rate": baseline_preset["promotion_rate"],
    "salary_inflation": baseline_preset["salary_inflation"],
    "attrition_multiplier": baseline_preset["attrition_multiplier"],
    "hire_dist": {
        "L3": baseline_preset["hire_l3"],
        "L4": baseline_preset["hire_l4"],
        "L5": baseline_preset["hire_l5"],
        "L6": baseline_preset["hire_l6"],
    },
    "promo_bump_pct": baseline_preset["promo_bump"],
    "backfill_delay": baseline_preset["backfill_delay"],
    "cost_per_hire_lakhs": baseline_preset["cost_per_hire"],
    "promotion_cycle_months": baseline_preset["promotion_cycle"],
    "recruiters": baseline_preset["recruiters"],
    "req_per_recruiter": baseline_preset["req_per_recruiter"],
    "offer_accept_rate": baseline_preset["offer_accept_rate"],
    "revenue_per_fte_lakh": baseline_preset["revenue_per_fte_lakh"],
    "enable_cascade": baseline_preset["enable_cascade"],
}
base_hist, _, _, _ = sim.run_scenario(**baseline_params, restructuring=None, seed=int(seed))
baseline_kpis = scenario_kpis(base_hist, len(df))
selected_kpis = scenario_kpis(hist, len(df))
compare_df = comparison_table(baseline_kpis, selected_kpis)

st.title("Workforce Scenario Engine")
st.caption(
    "Decision-grade 12-month workforce simulation: Weibull survival, recruiter capacity, "
    "vacancy carry-forward, seeded Monte Carlo, and Pareto search. "
    f"Live demo: {STREAMLIT_DEMO_URL}"
)

k1, k2, k3 = st.columns(3)
k1.metric("Final HC", int(hist["headcount"].iloc[-1]), int(hist["headcount"].iloc[-1] - len(df)))
k2.metric("Effective HC", f"{hist['effective_headcount'].iloc[-1]:.0f}")
k3.metric("Unfilled backlog", int(hist["unfilled_backlog"].iloc[-1]))
k4, k5, k6 = st.columns(3)
k4.metric("Annual payroll", f"₹{hist['annual_payroll_cr'].iloc[-1]:.2f} Cr/yr")
k5.metric("Monthly run-rate", f"₹{hist['monthly_run_rate_cr'].iloc[-1]:.2f} Cr/mo")
k6.metric("CoV lost", f"₹{hist['cov_lakhs'].iloc[-1]:.0f} L")

final_backlog = int(hist["unfilled_backlog"].iloc[-1])
peak_backlog = int(hist["unfilled_backlog"].max())
if peak_backlog > 0:
    st.warning(
        f"Hiring bottleneck: peak open backlog {peak_backlog} roles; "
        f"month-12 backlog {final_backlog}. Capacity is {capacity} hires/month. "
        "This is a capacity constraint, not a data error. Raise recruiters, reqs, or accept rate, "
        "or lower planned hires / backfill demand."
    )
else:
    st.success(
        f"Feasible plan under current capacity ({capacity} hires/month). "
        "Open backlog stayed at 0 for the 12-month horizon."
    )

st.subheader("Headcount and hiring trajectory")
col1, col2 = st.columns(2)
with col1:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["month"], y=hist["headcount"], name="Headcount", line=dict(width=3)))
    fig.add_trace(
        go.Scatter(
            x=hist["month"],
            y=hist["effective_headcount"],
            name="Effective HC (ramped)",
            line=dict(dash="dash"),
        )
    )
    fig.update_layout(
        title="Headcount vs effective capacity",
        height=350,
        template="plotly_white",
        xaxis_title="Month",
        yaxis_title="People",
    )
    st.plotly_chart(fig, width="stretch")
with col2:
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=hist["month"], y=hist["hires"], name="Hired"))
    fig2.add_trace(go.Bar(x=hist["month"], y=hist["unfilled_backlog"], name="Open backlog"))
    fig2.update_layout(
        title="Hires vs carried-forward backlog",
        barmode="group",
        height=350,
        template="plotly_white",
        xaxis_title="Month",
    )
    st.plotly_chart(fig2, width="stretch")

st.subheader("Side-by-side scenario comparison")
st.caption("Baseline is the Status Quo preset on the same roster and seed. Selected is the current lever set.")
st.dataframe(compare_df, width="stretch", hide_index=True)

st.divider()
st.header("Survival attrition and retention ROI")
risk_df = final_df.sort_values("attrition_probability", ascending=False).head(20)
st.markdown("**Top 20 flight risks (Weibull survival + Cox-style hazard ratios)**")
st.dataframe(
    risk_df[
        [
            "employee_id",
            "level",
            "department",
            "performance_rating",
            "tenure_months",
            "compa_ratio",
            "weibull_hazard",
            "attrition_probability",
            "attrition_risk_bucket",
            "is_regrettable",
        ]
    ],
    width="stretch",
    hide_index=True,
)

ret_col1, ret_col2, ret_col3 = st.columns(3)
with ret_col1:
    bonus_pool_lakh = st.slider("Retention bonus per person (lakh)", 1, 10, 3)
    uplift = st.slider("P(prevent) uplift if bonus given", 0.1, 0.8, 0.4)
with ret_col2:
    target_group = st.selectbox(
        "Target",
        ["High+Critical All", "High+Critical Regrettable", "Critical Only", "Ready Now High Risk"],
    )
    target_df = select_retention_target(final_df, target_group)
    st.metric("Eligible", len(target_df))
with ret_col3:
    roi = retention_roi(target_df, bonus_pool_lakh, uplift, revenue_per_fte_lakh)
    st.metric("Expected saves", f"{roi['expected_saves']:.1f} people")
    st.metric("Cost", f"₹{roi['cost_lakhs']:.0f} L")
    st.metric("ROI", f"{roi['roi_pct']:.0f}%", f"Net ₹{roi['net_lakhs']:.0f} L")
    st.caption(
        f"CoV = {roi['avg_cov_lakhs']:.0f} L per exit (2.5 months of revenue). "
        f"Uplift {uplift * 100:.0f}%."
    )

if enable_cascade:
    dept_risk = final_df.groupby("department")["attrition_probability"].mean().sort_values(ascending=False)
    st.info(
        f"Cascade is on. Highest average risk: {dept_risk.index[0]} "
        f"({dept_risk.iloc[0] * 100:.1f}%). If a department has >2 exits in a month, "
        "next-month leave probability is multiplied by 1.4."
    )

st.divider()
st.header("Pareto frontier search")
st.markdown("Search 50–500 seeded trials and keep non-dominated plans on cost, headcount, and risk.")
p_col1, p_col2, p_col3 = st.columns(3)
with p_col1:
    n_trials = st.slider("Trials", 50, 500, 200, step=50)
    target_hc_input = st.number_input("Target HC", value=int(len(df) * 1.1))
with p_col2:
    max_cost_input = st.number_input(
        "Max monthly cost (₹ Cr)", value=float(hist["monthly_cost_cr"].iloc[-1] * 1.2)
    )
with p_col3:
    run_pareto = st.button("Run Pareto search", type="primary")

if "pareto_results" not in st.session_state:
    st.session_state.pareto_results = None

if run_pareto:
    with st.spinner(f"Running {n_trials} seeded scenarios..."):
        st.session_state.pareto_results = run_pareto_search(
            df,
            params,
            n_trials=n_trials,
            seed=int(seed),
            target_hc=target_hc_input,
            max_cost=max_cost_input,
        )

if st.session_state.pareto_results is not None:
    res_df = st.session_state.pareto_results["results"]
    pareto_df = st.session_state.pareto_results["pareto"]
    st.success(f"Found {len(pareto_df)} Pareto-optimal plans out of {len(res_df)}")
    fig_p = go.Figure()
    fig_p.add_trace(
        go.Scatter(
            x=res_df["final_cost"],
            y=res_df["final_hc"],
            mode="markers",
            marker=dict(
                color=res_df["risk_pct"],
                colorscale="RdYlGn_r",
                showscale=True,
                colorbar=dict(title="Risk%"),
                size=8,
                opacity=0.5,
            ),
            name="All trials",
        )
    )
    fig_p.add_trace(
        go.Scatter(
            x=pareto_df["final_cost"],
            y=pareto_df["final_hc"],
            mode="markers",
            marker=dict(color="black", size=12, symbol="star"),
            name="Pareto frontier",
        )
    )
    fig_p.update_layout(
        title="Pareto frontier: monthly cost vs headcount (color = risk %)",
        xaxis_title="Monthly cost (₹ Cr)",
        yaxis_title="Final headcount",
        height=500,
        template="plotly_white",
    )
    fig_p.add_hline(y=target_hc_input, line_dash="dot", annotation_text="Target HC")
    fig_p.add_vline(x=max_cost_input, line_dash="dot", annotation_text="Max cost")
    st.plotly_chart(fig_p, width="stretch")
    st.dataframe(
        pareto_df.sort_values("final_cost").head(5)[
            ["planned_hires", "recruiters", "attrition_mult", "final_hc", "final_cost", "risk_pct", "unfilled", "cov"]
        ],
        width="stretch",
        hide_index=True,
    )
    best = cheapest_pareto_hitting_target(pareto_df, target_hc_input)
    if best is not None:
        st.caption(
            f"Cheapest Pareto plan hitting target HC: {int(best['planned_hires'])} hires/month, "
            f"{int(best['recruiters'])} recruiters, HC {int(best['final_hc'])}, "
            f"monthly cost ₹{best['final_cost']:.2f} Cr."
        )
    else:
        st.caption("No Pareto plan currently hits the target headcount.")

st.divider()
st.header("Monte Carlo fan chart")
st.caption(
    f"{MONTE_CARLO_RUNS} seeded runs with hiring, attrition, recruiter, and accept-rate uncertainty. "
    "The fan shows P10 / P50 / P90 headcount by month."
)
if "mc_results" not in st.session_state:
    st.session_state.mc_results = None

if st.button("Run Monte Carlo 1000"):
    with st.spinner("Running 1,000 seeded Monte Carlo paths..."):
        st.session_state.mc_results = run_monte_carlo(
            df,
            params,
            n_runs=MONTE_CARLO_RUNS,
            seed=int(seed),
            restructuring=restruct_cfg,
        )

mc_fig = None
if st.session_state.mc_results is not None:
    mc = st.session_state.mc_results
    mc_df = mc["runs"]
    fan = mc["fan"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "P50 HC",
        int(mc_df["final_headcount"].median()),
        f"P10 {int(mc_df['final_headcount'].quantile(0.1))} / P90 {int(mc_df['final_headcount'].quantile(0.9))}",
    )
    c2.metric("P50 monthly cost", f"₹{mc_df['final_cost'].median():.2f} Cr")
    c3.metric("P50 CoV lost", f"₹{mc_df['cov'].median():.0f} L")
    c4.metric("Wall clock", f"{mc['elapsed_seconds']:.2f} s")

    mc_fig = go.Figure()
    mc_fig.add_trace(
        go.Scatter(
            x=list(fan["month"]) + list(fan["month"][::-1]),
            y=list(fan["hc_p90"]) + list(fan["hc_p10"][::-1]),
            fill="toself",
            fillcolor="rgba(31,119,180,0.18)",
            line=dict(color="rgba(255,255,255,0)"),
            name="P10–P90",
            hoverinfo="skip",
        )
    )
    mc_fig.add_trace(go.Scatter(x=fan["month"], y=fan["hc_p50"], name="P50", line=dict(width=3)))
    mc_fig.add_trace(go.Scatter(x=fan["month"], y=fan["hc_p10"], name="P10", line=dict(dash="dot")))
    mc_fig.add_trace(go.Scatter(x=fan["month"], y=fan["hc_p90"], name="P90", line=dict(dash="dot")))
    mc_fig.update_layout(
        title="Headcount fan chart (P10 / P50 / P90)",
        xaxis_title="Month",
        yaxis_title="Headcount",
        height=380,
        template="plotly_white",
    )
    st.plotly_chart(mc_fig, width="stretch")

    fig_mc = go.Figure(data=[go.Histogram(x=mc_df["final_headcount"], nbinsx=40)])
    fig_mc.update_layout(
        title="Final headcount distribution",
        xaxis_title="Month-12 headcount",
        template="plotly_white",
        height=320,
    )
    st.plotly_chart(fig_mc, width="stretch")

st.divider()
with st.expander("Assumptions & Methodology", expanded=True):
    st.markdown(methodology_markdown())

st.subheader("Export")
ex1, ex2, ex3, ex4 = st.columns(4)
ex1.download_button(
    "Download trajectory CSV",
    data=dataframe_csv_bytes(hist),
    file_name="simulation_trajectory.csv",
    mime="text/csv",
    width="stretch",
)
ex2.download_button(
    "Download comparison CSV",
    data=dataframe_csv_bytes(compare_df),
    file_name="scenario_comparison.csv",
    mime="text/csv",
    width="stretch",
)
try:
    png_bytes = figure_png_bytes(fig)
    ex3.download_button(
        "Download headcount PNG",
        data=png_bytes,
        file_name="headcount_trajectory.png",
        mime="image/png",
        width="stretch",
    )
except Exception:
    ex3.caption("PNG export needs kaleido; CSV/HTML bundle still works.")

figures = {"headcount_trajectory": fig, "hires_vs_backlog": fig2}
if mc_fig is not None:
    figures["monte_carlo_fan"] = mc_fig
ex4.download_button(
    "Download report bundle",
    data=report_bundle_bytes(hist, compare_df, figures),
    file_name="workforce_scenario_report.zip",
    mime="application/zip",
    width="stretch",
)

st.caption(
    "Built by Sanuj Krishnan — HR leader and Work Engineering builder. "
    "MIT licensed. Seeded, auditable, and synthetic-data first."
)
