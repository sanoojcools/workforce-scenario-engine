"""Assumptions and methodology copy. Must match the implemented equations."""

from __future__ import annotations

from src.constants import (
    ATTRITION_P_MAX,
    ATTRITION_P_MIN,
    MAX_UPLOAD_MB,
    WEIBULL_SCALE_MONTHS,
    WEIBULL_SHAPE,
)


def methodology_markdown() -> str:
    return f"""
### Work Engineering connection
Workforce Scenario Engine treats a headcount plan as a **capacity system**, not a spreadsheet target.
Work Engineering asks whether the work can actually be staffed: survival of the current bench,
recruiter throughput, ramp productivity, vacancy cost, and the cash path of payroll.
The 12-month simulation is the decision object; Monte Carlo fans show uncertainty around that path.

### 1. Weibull survival and Cox-style hazard ratios
Tenure `t` is measured in months.

- Survival: `S(t) = exp(-(t / λ)^k)` with `λ = {WEIBULL_SCALE_MONTHS:.0f}` months and `k = {WEIBULL_SHAPE:.2f}`
- Instantaneous hazard: `h(t) = (k / λ) * (t / λ)^(k - 1)`
- Base 12-month leave probability: `p_w(t) = 1 - S(t+12) / S(t)`
- Cumulative hazard: `H = -ln(1 - p_w)`
- Adjusted probability: `p = clip(1 - exp(-H * HR), {ATTRITION_P_MIN:.2f}, {ATTRITION_P_MAX:.2f})`

Hazard ratios `HR` multiply:
- Performance: LE 1.45, ME 1.00, EE 0.82, GE 0.68
- Promotion readiness: Ready Now 1.18, Ready 1-2Y 1.05, otherwise 1.00
- Tenure < 6 months: 1.20; tenure > 60 months: 0.70
- Sales/Operations: 1.15; Engineering/Tech/R&D: 1.10
- Level L4/L5: 1.10
- Compa-ratio < 0.85: 1.25; compa-ratio > 1.20: 0.80

Gender is **not** a model input. Monthly leave probability is
`1 - (1 - min(p * attrition_multiplier, 0.95))^(1/12)`.

If attrition cascade is enabled and a department had more than 2 exits last month,
that department's monthly leave probability is multiplied by 1.4.

### 2. Salary inflation
Annual CTC compounds monthly:
`salary_m = salary_(m-1) * (1 + inflation/100)^(1/12)`.
New-hire market salaries are inflated by `(1 + inflation/100)^(month/12)`.

### 3. Cost units
`salary_lakhs` is **annual** CTC in lakhs.
- Annual payroll (₹ Cr/yr) = `sum(salary_lakhs) / 100`
- Monthly run-rate (₹ Cr/mo) = annual payroll / 12
- Monthly cost (₹ Cr) = monthly run-rate + hire cost + severance
- Hire cost (₹ Cr) = hires * cost_per_hire_lakhs / 100
- Severance (₹ Cr) = `(sum of leavers' annual salary_lakhs / 12) * severance_months / 100`

### 4. Talent supply chain and vacancy carry-forward
Hiring capacity per month:
`capacity = floor(recruiters * reqs_per_recruiter * offer_accept_rate)`

Each month:
`demand = planned_growth_hires + backfill_due + opening_backlog`
`hires = min(demand, capacity)`
`closing_backlog = demand - hires`

Unfilled roles **carry forward** as open backlog. They are not dropped and not double-counted
into a second queue. Cost of vacancy this month = `closing_backlog * revenue_per_fte_lakh`.
The KPI **Unfilled Backlog** is the closing backlog at month 12, not the sum of monthly leftovers.

### 5. Effective headcount
Baseline employees are fully ramped. New hires ramp linearly over the documented months by level
(L3 1.5 … L8 8). Effective HC is the sum of productivity fractions.

### 6. Retention ROI
Expected saves = eligible * mean annual attrition probability * P(prevent) uplift.
Cost of vacancy per save = `revenue_per_fte_lakh * 2.5`.
ROI = (saves * CoV - bonus cost) / bonus cost.

### 7. Monte Carlo
1,000 seeded runs. Each run draws:
- planned hires ~ Normal(plan, 2)
- attrition multiplier ~ Normal(mult, 0.15)
- offer accept rate ~ Normal(rate, 0.10) clipped to [0.3, 1.0]
- recruiters ~ Normal(n, 1)
and then simulates attrition/hiring with a child seed derived from the user seed.
The fan chart shows P10 / P50 / P90 headcount by month.

### 8. Pareto search
Each trial samples planned hires, attrition multiplier, promotion rate, salary inflation,
and recruiters from a seeded RNG, then keeps the non-dominated set for
min monthly cost, max headcount, min High/Critical risk %.

### 9. Data and privacy
Demo data is synthetic. CSV uploads must include:
`level, department, tenure_months, performance_rating, salary_lakhs, promotion_readiness`.
Uploads larger than {MAX_UPLOAD_MB} MB are rejected. Do not upload real PII.

### 10. Reproducibility
Every generator, simulation, Monte Carlo, and Pareto search uses `numpy.random.default_rng(seed)`.
The same seed, data, and levers reproduce the same trajectory.
""".strip()
