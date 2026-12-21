# Security & Privacy — Workforce Scenario Engine

## Philosophy: privacy first, synthetic demo

**1. Demo data only**
- The default dataset is synthetic: 500 employees (`EMP_0001` …), generated with a seeded NumPy Generator.
- There are no real names, emails, or real salaries. Salary in lakhs is randomized.

**2. Do not upload real PII**
- The UI warns against uploading real PII.
- If a file must be uploaded, anonymize it first.
- Required columns: `level`, `department`, `tenure_months`, `performance_rating`, `salary_lakhs`, `promotion_readiness`.

**3. No server-side storage**
- Streamlit session memory holds the working roster.
- There is no database, object store, or upload log in this repository.

**4. No LLM API keys**
- This version does not call an LLM and does not read Anthropic, OpenAI, or other model API keys.
- `requirements.txt` does not include unused LLM SDKs.

**5. Derived fields**
- Survival features (`weibull_hazard`, `attrition_probability`, `compa_ratio`, `is_regrettable`) are computed in-session.
- Pareto and Monte Carlo results stay in memory.

**6. File limits**
- `MAX_UPLOAD_MB = 10` is enforced in `validate_csv()`.
- Missing required columns, empty files, non-numeric salary/tenure, and oversized uploads return a user-facing error.

**7. Open source transparency**
- Assumptions and equations are documented in the in-app **Assumptions & Methodology** panel.
- Simulations use a user-configurable seed via `numpy.random.default_rng(seed)`.
- Code is MIT licensed.

**8. What this app does not do**
- No tracking cookies
- No external analytics
- No email collection
- No employee rows sent to an LLM

Run locally (`streamlit run app.py`) if you need the process behind a VPN. The public Streamlit demo, when enabled, uses synthetic data only. Streamlit Cloud public visibility is toggled in the owner's Streamlit Cloud settings.

Live demo URL: https://sanoojcools-workforce-scenario-engine-app-2lrssf.streamlit.app

Report security issues: open a GitHub issue and do not include real employee data.
