# Privacy and security

**The demo uses a made-up company.** No real names, IDs or pay.

**Uploads.** A file you upload is read in memory for your session. This app does not save it to a database, file or log. Only six columns are kept: level, department, tenure, rating, pay and promotion readiness. Every other column, including names, IDs, gender and age, is dropped as soon as the file is read. The public demo runs on Streamlit's servers, so for real staff data run the app on your own machine.

**Limits.** 10 MB and 20,000 rows. Files with missing columns, unknown labels, non-numbers or zero pay are refused with a reason.

**People.** Results are shown for groups of 10 or more. No individual is named or scored on screen, in a download or in the board brief. Do not use this tool to decide anything about one person.

**AI.** Off by default. When the owner turns it on, only the totals shown on screen and the visitor's typed question go to Claude or Kimi. No rows, departments or uploaded text are sent. Keys live in Streamlit secrets, never in the code, and are never shown in an error.

**Tracking.** The app adds no analytics. Streamlit's own usage statistics are turned off in the settings file.

**Reporting a problem.** Open a GitHub issue. Never attach real employee data.
