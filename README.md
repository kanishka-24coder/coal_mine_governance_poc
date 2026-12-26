# Coal Mine Governance Platform

A Python & Streamlit platform for coal mine statutory compliance monitoring, ML-powered risk intelligence, inspections, corrective action tracking, role-based access control, and executive reporting.

## Features

- **Role-Based Authentication & Audit Trail:** Sign in as `Admin`, `Inspector`, or `Viewer` using salted PBKDF2-HMAC-SHA256 password hashing. Every data edit, login, user update, and model retrain is logged to SQLite.
- **SQLite Persistence:** Automatically creates `data/governance.db` on first launch and seeds it from `data/mines.csv` and `data/corrective_actions.csv`. Supports full CRUD (add, inline edit, delete) for compliance records and corrective actions.
- **Interactive Dashboard & Alerts:** Global filters (mine, compliance type, status), KPI cards, Plotly charts (compliance distribution, violations by type, rule vs. ML risk comparison), and automated overdue escalation alerts linked to open corrective actions.
- **ML Risk Intelligence (`scikit-learn`):**
  - `RandomForestClassifier` predicting risk level (`Low` / `Medium` / `High`) with class probabilities.
  - `RandomForestRegressor` predicting a continuous `0–100` risk score.
  - Side-by-side comparison against the transparent baseline rule-based formula.
  - Feature importance chart, holdout confusion matrix, accuracy / macro F1 / MAE / R² metrics.
  - Interactive **What-If Risk Simulator** and Admin-only **Model Retraining** panel.
- **Reports & Exports:** One-click downloads for filtered CSV tables, a Markdown summary (`.md`), and a standalone print-to-PDF-friendly HTML executive report (`.html`).

## Demo Accounts

| Role | Username | Password | Permissions |
| --- | --- | --- | --- |
| **Admin** | `admin` | `admin123` | Full access, delete records, manage users, retrain ML model, view audit log |
| **Inspector** | `inspector` | `inspect123` | Add/edit compliance records & corrective actions, simulate ML risk, export reports |
| **Viewer** | `viewer` | `viewer123` | Read-only dashboard, ML insights & simulator, report downloads |

> **Security Note:** Change default demo passwords from the **Admin & Audit Log** tab before any real-world deployment.

## ML Methodology Disclosure

Because real historical labeled mine incident logs are not bundled in the sample CSV files, the RandomForest models are trained on a **synthetic, domain-informed historical dataset** (1,200 simulated mine-period snapshots). Replace `generate_synthetic_dataset()` in `ml_model.py` with historical inspection and incident logs to train on production data.

## Project Structure

```text
coal_mine_governance_poc/
├── app.py                   # Main Streamlit application
├── db.py                    # SQLite schema, auth (PBKDF2), CRUD, audit log
├── ml_model.py              # RandomForest training, evaluation, prediction helpers
├── reports.py               # HTML (printable) and Markdown report generators
├── data/
│   ├── mines.csv            # Initial compliance seed dataset
│   └── corrective_actions.csv
├── models/
│   ├── risk_model.joblib    # Persisted trained ML pipeline
│   └── model_metrics.json   # Holdout evaluation metrics & feature importances
├── .streamlit/
│   └── config.toml          # Theme & server configuration
├── .gitignore
├── requirements.txt
└── README.md
```

## Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the app
streamlit run app.py
```

The SQLite database and ML model artifact are automatically created on first launch if missing.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (already hosted at [kanishka-24coder/coal_mine_governance_poc](https://github.com/kanishka-24coder/coal_mine_governance_poc)).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app** → select repository `kanishka-24coder/coal_mine_governance_poc`, branch `main`, and main file path `app.py`.
4. Click **Deploy!**

## Tech Stack

- **UI & Charts:** Streamlit, Plotly
- **Data & Storage:** Pandas, SQLite
- **Machine Learning:** scikit-learn, NumPy, Joblib
