"""Coal Mine Governance Platform — Complete Streamlit Application.

Features:
- SQLite persistence (auto-seeded from data/*.csv on first launch)
- Role-based authentication (Admin, Inspector, Viewer) with PBKDF2 password hashing
- Interactive dashboard, Plotly analytics, and automated overdue escalation alerts
- Real scikit-learn RandomForest ML risk prediction (score + risk level + probabilities)
- What-If Risk Simulator, model evaluation metrics, and Admin-only retraining
- Full CRUD for compliance records and corrective actions
- Downloadable CSV, Markdown, and printable HTML executive reports
- User management and full timestamped audit trail
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import db
import ml_model
import reports

# =========================================================
# PAGE CONFIGURATION & INITIALIZATION
# =========================================================

st.set_page_config(
    page_title="Coal Mine Governance Platform",
    page_icon="⛏️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px 16px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
      }
      .login-card {
        max-width: 460px;
        margin: 2rem auto 0 auto;
        padding: 1.5rem 2rem;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
      }
      .role-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: #fef3c7;
        color: #92400e;
        border: 1px solid #fde68a;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def bootstrap_app() -> None:
    db.init_db()
    ml_model.load_model_bundle()


bootstrap_app()


@st.cache_resource
def get_cached_ml() -> tuple[dict, dict]:
    return ml_model.load_model_bundle()


def can_edit(user: dict) -> bool:
    return user["role"] in ("Admin", "Inspector")


def is_admin(user: dict) -> bool:
    return user["role"] == "Admin"


# =========================================================
# LOGIN SCREEN
# =========================================================

def render_login() -> None:
    col_l, col_c, col_r = st.columns([1, 1.3, 1])
    with col_c:
        st.markdown("## ⛏️ Coal Mine Governance Platform")
        st.caption(
            "Statutory compliance monitoring, ML-powered risk intelligence, "
            "inspections, corrective actions, and executive reporting."
        )
        st.divider()

        with st.form("login_form"):
            username = st.text_input("Username", placeholder="Enter username")
            password = st.text_input("Password", type="password", placeholder="Enter password")
            submitted = st.form_submit_button("Sign In", type="primary", width="stretch")

        if submitted:
            user = db.authenticate_user(username, password)
            if user is None:
                st.error("Invalid username or password.")
            else:
                st.session_state["user"] = user
                db.log_audit(user["username"], user["role"], "LOGIN", "User signed in.")
                st.rerun()

        with st.expander("Demo Accounts (click to view)"):
            st.markdown(
                """
                | Role | Username | Password | Access |
                | --- | --- | --- | --- |
                | **Admin** | `admin` | `admin123` | Full access, users, deletes, ML retrain, audit log |
                | **Inspector** | `inspector` | `inspect123` | Add/edit compliance & corrective actions, reports |
                | **Viewer** | `viewer` | `viewer123` | Read-only dashboard, ML simulator, reports |

                *Change default passwords in **Admin & Audit Log** before production use.*
                """
            )


if "user" not in st.session_state:
    render_login()
    st.stop()

current_user: dict = st.session_state["user"]

# =========================================================
# LOAD DATA & ML MODEL
# =========================================================

compliance_df = db.get_compliance_records()
actions_df = db.get_corrective_actions()
ml_bundle, ml_metrics = get_cached_ml()

# =========================================================
# SIDEBAR: PROFILE, NAVIGATION & GLOBAL FILTERS
# =========================================================

with st.sidebar:
    st.markdown("### ⛏️ Coal Mine Governance")
    st.markdown(
        f"**{current_user['full_name']}**  \n"
        f"<span class='role-badge'>{current_user['role']}</span>",
        unsafe_allow_html=True,
    )
    if st.button("Sign Out", width="stretch"):
        db.log_audit(current_user["username"], current_user["role"], "LOGOUT", "User signed out.")
        st.session_state.pop("user", None)
        st.rerun()

    st.divider()

    pages = [
        "📊 Dashboard & Alerts",
        "🤖 ML Risk Intelligence",
        "🏭 Compliance Records",
        "📋 Inspections & Actions",
        "📑 Reports & Exports",
    ]
    if is_admin(current_user):
        pages.append("🔐 Admin & Audit Log")

    active_page = st.radio("Navigation", pages, label_visibility="collapsed")

    st.divider()
    st.subheader("🔎 Global Filters")

    mine_options = ["All Mines"] + (sorted(compliance_df["mine_name"].unique().tolist()) if not compliance_df.empty else [])
    type_options = ["All Types"] + (sorted(compliance_df["compliance_type"].unique().tolist()) if not compliance_df.empty else [])
    status_options = ["All Statuses"] + list(db.COMPLIANCE_STATUSES)

    mine_filter = st.selectbox("Mine", mine_options)
    type_filter = st.selectbox("Compliance Type", type_options)
    status_filter = st.selectbox("Status", status_options)

# Apply filters
filtered_df = compliance_df.copy()
filtered_actions_df = actions_df.copy()

if not filtered_df.empty:
    if mine_filter != "All Mines":
        filtered_df = filtered_df[filtered_df["mine_name"] == mine_filter]
        filtered_actions_df = filtered_actions_df[filtered_actions_df["mine_name"] == mine_filter]
    if type_filter != "All Types":
        filtered_df = filtered_df[filtered_df["compliance_type"] == type_filter]
        filtered_actions_df = filtered_actions_df[filtered_actions_df["issue_type"] == type_filter]
    if status_filter != "All Statuses":
        filtered_df = filtered_df[filtered_df["status"] == status_filter]

risk_df = ml_model.build_mine_risk_table(filtered_df, filtered_actions_df, bundle=ml_bundle)

# =========================================================
# PAGE 1: DASHBOARD & ALERTS
# =========================================================

if active_page == "📊 Dashboard & Alerts":
    st.title("📊 Governance Dashboard & Escalation Alerts")
    st.caption(
        "Real-time statutory compliance overview, ML-assisted mine risk summary, and automated overdue alerts."
    )

    total_mines = int(filtered_df["mine_name"].nunique()) if not filtered_df.empty else 0
    total_records = len(filtered_df)
    compliant = int((filtered_df["status"] == "Compliant").sum()) if not filtered_df.empty else 0
    due_soon = int((filtered_df["status"] == "Due Soon").sum()) if not filtered_df.empty else 0
    overdue = int((filtered_df["status"] == "Overdue").sum()) if not filtered_df.empty else 0
    open_actions = int((filtered_actions_df["status"] != "Completed").sum()) if not filtered_actions_df.empty else 0

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("🏭 Mines", total_mines)
    k2.metric("📋 Records", total_records)
    k3.metric("✅ Compliant", compliant)
    k4.metric("⚠️ Due Soon", due_soon)
    k5.metric("🔴 Overdue", overdue)
    k6.metric("🛠️ Open Actions", open_actions)

    st.divider()

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Compliance Status Distribution")
        if filtered_df.empty:
            st.info("No records match the selected filters.")
        else:
            status_counts = filtered_df["status"].value_counts().reset_index()
            status_counts.columns = ["Status", "Count"]
            fig_status = px.pie(
                status_counts,
                names="Status",
                values="Count",
                hole=0.45,
                color="Status",
                color_discrete_map={
                    "Compliant": "#16a34a",
                    "Due Soon": "#f59e0b",
                    "Overdue": "#dc2626",
                },
            )
            fig_status.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=320)
            st.plotly_chart(fig_status, width="stretch")

    with c2:
        st.subheader("Violations by Mine & Compliance Type")
        if filtered_df.empty:
            st.info("No records match the selected filters.")
        else:
            viol_df = (
                filtered_df.groupby(["mine_name", "compliance_type"], as_index=False)["violations"]
                .sum()
            )
            fig_viol = px.bar(
                viol_df,
                x="mine_name",
                y="violations",
                color="compliance_type",
                barmode="group",
                labels={"mine_name": "Mine", "violations": "Violations", "compliance_type": "Type"},
                color_discrete_map={
                    "Safety": "#dc2626",
                    "Environment": "#2563eb",
                    "Labour": "#f59e0b",
                },
            )
            fig_viol.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=320)
            st.plotly_chart(fig_viol, width="stretch")

    st.subheader("ML Risk Score vs Rule-Based Score by Mine")
    if risk_df.empty:
        st.info("No risk data available for the selected filters.")
    else:
        compare_df = risk_df.melt(
            id_vars=["Mine", "ML Risk Level"],
            value_vars=["Rule Score", "ML Risk Score"],
            var_name="Scoring Method",
            value_name="Score",
        )
        fig_cmp = px.bar(
            compare_df,
            x="Mine",
            y="Score",
            color="Scoring Method",
            barmode="group",
            range_y=[0, 105],
            color_discrete_map={"Rule Score": "#64748b", "ML Risk Score": "#d97706"},
        )
        fig_cmp.add_hline(y=60, line_dash="dash", line_color="#dc2626", annotation_text="High Risk (60)")
        fig_cmp.add_hline(y=30, line_dash="dot", line_color="#f59e0b", annotation_text="Medium Risk (30)")
        fig_cmp.update_layout(margin=dict(t=15, b=10, l=10, r=10), height=340)
        st.plotly_chart(fig_cmp, width="stretch")

    st.divider()
    st.subheader("🚨 Automated Overdue Compliance Alerts")

    overdue_df = filtered_df[filtered_df["status"].astype(str).str.lower() == "overdue"] if not filtered_df.empty else pd.DataFrame()
    if overdue_df.empty:
        st.success("✅ No overdue compliance items detected for the selected filters.")
    else:
        st.error(f"🚨 {len(overdue_df)} overdue compliance item(s) require immediate escalation.")
        for _, row in overdue_df.iterrows():
            mine = row["mine_name"]
            ctype = row["compliance_type"]
            linked = actions_df[
                (actions_df["mine_name"] == mine)
                & (actions_df["issue_type"] == ctype)
                & (actions_df["status"] != "Completed")
            ]
            action_note = (
                f"{len(linked)} open corrective action(s) linked: {', '.join(linked['action_id'].tolist())}"
                if not linked.empty
                else "⚠️ No open corrective action linked yet — create one in Inspections & Actions."
            )
            with st.container(border=True):
                st.markdown(
                    f"**⚠️ {mine} — {ctype} Compliance OVERDUE**  \n"
                    f"Due Date: `{row['due_date']}` | Violations: `{row['violations']}` | "
                    f"Days Since Inspection: `{row['days_since_inspection']}`  \n"
                    f"**Linked Actions:** {action_note}  \n"
                    f"**Escalation Path:** Mine Manager → Area/Regional Office → Corporate Governance"
                )

    with st.expander("View Filtered Compliance Table"):
        st.dataframe(
            filtered_df.drop(columns=["updated_by", "updated_at"], errors="ignore"),
            width="stretch",
            hide_index=True,
        )


# =========================================================
# PAGE 2: ML RISK INTELLIGENCE
# =========================================================

elif active_page == "🤖 ML Risk Intelligence":
    st.title("🤖 ML Risk Intelligence & What-If Simulator")
    st.info(
        f"**Methodology Note:** Predictions are generated by a scikit-learn **{ml_metrics['model_type']}** "
        f"trained on {ml_metrics['n_samples']} **synthetic, domain-informed historical mine snapshots** "
        f"(because real labeled incident history is not bundled in the sample CSVs). "
        f"Rule-based baseline scores are shown side-by-side for transparency."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Classifier Accuracy", f"{ml_metrics['accuracy'] * 100:.1f}%")
    m2.metric("Macro F1-Score", f"{ml_metrics['macro_f1'] * 100:.1f}%")
    m3.metric("Regressor MAE", f"{ml_metrics['mae']:.2f} pts")
    m4.metric("Regressor R²", f"{ml_metrics['r2']:.3f}")

    st.subheader("🚨 Mine Risk Register (Rule-Based vs ML Predictions)")
    if risk_df.empty:
        st.info("No risk records match the selected filters.")
    else:
        st.dataframe(risk_df, width="stretch", hide_index=True)

    st.divider()
    col_imp, col_cm = st.columns(2)

    with col_imp:
        st.subheader("Feature Importance (RandomForest)")
        imp_df = (
            pd.DataFrame(
                list(ml_metrics["feature_importances"].items()),
                columns=["Feature", "Importance"],
            )
            .sort_values("Importance", ascending=True)
        )
        fig_imp = px.bar(
            imp_df,
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale="YlOrRd",
        )
        fig_imp.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=320, coloraxis_showscale=False)
        st.plotly_chart(fig_imp, width="stretch")

    with col_cm:
        st.subheader("Holdout Test Confusion Matrix")
        labels = ml_metrics["class_order"]
        cm = ml_metrics["confusion_matrix"]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=labels,
                y=labels,
                text=cm,
                texttemplate="%{text}",
                colorscale="Blues",
                showscale=False,
            )
        )
        fig_cm.update_layout(
            xaxis_title="Predicted Risk Level",
            yaxis_title="Actual Risk Level",
            margin=dict(t=10, b=10, l=10, r=10),
            height=320,
        )
        st.plotly_chart(fig_cm, width="stretch")

    st.divider()
    st.subheader("🧪 What-If Risk Simulator")
    st.caption("Adjust operational indicators below to simulate how the ML model scores a mine scenario.")

    s1, s2, s3 = st.columns(3)
    with s1:
        sim_violations = st.slider("Total Violations", 0, 15, 3)
        sim_overdue = st.slider("Overdue Compliance Items", 0, 6, 1)
    with s2:
        sim_due_soon = st.slider("Due Soon Items", 0, 6, 1)
        sim_open_high = st.slider("Open High-Priority Actions", 0, 6, 1)
    with s3:
        sim_days = st.slider("Days Since Last Inspection", 1, 120, 45)
        sim_incidents = st.slider("Past Safety Incidents", 0, 8, 1)

    sim_pred = ml_model.predict_single(
        violations=sim_violations,
        overdue_count=sim_overdue,
        due_soon_count=sim_due_soon,
        open_high_actions=sim_open_high,
        days_since_inspection=sim_days,
        past_incidents=sim_incidents,
        bundle=ml_bundle,
    )

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("ML Risk Score", f"{sim_pred['ml_score']:.1f} / 100")
    p2.metric("ML Risk Level", sim_pred["ml_level"])
    p3.metric("Model Confidence", f"{sim_pred['confidence']:.1f}%")
    p4.metric("Baseline Rule Score", f"{sim_pred['rule_score']} ({sim_pred['rule_level']})")

    prob_df = pd.DataFrame(
        [{"Risk Level": k, "Probability (%)": v} for k, v in sim_pred["probabilities"].items()]
    )
    fig_prob = px.bar(
        prob_df,
        x="Risk Level",
        y="Probability (%)",
        color="Risk Level",
        range_y=[0, 100],
        color_discrete_map={"Low": "#16a34a", "Medium": "#f59e0b", "High": "#dc2626"},
    )
    fig_prob.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=240, showlegend=False)
    st.plotly_chart(fig_prob, width="stretch")

    st.divider()
    st.caption(
        f"Last trained: `{ml_metrics['trained_at']}` | "
        f"Train/Test split: `{ml_metrics['train_size']}` / `{ml_metrics['test_size']}` | "
        f"Random seed: `{ml_metrics['random_state']}`"
    )

    if is_admin(current_user):
        with st.expander("Admin: Retrain ML Model"):
            with st.form("retrain_form"):
                rc1, rc2 = st.columns(2)
                n_samples = rc1.number_input("Synthetic Training Samples", min_value=300, max_value=5000, value=1200, step=100)
                seed = rc2.number_input("Random Seed", min_value=1, max_value=9999, value=42, step=1)
                retrain_btn = st.form_submit_button("Retrain RandomForest Models", type="primary")
            if retrain_btn:
                with st.spinner("Training models and updating evaluation metrics..."):
                    new_metrics = ml_model.train_and_save_model(n_samples=int(n_samples), random_state=int(seed))
                    get_cached_ml.clear()
                    db.log_audit(
                        current_user["username"],
                        current_user["role"],
                        "RETRAIN_ML",
                        f"Retrained model ({n_samples} samples, seed={seed}, acc={new_metrics['accuracy']:.4f}).",
                    )
                st.success(f"Model retrained! New Accuracy: {new_metrics['accuracy']*100:.1f}%, MAE: {new_metrics['mae']:.2f}")
                st.rerun()


# =========================================================
# PAGE 3: COMPLIANCE RECORDS (CRUD)
# =========================================================

elif active_page == "🏭 Compliance Records":
    st.title("🏭 Compliance Records Management")
    st.caption("Backed by SQLite (`data/governance.db`). Inspectors and Admins can add or edit records.")

    if can_edit(current_user):
        with st.expander("➕ Add New Compliance Record", expanded=False):
            with st.form("add_compliance_form", clear_on_submit=True):
                c1, c2, c3 = st.columns(3)
                with c1:
                    new_mine = st.text_input("Mine Name", placeholder="e.g. Mine E")
                    new_type = st.selectbox("Compliance Type", db.COMPLIANCE_TYPES)
                    new_due = st.date_input("Due Date", value=date.today())
                with c2:
                    new_status = st.selectbox("Status", db.COMPLIANCE_STATUSES)
                    new_violations = st.number_input("Violations", min_value=0, value=0, step=1)
                    new_action_state = st.selectbox("Corrective Action State", ["Completed", "In Progress", "Pending"])
                with c3:
                    new_days = st.number_input("Days Since Inspection", min_value=0, value=15, step=1)
                    new_incidents = st.number_input("Past Incidents", min_value=0, value=0, step=1)
                add_btn = st.form_submit_button("Add Compliance Record", type="primary", width="stretch")

            if add_btn:
                if not new_mine.strip():
                    st.error("Mine name is required.")
                else:
                    rec_id = db.add_compliance_record(
                        mine_name=new_mine,
                        compliance_type=new_type,
                        due_date=str(new_due),
                        status=new_status,
                        violations=int(new_violations),
                        corrective_action=new_action_state,
                        days_since_inspection=int(new_days),
                        past_incidents=int(new_incidents),
                        actor=current_user,
                    )
                    st.success(f"✅ Added compliance record #{rec_id} for {new_mine.strip()}.")
                    st.rerun()
    else:
        st.info("Viewer role is read-only. Sign in as **Inspector** or **Admin** to edit records.")

    st.subheader("Compliance Records Table")
    if filtered_df.empty:
        st.warning("No compliance records match the selected filters.")
    elif can_edit(current_user):
        edit_df = filtered_df.copy()
        edit_df["due_date"] = pd.to_datetime(edit_df["due_date"])
        edited_comp = st.data_editor(
            edit_df,
            key="compliance_editor",
            width="stretch",
            hide_index=True,
            disabled=["id", "updated_by", "updated_at"],
            column_config={
                "compliance_type": st.column_config.SelectboxColumn("Type", options=list(db.COMPLIANCE_TYPES), required=True),
                "status": st.column_config.SelectboxColumn("Status", options=list(db.COMPLIANCE_STATUSES), required=True),
                "due_date": st.column_config.DateColumn("Due Date", required=True),
                "violations": st.column_config.NumberColumn("Violations", min_value=0, step=1),
                "days_since_inspection": st.column_config.NumberColumn("Days Since Insp.", min_value=0, step=1),
                "past_incidents": st.column_config.NumberColumn("Past Incidents", min_value=0, step=1),
            },
        )
        if st.button("💾 Save Compliance Edits", type="primary"):
            count = db.bulk_update_compliance_records(edited_comp, current_user)
            st.success(f"✅ Saved {count} compliance record(s) to SQLite.")
            st.rerun()
    else:
        st.dataframe(filtered_df, width="stretch", hide_index=True)

    if is_admin(current_user) and not filtered_df.empty:
        st.divider()
        with st.expander("🗑️ Admin: Delete a Compliance Record"):
            del_id = st.selectbox(
                "Select Record ID to delete",
                filtered_df["id"].tolist(),
                format_func=lambda rid: (
                    f"#{rid} — {filtered_df.loc[filtered_df['id'] == rid, 'mine_name'].values[0]} "
                    f"({filtered_df.loc[filtered_df['id'] == rid, 'compliance_type'].values[0]})"
                ),
            )
            if st.button("Delete Selected Record", type="secondary"):
                if db.delete_compliance_record(int(del_id), current_user):
                    st.success(f"Deleted compliance record #{del_id}.")
                    st.rerun()


# =========================================================
# PAGE 4: INSPECTIONS & CORRECTIVE ACTIONS
# =========================================================

elif active_page == "📋 Inspections & Actions":
    st.title("📋 Inspections & Corrective Action Register")
    st.caption("Log field observations, assign responsible officers, and track corrective actions to closure.")

    if can_edit(current_user):
        with st.expander("➕ Log New Corrective Action", expanded=True):
            mine_choices = sorted(compliance_df["mine_name"].unique().tolist()) if not compliance_df.empty else ["Mine A"]
            with st.form("corrective_action_form", clear_on_submit=True):
                c1, c2 = st.columns(2)
                with c1:
                    sel_mine = st.selectbox("Select Mine", mine_choices)
                    issue_type = st.selectbox("Issue / Compliance Type", db.COMPLIANCE_TYPES)
                    officer = st.text_input("Responsible Officer", placeholder="e.g. Mine Safety Officer")
                with c2:
                    priority = st.selectbox("Priority", db.ACTION_PRIORITIES)
                    due_date = st.date_input("Due Date", value=date.today())
                    action_status = st.selectbox("Action Status", db.ACTION_STATUSES)
                observation = st.text_area(
                    "Field Observation / Violation",
                    placeholder="Describe the issue observed during inspection...",
                )
                submitted = st.form_submit_button("Create Corrective Action", type="primary", width="stretch")

            if submitted:
                if not officer.strip() or not observation.strip():
                    st.error("Please enter both the responsible officer and observation.")
                else:
                    new_id = db.add_corrective_action(
                        mine_name=sel_mine,
                        issue_type=issue_type,
                        priority=priority,
                        officer=officer,
                        due_date=str(due_date),
                        status=action_status,
                        observation=observation,
                        actor=current_user,
                    )
                    st.success(f"✅ Created corrective action `{new_id}`.")
                    st.rerun()
    else:
        st.info("Viewer role is read-only. Sign in as **Inspector** or **Admin** to log or edit corrective actions.")

    st.subheader("📝 Corrective Action Register")
    if filtered_actions_df.empty:
        st.info("No corrective actions match the selected filters.")
    elif can_edit(current_user):
        action_edit_df = filtered_actions_df.copy()
        action_edit_df["due_date"] = pd.to_datetime(action_edit_df["due_date"])
        edited_actions = st.data_editor(
            action_edit_df,
            key="corrective_action_editor",
            width="stretch",
            hide_index=True,
            disabled=["action_id", "mine_name", "issue_type", "observation", "created_by", "updated_at"],
            column_config={
                "priority": st.column_config.SelectboxColumn("Priority", options=list(db.ACTION_PRIORITIES), required=True),
                "status": st.column_config.SelectboxColumn("Status", options=list(db.ACTION_STATUSES), required=True),
                "due_date": st.column_config.DateColumn("Due Date", required=True),
            },
        )
        if st.button("💾 Save Action Changes", type="primary"):
            count = db.bulk_update_corrective_actions(edited_actions, current_user)
            st.success(f"✅ Saved {count} corrective action(s) to SQLite.")
            st.rerun()
    else:
        st.dataframe(filtered_actions_df, width="stretch", hide_index=True)

    if is_admin(current_user) and not filtered_actions_df.empty:
        st.divider()
        with st.expander("🗑️ Admin: Delete a Corrective Action"):
            del_action_id = st.selectbox("Select Action ID to delete", filtered_actions_df["action_id"].tolist())
            if st.button("Delete Selected Action", type="secondary"):
                if db.delete_corrective_action(del_action_id, current_user):
                    st.success(f"Deleted corrective action {del_action_id}.")
                    st.rerun()


# =========================================================
# PAGE 5: REPORTS & EXPORTS
# =========================================================

elif active_page == "📑 Reports & Exports":
    st.title("📑 Executive Reports & Data Exports")
    st.caption("Download filtered datasets as CSV or generate standalone executive reports (printable HTML / Markdown).")

    r1, r2, r3 = st.columns(3)
    with r1:
        st.download_button(
            "⬇️ Compliance Records (CSV)",
            data=filtered_df.to_csv(index=False).encode("utf-8"),
            file_name="compliance_records.csv",
            mime="text/csv",
            width="stretch",
        )
    with r2:
        st.download_button(
            "⬇️ Mine Risk Register (CSV)",
            data=risk_df.to_csv(index=False).encode("utf-8"),
            file_name="mine_risk_register.csv",
            mime="text/csv",
            width="stretch",
        )
    with r3:
        st.download_button(
            "⬇️ Corrective Actions (CSV)",
            data=filtered_actions_df.to_csv(index=False).encode("utf-8"),
            file_name="corrective_actions.csv",
            mime="text/csv",
            width="stretch",
        )

    st.divider()
    st.subheader("Executive Compliance Reports")

    html_report = reports.generate_html_report(
        compliance_df=filtered_df,
        risk_df=risk_df,
        actions_df=filtered_actions_df,
        metrics=ml_metrics,
        generated_by=f"{current_user['full_name']} ({current_user['role']})",
    )
    md_report = reports.generate_markdown_report(
        compliance_df=filtered_df,
        risk_df=risk_df,
        actions_df=filtered_actions_df,
        metrics=ml_metrics,
        generated_by=f"{current_user['full_name']} ({current_user['role']})",
    )

    e1, e2 = st.columns(2)
    with e1:
        st.download_button(
            "📄 Download Printable HTML Report (Save as PDF)",
            data=html_report.encode("utf-8"),
            file_name="coal_mine_governance_report.html",
            mime="text/html",
            type="primary",
            width="stretch",
        )
    with e2:
        st.download_button(
            "📝 Download Markdown Report (.md)",
            data=md_report.encode("utf-8"),
            file_name="coal_mine_governance_report.md",
            mime="text/markdown",
            width="stretch",
        )

    with st.expander("Preview Markdown Report"):
        st.markdown(md_report)


# =========================================================
# PAGE 6: ADMIN & AUDIT LOG
# =========================================================

elif active_page == "🔐 Admin & Audit Log":
    if not is_admin(current_user):
        st.error("Access denied. Administrator role required.")
        st.stop()

    st.title("🔐 Administration, Users & Audit Log")

    tab_users, tab_audit = st.tabs(["👥 User Management", "📜 Audit Log"])

    with tab_users:
        users_df = db.list_users()
        st.dataframe(users_df, width="stretch", hide_index=True)

        st.subheader("Add New User")
        with st.form("create_user_form", clear_on_submit=True):
            u1, u2 = st.columns(2)
            with u1:
                new_u = st.text_input("Username")
                new_full = st.text_input("Full Name")
            with u2:
                new_role = st.selectbox("Role", db.ROLES)
                new_pw = st.text_input("Password (min 6 chars)", type="password")
            u_submit = st.form_submit_button("Create User", type="primary")
        if u_submit:
            ok, msg = db.create_user(new_u, new_pw, new_role, new_full, current_user)
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

        st.divider()
        st.subheader("Update Role / Reset Password")
        usernames = users_df["username"].tolist()
        sel_user = st.selectbox("Select User", usernames)
        c_role, c_pw = st.columns(2)
        with c_role:
            target_role = st.selectbox("New Role", db.ROLES, key="target_role")
            if st.button("Update Role"):
                ok, msg = db.update_user_role(sel_user, target_role, current_user)
                st.success(msg) if ok else st.error(msg)
                st.rerun()
        with c_pw:
            target_pw = st.text_input("New Password (min 6 chars)", type="password", key="target_pw")
            if st.button("Reset Password"):
                ok, msg = db.reset_user_password(sel_user, target_pw, current_user)
                st.success(msg) if ok else st.error(msg)

    with tab_audit:
        audit_df = db.get_audit_log(limit=300)
        st.dataframe(audit_df, width="stretch", hide_index=True)
        st.download_button(
            "⬇️ Export Audit Log (CSV)",
            data=audit_df.to_csv(index=False).encode("utf-8"),
            file_name="governance_audit_log.csv",
            mime="text/csv",
        )
