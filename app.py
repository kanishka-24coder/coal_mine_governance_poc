import streamlit as st
import pandas as pd


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Coal Mine Governance POC",
    page_icon="⛏️",
    layout="wide"
)


# =========================================================
# FILE PATHS
# =========================================================

DATA_FILE = "data/mines.csv"
ACTION_FILE = "data/corrective_actions.csv"


# =========================================================
# LOAD MAIN MINE DATA
# =========================================================

df = pd.read_csv(DATA_FILE)


# =========================================================
# SIDEBAR FILTERS
# =========================================================

st.sidebar.header("🔎 Filters")

mine_filter = st.sidebar.selectbox(
    "Select Mine",
    ["All Mines"] + sorted(df["mine_name"].unique())
)

compliance_filter = st.sidebar.selectbox(
    "Compliance Type",
    ["All Types"] + sorted(df["compliance_type"].unique())
)

status_filter = st.sidebar.selectbox(
    "Compliance Status",
    ["All Statuses"] + sorted(df["status"].unique())
)


# =========================================================
# APPLY FILTERS
# =========================================================

filtered_df = df.copy()

if mine_filter != "All Mines":
    filtered_df = filtered_df[
        filtered_df["mine_name"] == mine_filter
    ]

if compliance_filter != "All Types":
    filtered_df = filtered_df[
        filtered_df["compliance_type"] == compliance_filter
    ]

if status_filter != "All Statuses":
    filtered_df = filtered_df[
        filtered_df["status"] == status_filter
    ]


# =========================================================
# TITLE
# =========================================================

st.title("⛏️ Coal Mine Governance POC")

st.write(
    "AI-enabled platform for statutory compliance, "
    "risk monitoring, inspections and corrective actions."
)

st.divider()


# =========================================================
# FILTERED COMPLIANCE RECORDS
# =========================================================

st.subheader("🔎 Filtered Compliance Records")

if len(filtered_df) == 0:

    st.warning("No compliance records match the selected filters.")

else:

    st.dataframe(
        filtered_df,
        width="stretch",
        hide_index=True
    )


# =========================================================
# COMPLIANCE DASHBOARD
# =========================================================

st.divider()

st.subheader("📊 Compliance Dashboard")


total_mines = filtered_df["mine_name"].nunique()

total_records = len(filtered_df)

compliant = len(
    filtered_df[filtered_df["status"] == "Compliant"]
)

due_soon = len(
    filtered_df[filtered_df["status"] == "Due Soon"]
)

overdue = len(
    filtered_df[filtered_df["status"] == "Overdue"]
)


col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric(
        "🏭 Total Mines",
        total_mines
    )

with col2:
    st.metric(
        "📋 Compliance Records",
        total_records
    )

with col3:
    st.metric(
        "✅ Compliant",
        compliant
    )

with col4:
    st.metric(
        "⚠️ Due Soon",
        due_soon
    )

with col5:
    st.metric(
        "🔴 Overdue",
        overdue
    )


# =========================================================
# COMPLIANCE STATUS CHART
# =========================================================

st.subheader("📈 Compliance Status Overview")

status_counts = (
    filtered_df["status"]
    .value_counts()
)

st.bar_chart(status_counts)


# =========================================================
# AI-BASED RISK CALCULATION
# =========================================================

def calculate_risk(group):

    violations = group["violations"].sum()

    overdue_count = (
        group["status"] == "Overdue"
    ).sum()

    due_soon_count = (
        group["status"] == "Due Soon"
    ).sum()

    # Transparent risk formula
    score = (
        violations * 10
        + overdue_count * 20
        + due_soon_count * 5
    )

    # Maximum score = 100
    score = min(score, 100)

    if score >= 60:
        risk = "High"

    elif score >= 30:
        risk = "Medium"

    else:
        risk = "Low"

    return pd.Series({
        "Violations": violations,
        "Overdue": overdue_count,
        "Due Soon": due_soon_count,
        "Risk Score": score,
        "Risk Level": risk
    })


# =========================================================
# CALCULATE RISK
# =========================================================

if len(filtered_df) > 0:

    risk_df = (
        filtered_df
        .groupby("mine_name")
        .apply(
            calculate_risk,
            include_groups=False
        )
        .reset_index()

    )

else:

    risk_df = pd.DataFrame(
        columns=[
            "mine_name",
            "Violations",
            "Overdue",
            "Due Soon",
            "Risk Score",
            "Risk Level"
        ]
    )


# =========================================================
# RISK OVERVIEW
# =========================================================

st.divider()

st.subheader("🤖 AI-Based Mine Risk Assessment")


high_risk = len(
    risk_df[risk_df["Risk Level"] == "High"]
)

medium_risk = len(
    risk_df[risk_df["Risk Level"] == "Medium"]
)

low_risk = len(
    risk_df[risk_df["Risk Level"] == "Low"]
)


r1, r2, r3 = st.columns(3)

with r1:
    st.metric(
        "🔴 High Risk Mines",
        high_risk
    )

with r2:
    st.metric(
        "🟠 Medium Risk Mines",
        medium_risk
    )

with r3:
    st.metric(
        "🟢 Low Risk Mines",
        low_risk
    )


# =========================================================
# RISK REGISTER
# =========================================================

st.subheader("🚨 Mine Risk Register")

if len(risk_df) > 0:

    st.dataframe(
        risk_df,
        width="stretch",
        hide_index=True
    )

else:

    st.info("No risk data available for the selected filters.")


# =========================================================
# RISK SCORE CHART
# =========================================================

st.subheader("📈 Risk Score by Mine")

if len(risk_df) > 0:

    chart_data = (
        risk_df
        .set_index("mine_name")["Risk Score"]
    )

    st.bar_chart(chart_data)

else:

    st.info("No risk chart available.")


# =========================================================
# AUTOMATED COMPLIANCE ALERTS
# =========================================================

st.divider()

st.header("🚨 Automated Compliance Alerts")


overdue_df = filtered_df[
    filtered_df["status"]
    .astype(str)
    .str.lower()
    == "overdue"
]


if len(overdue_df) == 0:

    st.success(
        "✅ No overdue compliance items detected "
        "for the selected filters."
    )

else:

    st.error(
        f"🚨 {len(overdue_df)} overdue compliance "
        f"item(s) require attention."
    )

    for _, row in overdue_df.iterrows():

        mine = row["mine_name"]

        compliance_type = row[
            "compliance_type"
        ]

        st.warning(
            f"⚠️ **{mine}** — "
            f"{compliance_type} compliance is OVERDUE."
        )

        st.write(
            "**Recommended Action:** "
            "Immediate review and corrective action required."
        )

        st.write(
            "**Escalation:** "
            "Mine Manager → Area/Regional Office → "
            "Corporate Governance"
        )

        st.divider()


# =========================================================
# INSPECTION & CORRECTIVE ACTION
# =========================================================

st.header("📋 Inspection & Corrective Action")

st.write(
    "Record a field observation, assign responsibility, "
    "and track corrective action."
)


with st.form("corrective_action_form"):

    col1, col2 = st.columns(2)

    # -----------------------------------------------------
    # LEFT COLUMN
    # -----------------------------------------------------

    with col1:

        selected_mine = st.selectbox(
            "Select Mine",
            sorted(df["mine_name"].unique())
        )

        issue_type = st.selectbox(
            "Issue / Compliance Type",
            sorted(df["compliance_type"].unique())
        )

        officer = st.text_input(
            "Responsible Officer",
            placeholder="e.g. Mine Safety Officer"
        )

    # -----------------------------------------------------
    # RIGHT COLUMN
    # -----------------------------------------------------

    with col2:

        priority = st.selectbox(
            "Priority",
            ["High", "Medium", "Low"]
        )

        due_date = st.date_input(
            "Corrective Action Due Date"
        )

        action_status = st.selectbox(
            "Action Status",
            ["Open", "In Progress", "Completed"]
        )

    # -----------------------------------------------------
    # OBSERVATION
    # -----------------------------------------------------

    observation = st.text_area(
        "Field Observation / Violation",
        placeholder=(
            "Describe the issue observed during inspection..."
        )
    )

    submitted = st.form_submit_button(
        "➕ Create Corrective Action",
        width="stretch"
    )


    # =====================================================
    # SAVE NEW CORRECTIVE ACTION
    # =====================================================

    if submitted:

        if (
            officer.strip() == ""
            or observation.strip() == ""
        ):

            st.error(
                "Please enter the responsible officer "
                "and observation."
            )

        else:

            # Load existing actions
            action_data = pd.read_csv(
                ACTION_FILE
            )

            # Create new ID
            new_id = (
                f"CA-{len(action_data) + 1:03d}"
            )

            # Create new record
            new_action = pd.DataFrame([{

                "action_id": new_id,

                "mine_name": selected_mine,

                "issue_type": issue_type,

                "priority": priority,

                "officer": officer,

                "due_date": str(due_date),

                "status": action_status,

                "observation": observation

            }])

            # Add new record
            action_data = pd.concat(
                [
                    action_data,
                    new_action
                ],
                ignore_index=True
            )

            # Save to CSV
            action_data.to_csv(
                ACTION_FILE,
                index=False
            )

            st.success(
                f"✅ Corrective action {new_id} "
                "created successfully."
            )

            st.rerun()


# =========================================================
# CORRECTIVE ACTION REGISTER
# =========================================================

st.divider()

st.subheader(
    "📝 Corrective Action Register"
)


# ---------------------------------------------------------
# Load corrective actions
# ---------------------------------------------------------

action_data = pd.read_csv(
    ACTION_FILE
)


# ---------------------------------------------------------
# Convert date column
# ---------------------------------------------------------

action_data["due_date"] = pd.to_datetime(
    action_data["due_date"]
)


# =========================================================
# EDITABLE CORRECTIVE ACTION TABLE
# =========================================================

edited_actions = st.data_editor(

    action_data,

    key="corrective_action_editor",

    width="stretch",

    hide_index=True,

    column_config={

        "priority": st.column_config.SelectboxColumn(
            "Priority",
            options=[
                "High",
                "Medium",
                "Low"
            ],
            required=True
        ),

        "status": st.column_config.SelectboxColumn(
            "Status",
            options=[
                "Open",
                "In Progress",
                "Completed"
            ],
            required=True
        ),

        "due_date": st.column_config.DateColumn(
            "Due Date"
        )
    },

    disabled=[

        "action_id",

        "mine_name",

        "issue_type",

        "officer",

        "observation"

    ]
)


# =========================================================
# SAVE CORRECTIVE ACTION CHANGES
# =========================================================

if st.button(
    "💾 Save Changes",
    type="primary"
):

    save_actions = edited_actions.copy()

    # Convert date to CSV format
    save_actions["due_date"] = (
        pd.to_datetime(
            save_actions["due_date"]
        )
        .dt.strftime("%Y-%m-%d")
    )

    # Save changes
    save_actions.to_csv(
        ACTION_FILE,
        index=False
    )

    st.success(
        "✅ Corrective actions saved successfully."
    )

    st.rerun()