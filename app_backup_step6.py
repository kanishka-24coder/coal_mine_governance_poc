
import streamlit as st
import pandas as pd

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Coal Mine Governance POC",
    page_icon="⛏️",
    layout="wide"
)

# -----------------------------
# Load data
# -----------------------------
DATA_FILE = "data/mines.csv"
df = pd.read_csv(DATA_FILE)

# -----------------------------
# Risk calculation
# -----------------------------
def calculate_risk(group):

    violations = group["violations"].sum()
    overdue = (group["status"] == "Overdue").sum()
    due_soon = (group["status"] == "Due Soon").sum()

    # Transparent risk formula
    score = (
        violations * 10
        + overdue * 20
        + due_soon * 5
    )

    # Limit score to 100
    score = min(score, 100)

    if score >= 60:
        risk = "High"
    elif score >= 30:
        risk = "Medium"
    else:
        risk = "Low"

    return pd.Series({
        "Violations": violations,
        "Overdue": overdue,
        "Due Soon": due_soon,
        "Risk Score": score,
        "Risk Level": risk
    })


# Calculate risk for every mine
risk_df = (
    df.groupby("mine_name")
    .apply(calculate_risk, include_groups=False)
    .reset_index()
)

# -----------------------------
# Title
# -----------------------------
st.title("⛏️ Coal Mine Governance POC")

st.write(
    "AI-enabled platform for statutory compliance, "
    "risk monitoring, inspections and corrective actions."
)

st.divider()

# -----------------------------
# Compliance metrics
# -----------------------------
total_mines = df["mine_name"].nunique()
total_records = len(df)

compliant = len(df[df["status"] == "Compliant"])
due_soon = len(df[df["status"] == "Due Soon"])
overdue = len(df[df["status"] == "Overdue"])

st.subheader("📊 Compliance Dashboard")

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Total Mines", total_mines)
col2.metric("Compliance Records", total_records)
col3.metric("✅ Compliant", compliant)
col4.metric("⚠️ Due Soon", due_soon)
col5.metric("🔴 Overdue", overdue)

st.divider()

# -----------------------------
# Risk overview
# -----------------------------
st.subheader("🤖 AI-Based Mine Risk Assessment")

high_risk = len(risk_df[risk_df["Risk Level"] == "High"])
medium_risk = len(risk_df[risk_df["Risk Level"] == "Medium"])
low_risk = len(risk_df[risk_df["Risk Level"] == "Low"])

r1, r2, r3 = st.columns(3)

r1.metric("🔴 High Risk Mines", high_risk)
r2.metric("🟠 Medium Risk Mines", medium_risk)
r3.metric("🟢 Low Risk Mines", low_risk)

# -----------------------------
# Risk table
# -----------------------------
st.subheader("🚨 Mine Risk Register")

st.dataframe(
    risk_df,
    width="stretch",
    hide_index=True
)

# -----------------------------
# Risk chart
# -----------------------------
st.subheader("📈 Risk Score by Mine")

chart_data = risk_df.set_index("mine_name")["Risk Score"]

st.bar_chart(chart_data)

st.divider()

# -----------------------------
# Compliance status
# -----------------------------
st.subheader("📋 Compliance Records")

st.dataframe(
    df,
    width="stretch",
    hide_index=True
)# ---------------------------------------------------------
# Automated Compliance Alerts
# ---------------------------------------------------------

st.markdown("---")
st.header("🚨 Automated Compliance Alerts")

# Find overdue records
overdue_df = df[df["status"].astype(str).str.lower() == "overdue"]

if len(overdue_df) == 0:
    st.success("✅ No overdue compliance items detected.")
else:
    st.error(f"🚨 {len(overdue_df)} overdue compliance item(s) require attention.")

    for _, row in overdue_df.iterrows():

        mine = row["mine_name"]
        compliance_type = row["compliance_type"]

        st.warning(
            f"⚠️ **{mine}** — {compliance_type} compliance is OVERDUE."
        )

        st.write(
            "**Recommended Action:** Immediate review and corrective action required."
        )

        st.write(
            f"**Escalation:** Mine Manager → Area/Regional Office → Corporate Governance"
        )

        st.divider()