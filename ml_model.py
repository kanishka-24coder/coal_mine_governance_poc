"""Machine learning risk prediction model for Coal Mine Governance.

Trains a scikit-learn RandomForestClassifier (risk level + probabilities) and
RandomForestRegressor (0-100 risk score) on a synthetic, domain-informed
historical dataset because real labeled incident logs are not bundled with the
seed CSV files.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "risk_model.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"

FEATURE_COLUMNS = [
    "violations",
    "overdue_count",
    "due_soon_count",
    "open_high_actions",
    "days_since_inspection",
    "past_incidents",
]

FEATURE_LABELS = {
    "violations": "Total Violations",
    "overdue_count": "Overdue Compliance Items",
    "due_soon_count": "Due Soon Items",
    "open_high_actions": "Open High-Priority Actions",
    "days_since_inspection": "Days Since Last Inspection",
    "past_incidents": "Past Safety Incidents",
}

CLASS_ORDER = ["Low", "Medium", "High"]


def calculate_rule_score(
    violations: int,
    overdue_count: int,
    due_soon_count: int,
) -> tuple[int, str]:
    """Transparent baseline formula retained for side-by-side comparison."""
    score = min(int(violations) * 10 + int(overdue_count) * 20 + int(due_soon_count) * 5, 100)
    if score >= 60:
        level = "High"
    elif score >= 30:
        level = "Medium"
    else:
        level = "Low"
    return score, level


def generate_synthetic_dataset(n_samples: int = 1200, random_state: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic historical dataset of mine risk snapshots."""
    rng = np.random.default_rng(random_state)

    # Mix low-, medium-, and high-risk operational regimes so classes are well represented
    regimes = rng.choice(["low", "medium", "high"], size=n_samples, p=[0.35, 0.35, 0.30])

    violations = np.zeros(n_samples, dtype=int)
    overdue_count = np.zeros(n_samples, dtype=int)
    due_soon_count = np.zeros(n_samples, dtype=int)
    open_high_actions = np.zeros(n_samples, dtype=int)
    days_since_inspection = np.zeros(n_samples, dtype=int)
    past_incidents = np.zeros(n_samples, dtype=int)

    for idx, regime in enumerate(regimes):
        if regime == "low":
            violations[idx] = rng.poisson(0.7)
            overdue_count[idx] = rng.choice([0, 1], p=[0.90, 0.10])
            due_soon_count[idx] = rng.poisson(0.7)
            open_high_actions[idx] = rng.choice([0, 1], p=[0.92, 0.08])
            days_since_inspection[idx] = int(rng.integers(5, 38))
            past_incidents[idx] = rng.choice([0, 1], p=[0.88, 0.12])
        elif regime == "medium":
            violations[idx] = int(rng.integers(1, 5))
            overdue_count[idx] = rng.choice([0, 1, 2], p=[0.40, 0.48, 0.12])
            due_soon_count[idx] = int(rng.integers(0, 4))
            open_high_actions[idx] = rng.choice([0, 1, 2], p=[0.45, 0.42, 0.13])
            days_since_inspection[idx] = int(rng.integers(25, 65))
            past_incidents[idx] = rng.choice([0, 1, 2], p=[0.45, 0.40, 0.15])
        else:
            violations[idx] = int(rng.integers(3, 12))
            overdue_count[idx] = int(rng.integers(1, 5))
            due_soon_count[idx] = int(rng.integers(0, 4))
            open_high_actions[idx] = int(rng.integers(1, 5))
            days_since_inspection[idx] = int(rng.integers(45, 115))
            past_incidents[idx] = int(rng.integers(1, 6))

    # Non-linear domain risk signal with realistic observation noise
    raw_score = (
        violations * 6.5
        + overdue_count * 15.0
        + due_soon_count * 3.5
        + open_high_actions * 9.0
        + np.maximum(days_since_inspection - 20, 0) * 0.35
        + past_incidents * 7.0
        + (overdue_count * violations) * 0.8
        + rng.normal(0, 4.0, size=n_samples)
    )
    risk_score = np.clip(np.round(raw_score, 1), 0.0, 100.0)

    risk_level = np.where(
        risk_score >= 60.0,
        "High",
        np.where(risk_score >= 30.0, "Medium", "Low"),
    )

    return pd.DataFrame(
        {
            "violations": violations,
            "overdue_count": overdue_count,
            "due_soon_count": due_soon_count,
            "open_high_actions": open_high_actions,
            "days_since_inspection": days_since_inspection,
            "past_incidents": past_incidents,
            "risk_score": risk_score,
            "risk_level": risk_level,
        }
    )


def train_and_save_model(n_samples: int = 1200, random_state: int = 42) -> dict:
    """Train classifier + regressor, evaluate on a holdout split, and persist artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dataset = generate_synthetic_dataset(n_samples=n_samples, random_state=random_state)

    X = dataset[FEATURE_COLUMNS]
    y_cls = dataset["risk_level"]
    y_reg = dataset["risk_score"]

    X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = train_test_split(
        X,
        y_cls,
        y_reg,
        test_size=0.20,
        random_state=random_state,
        stratify=y_cls,
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=3,
        random_state=random_state,
        class_weight="balanced",
    )
    clf.fit(X_train, y_cls_train)

    reg = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=3,
        random_state=random_state,
    )
    reg.fit(X_train, y_reg_train)

    cls_pred = clf.predict(X_test)
    reg_pred = np.clip(reg.predict(X_test), 0.0, 100.0)

    cm = confusion_matrix(y_cls_test, cls_pred, labels=CLASS_ORDER)
    feature_importances = {
        FEATURE_LABELS[col]: round(float(imp), 4)
        for col, imp in zip(FEATURE_COLUMNS, clf.feature_importances_)
    }
    class_dist = {
        label: int((y_cls == label).sum())
        for label in CLASS_ORDER
    }

    metrics = {
        "model_type": "RandomForest (Classifier + Regressor)",
        "data_source": "Synthetic domain-informed historical dataset",
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "n_samples": int(n_samples),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "random_state": int(random_state),
        "accuracy": round(float(accuracy_score(y_cls_test, cls_pred)), 4),
        "macro_f1": round(float(f1_score(y_cls_test, cls_pred, average="macro")), 4),
        "mae": round(float(mean_absolute_error(y_reg_test, reg_pred)), 2),
        "r2": round(float(r2_score(y_reg_test, reg_pred)), 4),
        "class_order": CLASS_ORDER,
        "confusion_matrix": cm.tolist(),
        "class_distribution": class_dist,
        "feature_importances": feature_importances,
    }

    joblib.dump(
        {
            "classifier": clf,
            "regressor": reg,
            "feature_columns": FEATURE_COLUMNS,
            "class_order": CLASS_ORDER,
        },
        MODEL_PATH,
    )
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def load_model_bundle() -> tuple[dict, dict]:
    """Load persisted model and metrics, retraining if missing or incompatible."""
    needs_retrain = not MODEL_PATH.exists() or not METRICS_PATH.exists()
    metrics: dict | None = None

    if not needs_retrain:
        try:
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            if metrics.get("sklearn_version") != sklearn.__version__:
                needs_retrain = True
        except Exception:
            needs_retrain = True

    if not needs_retrain:
        try:
            bundle = joblib.load(MODEL_PATH)
            return bundle, metrics  # type: ignore[return-value]
        except Exception:
            # Handle scikit-learn/pickle ABI mismatches across Python or library versions
            needs_retrain = True

    metrics = train_and_save_model()
    bundle = joblib.load(MODEL_PATH)
    return bundle, metrics


def predict_single(
    violations: int,
    overdue_count: int,
    due_soon_count: int,
    open_high_actions: int,
    days_since_inspection: int,
    past_incidents: int,
    bundle: dict | None = None,
) -> dict:
    """Predict risk score, risk level, and class probabilities for a single mine snapshot."""
    if bundle is None:
        bundle, _ = load_model_bundle()

    row = pd.DataFrame(
        [
            {
                "violations": max(0, int(violations)),
                "overdue_count": max(0, int(overdue_count)),
                "due_soon_count": max(0, int(due_soon_count)),
                "open_high_actions": max(0, int(open_high_actions)),
                "days_since_inspection": max(0, int(days_since_inspection)),
                "past_incidents": max(0, int(past_incidents)),
            }
        ]
    )[FEATURE_COLUMNS]

    clf = bundle["classifier"]
    reg = bundle["regressor"]

    proba_raw = clf.predict_proba(row)[0]
    classes = list(clf.classes_)
    probabilities = {
        label: round(float(proba_raw[classes.index(label)]) * 100, 1)
        if label in classes
        else 0.0
        for label in CLASS_ORDER
    }

    ml_level = max(probabilities, key=probabilities.get)
    confidence = probabilities[ml_level]
    ml_score = round(float(np.clip(reg.predict(row)[0], 0.0, 100.0)), 1)
    rule_score, rule_level = calculate_rule_score(violations, overdue_count, due_soon_count)

    return {
        "ml_score": ml_score,
        "ml_level": ml_level,
        "confidence": confidence,
        "probabilities": probabilities,
        "rule_score": rule_score,
        "rule_level": rule_level,
    }


def build_mine_risk_table(
    compliance_df: pd.DataFrame,
    actions_df: pd.DataFrame,
    bundle: dict | None = None,
) -> pd.DataFrame:
    """Aggregate mine-level features and attach both Rule-Based and ML predictions."""
    columns = [
        "Mine",
        "Violations",
        "Overdue",
        "Due Soon",
        "Open High Actions",
        "Days Since Inspection",
        "Past Incidents",
        "Rule Score",
        "Rule Level",
        "ML Risk Score",
        "ML Risk Level",
        "Confidence (%)",
        "P(Low) %",
        "P(Medium) %",
        "P(High) %",
    ]
    if compliance_df.empty:
        return pd.DataFrame(columns=columns)

    if bundle is None:
        bundle, _ = load_model_bundle()

    rows = []
    for mine_name, group in compliance_df.groupby("mine_name", sort=True):
        violations = int(group["violations"].sum())
        overdue_count = int((group["status"].astype(str).str.lower() == "overdue").sum())
        due_soon_count = int((group["status"].astype(str).str.lower() == "due soon").sum())
        days_since_insp = int(group["days_since_inspection"].max()) if "days_since_inspection" in group else 30
        past_incidents = int(group["past_incidents"].max()) if "past_incidents" in group else 0

        if not actions_df.empty:
            mine_actions = actions_df[actions_df["mine_name"] == mine_name]
            open_high_actions = int(
                (
                    (mine_actions["priority"].astype(str).str.lower() == "high")
                    & (mine_actions["status"].astype(str).str.lower() != "completed")
                ).sum()
            )
        else:
            open_high_actions = 0

        pred = predict_single(
            violations=violations,
            overdue_count=overdue_count,
            due_soon_count=due_soon_count,
            open_high_actions=open_high_actions,
            days_since_inspection=days_since_insp,
            past_incidents=past_incidents,
            bundle=bundle,
        )

        rows.append(
            {
                "Mine": mine_name,
                "Violations": violations,
                "Overdue": overdue_count,
                "Due Soon": due_soon_count,
                "Open High Actions": open_high_actions,
                "Days Since Inspection": days_since_insp,
                "Past Incidents": past_incidents,
                "Rule Score": pred["rule_score"],
                "Rule Level": pred["rule_level"],
                "ML Risk Score": pred["ml_score"],
                "ML Risk Level": pred["ml_level"],
                "Confidence (%)": pred["confidence"],
                "P(Low) %": pred["probabilities"]["Low"],
                "P(Medium) %": pred["probabilities"]["Medium"],
                "P(High) %": pred["probabilities"]["High"],
            }
        )

    return pd.DataFrame(rows, columns=columns).sort_values("ML Risk Score", ascending=False).reset_index(drop=True)
