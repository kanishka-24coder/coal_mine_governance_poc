"""SQLite persistence, authentication, and audit logging for Coal Mine Governance."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "governance.db"
SEED_MINES_CSV = DATA_DIR / "mines.csv"
SEED_ACTIONS_CSV = DATA_DIR / "corrective_actions.csv"

ROLES = ("Admin", "Inspector", "Viewer")
COMPLIANCE_TYPES = ("Safety", "Environment", "Labour")
COMPLIANCE_STATUSES = ("Compliant", "Due Soon", "Overdue")
ACTION_PRIORITIES = ("High", "Medium", "Low")
ACTION_STATUSES = ("Open", "In Progress", "Completed")

DEMO_USERS = (
    ("admin", "admin123", "Admin", "System Administrator"),
    ("inspector", "inspect123", "Inspector", "Field Safety Inspector"),
    ("viewer", "viewer123", "Viewer", "Compliance Viewer"),
)

_PBKDF2_ITERATIONS = 120_000


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def hash_password(password: str, salt: str | None = None) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256 with a random salt."""
    if salt is None:
        salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        _PBKDF2_ITERATIONS,
    ).hex()
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored PBKDF2 hash in constant time."""
    try:
        algo, iter_str, salt, expected_digest = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
    except (ValueError, AttributeError):
        return False

    actual_digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        iterations,
    ).hex()
    return hmac.compare_digest(actual_digest, expected_digest)


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with row factory and foreign keys enabled."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create tables if needed and seed initial data from CSV files on first run."""
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('Admin', 'Inspector', 'Viewer')),
                full_name TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS compliance_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mine_name TEXT NOT NULL,
                compliance_type TEXT NOT NULL,
                due_date TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('Compliant', 'Due Soon', 'Overdue')),
                violations INTEGER NOT NULL DEFAULT 0 CHECK(violations >= 0),
                corrective_action TEXT NOT NULL DEFAULT 'Pending',
                days_since_inspection INTEGER NOT NULL DEFAULT 30 CHECK(days_since_inspection >= 0),
                past_incidents INTEGER NOT NULL DEFAULT 0 CHECK(past_incidents >= 0),
                updated_by TEXT NOT NULL DEFAULT 'system',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS corrective_actions (
                action_id TEXT PRIMARY KEY,
                mine_name TEXT NOT NULL,
                issue_type TEXT NOT NULL,
                priority TEXT NOT NULL CHECK(priority IN ('High', 'Medium', 'Low')),
                officer TEXT NOT NULL,
                due_date TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('Open', 'In Progress', 'Completed')),
                observation TEXT NOT NULL,
                created_by TEXT NOT NULL DEFAULT 'system',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                username TEXT NOT NULL,
                role TEXT NOT NULL,
                action TEXT NOT NULL,
                details TEXT NOT NULL
            );
            """
        )

        now = _utc_now()

        # Seed demo users if none exist
        user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if user_count == 0:
            for username, password, role, full_name in DEMO_USERS:
                conn.execute(
                    """
                    INSERT INTO users (username, password_hash, role, full_name, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (username, hash_password(password), role, full_name, now),
                )

        # Seed compliance records from CSV on first run
        mine_count = conn.execute("SELECT COUNT(*) FROM compliance_records").fetchone()[0]
        if mine_count == 0 and SEED_MINES_CSV.exists():
            seed_df = pd.read_csv(SEED_MINES_CSV)
            default_inspection_days = {
                "Mine A": 22,
                "Mine B": 68,
                "Mine C": 14,
                "Mine D": 49,
            }
            default_incidents = {
                "Mine A": 0,
                "Mine B": 3,
                "Mine C": 0,
                "Mine D": 1,
            }
            for _, row in seed_df.iterrows():
                mine = str(row["mine_name"]).strip()
                conn.execute(
                    """
                    INSERT INTO compliance_records (
                        mine_name, compliance_type, due_date, status,
                        violations, corrective_action, days_since_inspection,
                        past_incidents, updated_by, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        mine,
                        str(row["compliance_type"]).strip(),
                        str(row["due_date"]).strip(),
                        str(row["status"]).strip(),
                        int(row["violations"]),
                        str(row["corrective_action"]).strip(),
                        default_inspection_days.get(mine, 30),
                        default_incidents.get(mine, 0),
                        "seed",
                        now,
                    ),
                )

        # Seed corrective actions from CSV on first run
        action_count = conn.execute("SELECT COUNT(*) FROM corrective_actions").fetchone()[0]
        if action_count == 0 and SEED_ACTIONS_CSV.exists():
            actions_df = pd.read_csv(SEED_ACTIONS_CSV)
            for _, row in actions_df.iterrows():
                conn.execute(
                    """
                    INSERT INTO corrective_actions (
                        action_id, mine_name, issue_type, priority, officer,
                        due_date, status, observation, created_by, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(row["action_id"]).strip(),
                        str(row["mine_name"]).strip(),
                        str(row["issue_type"]).strip(),
                        str(row["priority"]).strip(),
                        str(row["officer"]).strip(),
                        str(row["due_date"]).strip(),
                        str(row["status"]).strip(),
                        str(row["observation"]).strip(),
                        "seed",
                        now,
                    ),
                )

        # Seed initial audit entry if log is empty
        log_count = conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
        if log_count == 0:
            conn.execute(
                """
                INSERT INTO audit_log (timestamp, username, role, action, details)
                VALUES (?, ?, ?, ?, ?)
                """,
                (now, "system", "Admin", "DB_INIT", "Initialized SQLite database and seeded sample data."),
            )


def log_audit(username: str, role: str, action: str, details: str) -> None:
    """Record an action in the audit trail."""
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO audit_log (timestamp, username, role, action, details)
            VALUES (?, ?, ?, ?, ?)
            """,
            (_utc_now(), username, role, action, details),
        )


def authenticate_user(username: str, password: str) -> dict | None:
    """Validate credentials and return a user profile dict or None."""
    clean_user = username.strip().lower()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, username, password_hash, role, full_name FROM users WHERE LOWER(username) = ?",
            (clean_user,),
        ).fetchone()
    if row is None or not verify_password(password, row["password_hash"]):
        return None
    return {
        "id": row["id"],
        "username": row["username"],
        "role": row["role"],
        "full_name": row["full_name"],
    }


def list_users() -> pd.DataFrame:
    with get_conn() as conn:
        return pd.read_sql_query(
            "SELECT id, username, full_name, role, created_at FROM users ORDER BY id",
            conn,
        )


def create_user(
    username: str,
    password: str,
    role: str,
    full_name: str,
    actor: dict,
) -> tuple[bool, str]:
    clean_user = username.strip()
    if not clean_user or not password:
        return False, "Username and password are required."
    if len(password) < 6:
        return False, "Password must be at least 6 characters long."
    if role not in ROLES:
        return False, f"Invalid role. Choose from: {', '.join(ROLES)}."

    try:
        with get_conn() as conn:
            conn.execute(
                """
                INSERT INTO users (username, password_hash, role, full_name, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (clean_user, hash_password(password), role, full_name.strip() or clean_user, _utc_now()),
            )
    except sqlite3.IntegrityError:
        return False, f"Username '{clean_user}' already exists."

    log_audit(actor["username"], actor["role"], "CREATE_USER", f"Created user '{clean_user}' ({role}).")
    return True, f"User '{clean_user}' created with role '{role}'."


def update_user_role(username: str, new_role: str, actor: dict) -> tuple[bool, str]:
    if new_role not in ROLES:
        return False, f"Invalid role: {new_role}"
    with get_conn() as conn:
        cur = conn.execute("UPDATE users SET role = ? WHERE username = ?", (new_role, username))
    if cur.rowcount == 0:
        return False, f"User '{username}' not found."
    log_audit(actor["username"], actor["role"], "UPDATE_ROLE", f"Changed '{username}' role to {new_role}.")
    return True, f"Updated '{username}' role to {new_role}."


def reset_user_password(username: str, new_password: str, actor: dict) -> tuple[bool, str]:
    if len(new_password) < 6:
        return False, "Password must be at least 6 characters long."
    with get_conn() as conn:
        cur = conn.execute(
            "UPDATE users SET password_hash = ? WHERE username = ?",
            (hash_password(new_password), username),
        )
    if cur.rowcount == 0:
        return False, f"User '{username}' not found."
    log_audit(actor["username"], actor["role"], "RESET_PASSWORD", f"Reset password for '{username}'.")
    return True, f"Password updated for '{username}'."


def get_compliance_records() -> pd.DataFrame:
    with get_conn() as conn:
        return pd.read_sql_query(
            """
            SELECT id, mine_name, compliance_type, due_date, status,
                   violations, corrective_action, days_since_inspection,
                   past_incidents, updated_by, updated_at
            FROM compliance_records
            ORDER BY mine_name, compliance_type, id
            """,
            conn,
        )


def add_compliance_record(
    mine_name: str,
    compliance_type: str,
    due_date: str,
    status: str,
    violations: int,
    corrective_action: str,
    days_since_inspection: int,
    past_incidents: int,
    actor: dict,
) -> int:
    now = _utc_now()
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO compliance_records (
                mine_name, compliance_type, due_date, status,
                violations, corrective_action, days_since_inspection,
                past_incidents, updated_by, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mine_name.strip(),
                compliance_type.strip(),
                due_date,
                status,
                max(0, int(violations)),
                corrective_action.strip() or "Pending",
                max(0, int(days_since_inspection)),
                max(0, int(past_incidents)),
                actor["username"],
                now,
            ),
        )
        new_id = int(cur.lastrowid)
    log_audit(
        actor["username"],
        actor["role"],
        "ADD_COMPLIANCE",
        f"Added compliance record #{new_id} for {mine_name.strip()} ({compliance_type}, {status}).",
    )
    return new_id


def bulk_update_compliance_records(df: pd.DataFrame, actor: dict) -> int:
    """Persist inline table edits for compliance records."""
    now = _utc_now()
    updated = 0
    with get_conn() as conn:
        for _, row in df.iterrows():
            due_val = pd.to_datetime(row["due_date"]).strftime("%Y-%m-%d")
            cur = conn.execute(
                """
                UPDATE compliance_records
                SET mine_name = ?,
                    compliance_type = ?,
                    due_date = ?,
                    status = ?,
                    violations = ?,
                    corrective_action = ?,
                    days_since_inspection = ?,
                    past_incidents = ?,
                    updated_by = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    str(row["mine_name"]).strip(),
                    str(row["compliance_type"]).strip(),
                    due_val,
                    str(row["status"]).strip(),
                    max(0, int(row["violations"])),
                    str(row["corrective_action"]).strip(),
                    max(0, int(row["days_since_inspection"])),
                    max(0, int(row["past_incidents"])),
                    actor["username"],
                    now,
                    int(row["id"]),
                ),
            )
            updated += cur.rowcount
    log_audit(
        actor["username"],
        actor["role"],
        "UPDATE_COMPLIANCE",
        f"Saved edits across {updated} compliance record(s).",
    )
    return updated


def delete_compliance_record(record_id: int, actor: dict) -> bool:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM compliance_records WHERE id = ?", (int(record_id),))
    if cur.rowcount > 0:
        log_audit(
            actor["username"],
            actor["role"],
            "DELETE_COMPLIANCE",
            f"Deleted compliance record #{record_id}.",
        )
        return True
    return False


def get_corrective_actions() -> pd.DataFrame:
    with get_conn() as conn:
        return pd.read_sql_query(
            """
            SELECT action_id, mine_name, issue_type, priority, officer,
                   due_date, status, observation, created_by, updated_at
            FROM corrective_actions
            ORDER BY action_id
            """,
            conn,
        )


def _next_action_id(conn: sqlite3.Connection) -> str:
    rows = conn.execute("SELECT action_id FROM corrective_actions").fetchall()
    max_num = 0
    for row in rows:
        parts = str(row["action_id"]).split("-")
        if len(parts) == 2 and parts[1].isdigit():
            max_num = max(max_num, int(parts[1]))
    return f"CA-{max_num + 1:03d}"


def add_corrective_action(
    mine_name: str,
    issue_type: str,
    priority: str,
    officer: str,
    due_date: str,
    status: str,
    observation: str,
    actor: dict,
) -> str:
    now = _utc_now()
    with get_conn() as conn:
        new_id = _next_action_id(conn)
        conn.execute(
            """
            INSERT INTO corrective_actions (
                action_id, mine_name, issue_type, priority, officer,
                due_date, status, observation, created_by, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                new_id,
                mine_name.strip(),
                issue_type.strip(),
                priority,
                officer.strip(),
                due_date,
                status,
                observation.strip(),
                actor["username"],
                now,
            ),
        )
    log_audit(
        actor["username"],
        actor["role"],
        "ADD_ACTION",
        f"Created corrective action {new_id} for {mine_name.strip()} ({priority}).",
    )
    return new_id


def bulk_update_corrective_actions(df: pd.DataFrame, actor: dict) -> int:
    """Persist inline edits for corrective actions."""
    now = _utc_now()
    updated = 0
    with get_conn() as conn:
        for _, row in df.iterrows():
            due_val = pd.to_datetime(row["due_date"]).strftime("%Y-%m-%d")
            cur = conn.execute(
                """
                UPDATE corrective_actions
                SET priority = ?,
                    officer = ?,
                    due_date = ?,
                    status = ?,
                    updated_at = ?
                WHERE action_id = ?
                """,
                (
                    str(row["priority"]).strip(),
                    str(row["officer"]).strip(),
                    due_val,
                    str(row["status"]).strip(),
                    now,
                    str(row["action_id"]).strip(),
                ),
            )
            updated += cur.rowcount
    log_audit(
        actor["username"],
        actor["role"],
        "UPDATE_ACTION",
        f"Saved edits across {updated} corrective action(s).",
    )
    return updated


def delete_corrective_action(action_id: str, actor: dict) -> bool:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM corrective_actions WHERE action_id = ?", (action_id.strip(),))
    if cur.rowcount > 0:
        log_audit(
            actor["username"],
            actor["role"],
            "DELETE_ACTION",
            f"Deleted corrective action {action_id}.",
        )
        return True
    return False


def get_audit_log(limit: int = 200) -> pd.DataFrame:
    with get_conn() as conn:
        return pd.read_sql_query(
            """
            SELECT id, timestamp, username, role, action, details
            FROM audit_log
            ORDER BY id DESC
            LIMIT ?
            """,
            conn,
            params=(int(limit),),
        )
