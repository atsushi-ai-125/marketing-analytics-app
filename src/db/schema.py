"""SQLite スキーマ定義および初期化処理。"""

from __future__ import annotations

from contextlib import contextmanager
import os
import sqlite3
from pathlib import Path
from typing import Iterator

DB_PATH_ENV_VAR = "MARKETING_APP_DB_PATH"
DEFAULT_DB_PATH = Path(os.getenv(DB_PATH_ENV_VAR, "data/marketing_analytics.db"))


def get_default_db_path() -> Path:
    """環境変数 MARKETING_APP_DB_PATH または既定のローカル DB パスを返す。"""
    return Path(os.getenv(DB_PATH_ENV_VAR, str(DEFAULT_DB_PATH)))

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS course_master (
    term_id TEXT PRIMARY KEY,
    course_id TEXT NOT NULL,
    course_name TEXT NOT NULL,
    landing_page TEXT NOT NULL,
    term_name TEXT NOT NULL,
    recruitment_start TEXT NOT NULL,
    recruitment_end TEXT NOT NULL,
    course_start TEXT NOT NULL,
    target_applications INTEGER NOT NULL,
    ad_budget_jpy INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_course_master_lp_dates
    ON course_master (landing_page, recruitment_start, recruitment_end);

CREATE TABLE IF NOT EXISTS ga4_daily (
    date TEXT NOT NULL,
    landing_page TEXT NOT NULL,
    channel_group TEXT NOT NULL,
    sessions INTEGER NOT NULL,
    total_users INTEGER NOT NULL,
    new_users INTEGER NOT NULL,
    engaged_sessions INTEGER NOT NULL,
    form_start INTEGER NOT NULL,
    application_submit INTEGER NOT NULL,
    PRIMARY KEY (date, landing_page, channel_group)
);

CREATE INDEX IF NOT EXISTS idx_ga4_daily_lp_date
    ON ga4_daily (landing_page, date);

CREATE TABLE IF NOT EXISTS ads_daily (
    date TEXT NOT NULL,
    platform TEXT NOT NULL,
    campaign_name TEXT NOT NULL,
    course_id TEXT NOT NULL,
    term_id TEXT NOT NULL,
    impressions INTEGER NOT NULL,
    clicks INTEGER NOT NULL,
    cost_jpy INTEGER NOT NULL,
    platform_conversions INTEGER NOT NULL,
    PRIMARY KEY (date, platform, campaign_name)
);

CREATE INDEX IF NOT EXISTS idx_ads_daily_term_date_platform
    ON ads_daily (term_id, date, platform);

CREATE TABLE IF NOT EXISTS applications_daily (
    date TEXT NOT NULL,
    course_id TEXT NOT NULL,
    term_id TEXT NOT NULL,
    applications INTEGER NOT NULL,
    PRIMARY KEY (date, course_id, term_id)
);

CREATE INDEX IF NOT EXISTS idx_applications_daily_term_date
    ON applications_daily (term_id, date);

CREATE TABLE IF NOT EXISTS import_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    imported_at TEXT NOT NULL,
    dataset_type TEXT NOT NULL,
    file_name TEXT NOT NULL,
    rows_processed INTEGER NOT NULL,
    status TEXT NOT NULL,
    warning_count INTEGER NOT NULL,
    warnings_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alert_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    detected_at TEXT NOT NULL,
    reference_date TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    rule_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    term_id TEXT NOT NULL,
    course_name TEXT NOT NULL,
    scope_label TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    metric_badge TEXT NOT NULL,
    current_value REAL,
    baseline_value REAL,
    summary_text TEXT NOT NULL,
    detail_json TEXT NOT NULL,
    delivery_mode TEXT NOT NULL,
    delivery_status TEXT NOT NULL,
    delivery_error TEXT,
    acknowledged INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_alert_history_ref_sev
    ON alert_history (reference_date, severity);

CREATE INDEX IF NOT EXISTS idx_alert_history_fp_date
    ON alert_history (fingerprint, reference_date);

CREATE TABLE IF NOT EXISTS insight_summaries (
    scope_type TEXT NOT NULL,
    scope_key TEXT NOT NULL,
    reference_date TEXT NOT NULL,
    source_generation TEXT NOT NULL,
    fact_pack_hash TEXT NOT NULL,
    config_version TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    model_id TEXT NOT NULL,
    generation_mode TEXT NOT NULL,
    severity TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    rendered_json TEXT NOT NULL,
    verification_json TEXT NOT NULL,
    fact_pack_json TEXT NOT NULL,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    retry_count INTEGER NOT NULL DEFAULT 0,
    fallback_reason TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (scope_type, scope_key, reference_date)
);

CREATE INDEX IF NOT EXISTS idx_insight_summaries_ref_scope
    ON insight_summaries (reference_date, scope_type, scope_key);

CREATE TABLE IF NOT EXISTS source_generation_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    generation INTEGER NOT NULL DEFAULT 0
);

INSERT OR IGNORE INTO source_generation_state (id, generation) VALUES (1, 0);
"""


@contextmanager
def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """SQLite コネクションをコンテキストマネージャとして取得し、終了時に必ず close する。"""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        yield conn
        conn.commit()
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
        raise
    finally:
        conn.close()


@contextmanager
def get_read_transaction(db_path: Path | str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """明示的な読み取りトランザクション（BEGIN DEFERRED）を開始し、一連の SELECT を同一スナップショットで実行する。"""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), isolation_level=None)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("BEGIN DEFERRED;")
        yield conn
    finally:
        try:
            if conn.in_transaction:
                conn.execute("COMMIT;")
        except Exception:
            try:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
            except Exception:
                pass
        conn.close()


@contextmanager
def get_write_transaction(db_path: Path | str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """BEGIN IMMEDIATE による原子的書き込みトランザクションを開始し、例外時は必ず ROLLBACK する。"""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), isolation_level=None)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("BEGIN IMMEDIATE;")
        yield conn
        if conn.in_transaction:
            conn.execute("COMMIT;")
    except Exception:
        try:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
        except Exception:
            pass
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> Path:
    """データベースおよび全テーブル・インデックスを初期化する。"""
    path = Path(db_path)
    with get_connection(path) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    return path
