"""日次実績テーブル（GA4・広告・申込）の冪等 UPSERT と取込履歴（import_logs）リポジトリ。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.db.repository.common import (
    JST,
    UpsertStats,
    _count_existing_keys,
    bump_source_generation_in_conn,
)
from src.db.schema import (
    DEFAULT_DB_PATH,
    get_connection,
    get_write_transaction,
    init_db,
)


def upsert_ga4_daily_in_conn(
    conn,
    df: pd.DataFrame,
) -> UpsertStats:
    """既存トランザクション内で ga4_daily を論理主キー (date, landing_page, channel_group) により冪等 UPSERT する。"""
    records = [
        (
            str(r.date),
            str(r.landing_page),
            str(r.channel_group),
            int(r.sessions),
            int(r.total_users),
            int(r.new_users),
            int(r.engaged_sessions),
            int(r.form_start),
            int(r.application_submit),
        )
        for r in df.itertuples(index=False)
    ]
    key_tuples = [(rec[0], rec[1], rec[2]) for rec in records]
    existing = _count_existing_keys(
        conn, "ga4_daily", ("date", "landing_page", "channel_group"), key_tuples
    )
    conn.executemany(
        """
        INSERT INTO ga4_daily (
            date, landing_page, channel_group, sessions, total_users,
            new_users, engaged_sessions, form_start, application_submit
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(date, landing_page, channel_group) DO UPDATE SET
            sessions = excluded.sessions,
            total_users = excluded.total_users,
            new_users = excluded.new_users,
            engaged_sessions = excluded.engaged_sessions,
            form_start = excluded.form_start,
            application_submit = excluded.application_submit
        """,
        records,
    )
    total = len(records)
    if total > 0:
        bump_source_generation_in_conn(conn)
    return UpsertStats(total_rows=total, inserted_rows=total - existing, updated_rows=existing)


def upsert_ga4_daily(
    df: pd.DataFrame,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> UpsertStats:
    """ga4_daily を論理主キー (date, landing_page, channel_group) で冪等 UPSERT する。"""
    init_db(db_path)
    with get_write_transaction(db_path) as conn:
        return upsert_ga4_daily_in_conn(conn, df)


def upsert_ads_daily_in_conn(
    conn,
    df: pd.DataFrame,
) -> UpsertStats:
    """既存トランザクション内で ads_daily を論理主キー (date, platform, campaign_name) により冪等 UPSERT する。"""
    records = [
        (
            str(r.date),
            str(r.platform),
            str(r.campaign_name),
            str(r.course_id),
            str(r.term_id),
            int(r.impressions),
            int(r.clicks),
            int(r.cost_jpy),
            int(r.platform_conversions),
        )
        for r in df.itertuples(index=False)
    ]
    key_tuples = [(rec[0], rec[1], rec[2]) for rec in records]
    existing = _count_existing_keys(
        conn, "ads_daily", ("date", "platform", "campaign_name"), key_tuples
    )
    conn.executemany(
        """
        INSERT INTO ads_daily (
            date, platform, campaign_name, course_id, term_id,
            impressions, clicks, cost_jpy, platform_conversions
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(date, platform, campaign_name) DO UPDATE SET
            course_id = excluded.course_id,
            term_id = excluded.term_id,
            impressions = excluded.impressions,
            clicks = excluded.clicks,
            cost_jpy = excluded.cost_jpy,
            platform_conversions = excluded.platform_conversions
        """,
        records,
    )
    total = len(records)
    if total > 0:
        bump_source_generation_in_conn(conn)
    return UpsertStats(total_rows=total, inserted_rows=total - existing, updated_rows=existing)


def upsert_ads_daily(
    df: pd.DataFrame,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> UpsertStats:
    """ads_daily を論理主キー (date, platform, campaign_name) で冪等 UPSERT する。"""
    init_db(db_path)
    with get_write_transaction(db_path) as conn:
        return upsert_ads_daily_in_conn(conn, df)


def upsert_applications_daily_in_conn(
    conn,
    df: pd.DataFrame,
) -> UpsertStats:
    """既存トランザクション内で applications_daily を論理主キー (date, course_id, term_id) により冪等 UPSERT する。"""
    records = [
        (
            str(r.date),
            str(r.course_id),
            str(r.term_id),
            int(r.applications),
        )
        for r in df.itertuples(index=False)
    ]
    key_tuples = [(rec[0], rec[1], rec[2]) for rec in records]
    existing = _count_existing_keys(
        conn, "applications_daily", ("date", "course_id", "term_id"), key_tuples
    )
    conn.executemany(
        """
        INSERT INTO applications_daily (
            date, course_id, term_id, applications
        ) VALUES (?, ?, ?, ?)
        ON CONFLICT(date, course_id, term_id) DO UPDATE SET
            applications = excluded.applications
        """,
        records,
    )
    total = len(records)
    if total > 0:
        bump_source_generation_in_conn(conn)
    return UpsertStats(total_rows=total, inserted_rows=total - existing, updated_rows=existing)


def upsert_applications_daily(
    df: pd.DataFrame,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> UpsertStats:
    """applications_daily を論理主キー (date, course_id, term_id) で冪等 UPSERT する。"""
    init_db(db_path)
    with get_write_transaction(db_path) as conn:
        return upsert_applications_daily_in_conn(conn, df)


def insert_import_log_in_conn(
    conn,
    dataset_type: str,
    file_name: str,
    rows_processed: int,
    status: str,
    warnings: list[str],
    warning_count: int | None = None,
) -> None:
    """既存トランザクション内で import_logs へ履歴を書き込む。"""
    now_str = datetime.now(JST).strftime("%Y-%m-%d %H:%M:%S")
    resolved_warning_count = len(warnings) if warning_count is None else int(warning_count)
    conn.execute(
        """
        INSERT INTO import_logs (
            imported_at, dataset_type, file_name, rows_processed,
            status, warning_count, warnings_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            now_str,
            dataset_type,
            file_name,
            int(rows_processed),
            status,
            resolved_warning_count,
            json.dumps(warnings, ensure_ascii=False),
        ),
    )


def log_import(
    dataset_type: str,
    file_name: str,
    rows_processed: int,
    status: str,
    warnings: list[str],
    db_path: Path | str = DEFAULT_DB_PATH,
    warning_count: int | None = None,
) -> None:
    """データ取り込み・マスタ編集履歴を import_logs へ記録する。"""
    init_db(db_path)
    with get_write_transaction(db_path) as conn:
        insert_import_log_in_conn(
            conn=conn,
            dataset_type=dataset_type,
            file_name=file_name,
            rows_processed=rows_processed,
            status=status,
            warnings=warnings,
            warning_count=warning_count,
        )


def load_import_logs(
    db_path: Path | str = DEFAULT_DB_PATH,
    limit: int = 30,
) -> pd.DataFrame:
    """直近の取り込み履歴を取得する。"""
    init_db(db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT id, imported_at, dataset_type, file_name,
                   rows_processed, status, warning_count, warnings_json
            FROM import_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            conn,
            params=[int(limit)],
        )
