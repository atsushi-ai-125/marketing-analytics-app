"""SQLite 永続化・UPSERT・クエリ取得リポジトリ。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.db.schema import DEFAULT_DB_PATH, get_connection, init_db

JST = timezone(timedelta(hours=9))


@dataclass(frozen=True)
class UpsertStats:
    """UPSERT 実行結果の件数サマリー。"""

    total_rows: int
    inserted_rows: int
    updated_rows: int


def _count_existing_keys(
    conn,
    table: str,
    key_columns: tuple[str, ...],
    key_tuples: list[tuple],
) -> int:
    """指定キーのうち既存テーブルに存在する件数を高速に数える（挿入／更新の内訳表示用）。"""
    if not key_tuples:
        return 0
    cols_expr = ", ".join(key_columns)
    existing_keys = {
        tuple(row)
        for row in conn.execute(f"SELECT {cols_expr} FROM {table}").fetchall()
    }
    if not existing_keys:
        return 0
    return sum(1 for k in key_tuples if k in existing_keys)


def upsert_course_master(
    df: pd.DataFrame,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> UpsertStats:
    """course_master を論理主キー (term_id) で冪等 UPSERT する。"""
    init_db(db_path)
    records = [
        (
            str(r.term_id),
            str(r.course_id),
            str(r.course_name),
            str(r.landing_page),
            str(r.term_name),
            str(r.recruitment_start),
            str(r.recruitment_end),
            str(r.course_start),
            int(r.target_applications),
            int(r.ad_budget_jpy),
        )
        for r in df.itertuples(index=False)
    ]
    key_tuples = [(rec[0],) for rec in records]
    with get_connection(db_path) as conn:
        existing = _count_existing_keys(conn, "course_master", ("term_id",), key_tuples)
        conn.executemany(
            """
            INSERT INTO course_master (
                term_id, course_id, course_name, landing_page, term_name,
                recruitment_start, recruitment_end, course_start,
                target_applications, ad_budget_jpy
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(term_id) DO UPDATE SET
                course_id = excluded.course_id,
                course_name = excluded.course_name,
                landing_page = excluded.landing_page,
                term_name = excluded.term_name,
                recruitment_start = excluded.recruitment_start,
                recruitment_end = excluded.recruitment_end,
                course_start = excluded.course_start,
                target_applications = excluded.target_applications,
                ad_budget_jpy = excluded.ad_budget_jpy
            """,
            records,
        )
        conn.commit()
    total = len(records)
    return UpsertStats(total_rows=total, inserted_rows=total - existing, updated_rows=existing)


def upsert_ga4_daily(
    df: pd.DataFrame,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> UpsertStats:
    """ga4_daily を論理主キー (date, landing_page, channel_group) で冪等 UPSERT する。"""
    init_db(db_path)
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
    with get_connection(db_path) as conn:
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
        conn.commit()
    total = len(records)
    return UpsertStats(total_rows=total, inserted_rows=total - existing, updated_rows=existing)


def upsert_ads_daily(
    df: pd.DataFrame,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> UpsertStats:
    """ads_daily を論理主キー (date, platform, campaign_name) で冪等 UPSERT する。"""
    init_db(db_path)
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
    with get_connection(db_path) as conn:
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
        conn.commit()
    total = len(records)
    return UpsertStats(total_rows=total, inserted_rows=total - existing, updated_rows=existing)


def upsert_applications_daily(
    df: pd.DataFrame,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> UpsertStats:
    """applications_daily を論理主キー (date, course_id, term_id) で冪等 UPSERT する。"""
    init_db(db_path)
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
    with get_connection(db_path) as conn:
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
        conn.commit()
    total = len(records)
    return UpsertStats(total_rows=total, inserted_rows=total - existing, updated_rows=existing)


def log_import(
    dataset_type: str,
    file_name: str,
    rows_processed: int,
    status: str,
    warnings: list[str],
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """データ取り込み履歴を import_logs へ記録する。"""
    init_db(db_path)
    now_str = datetime.now(JST).strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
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
                len(warnings),
                json.dumps(warnings, ensure_ascii=False),
            ),
        )
        conn.commit()


def load_course_master(db_path: Path | str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """講座目標マスタ全件を取得する。"""
    init_db(db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT term_id, course_id, course_name, landing_page, term_name,
                   recruitment_start, recruitment_end, course_start,
                   target_applications, ad_budget_jpy
            FROM course_master
            ORDER BY recruitment_start DESC, term_id ASC
            """,
            conn,
        )


def load_ga4_daily(
    db_path: Path | str = DEFAULT_DB_PATH,
    landing_page: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    channels: Iterable[str] | None = None,
) -> pd.DataFrame:
    """GA4 日次データを条件付きで取得する。"""
    init_db(db_path)
    clauses: list[str] = []
    params: list[object] = []
    if landing_page is not None:
        clauses.append("landing_page = ?")
        params.append(landing_page)
    if start_date is not None:
        clauses.append("date >= ?")
        params.append(start_date)
    if end_date is not None:
        clauses.append("date <= ?")
        params.append(end_date)
    if channels is not None:
        ch_list = list(channels)
        if not ch_list:
            return pd.DataFrame(
                columns=[
                    "date",
                    "landing_page",
                    "channel_group",
                    "sessions",
                    "total_users",
                    "new_users",
                    "engaged_sessions",
                    "form_start",
                    "application_submit",
                ]
            )
        placeholders = ", ".join(["?"] * len(ch_list))
        clauses.append(f"channel_group IN ({placeholders})")
        params.extend(ch_list)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT date, landing_page, channel_group, sessions, total_users,
               new_users, engaged_sessions, form_start, application_submit
        FROM ga4_daily
        {where_sql}
        ORDER BY date ASC, landing_page ASC, channel_group ASC
    """
    with get_connection(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def load_ads_daily(
    db_path: Path | str = DEFAULT_DB_PATH,
    term_id: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """広告日次実績を条件付きで取得する。"""
    init_db(db_path)
    clauses: list[str] = []
    params: list[object] = []
    if term_id is not None:
        clauses.append("term_id = ?")
        params.append(term_id)
    if start_date is not None:
        clauses.append("date >= ?")
        params.append(start_date)
    if end_date is not None:
        clauses.append("date <= ?")
        params.append(end_date)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT date, platform, campaign_name, course_id, term_id,
               impressions, clicks, cost_jpy, platform_conversions
        FROM ads_daily
        {where_sql}
        ORDER BY date ASC, platform ASC, campaign_name ASC
    """
    with get_connection(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def load_applications_daily(
    db_path: Path | str = DEFAULT_DB_PATH,
    term_id: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """申込日次実績（実測値）を条件付きで取得する。"""
    init_db(db_path)
    clauses: list[str] = []
    params: list[object] = []
    if term_id is not None:
        clauses.append("term_id = ?")
        params.append(term_id)
    if start_date is not None:
        clauses.append("date >= ?")
        params.append(start_date)
    if end_date is not None:
        clauses.append("date <= ?")
        params.append(end_date)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT date, course_id, term_id, applications
        FROM applications_daily
        {where_sql}
        ORDER BY date ASC, term_id ASC
    """
    with get_connection(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=params)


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


def get_reference_date(db_path: Path | str = DEFAULT_DB_PATH) -> str | None:
    """取り込み済みデータ内の最新日（基準日）を取得する。"""
    init_db(db_path)
    dates: list[str] = []
    with get_connection(db_path) as conn:
        for table in ("applications_daily", "ga4_daily", "ads_daily"):
            row = conn.execute(f"SELECT MAX(date) FROM {table}").fetchone()
            if row and row[0]:
                dates.append(str(row[0]))
    return max(dates) if dates else None


def get_database_summary(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, object]:
    """各テーブルの件数・日付範囲・基準日・最終取込日時を返す。"""
    init_db(db_path)
    tables_info: dict[str, dict[str, object]] = {}
    with get_connection(db_path) as conn:
        cm_count = conn.execute("SELECT COUNT(*) FROM course_master").fetchone()[0]
        cm_range = conn.execute(
            "SELECT MIN(recruitment_start), MAX(recruitment_end) FROM course_master"
        ).fetchone()
        tables_info["course_master"] = {
            "rows": cm_count,
            "min_date": cm_range[0],
            "max_date": cm_range[1],
        }
        for table in ("ga4_daily", "ads_daily", "applications_daily"):
            cnt, min_d, max_d = conn.execute(
                f"SELECT COUNT(*), MIN(date), MAX(date) FROM {table}"
            ).fetchone()
            tables_info[table] = {"rows": cnt, "min_date": min_d, "max_date": max_d}
        last_log = conn.execute(
            """
            SELECT imported_at
            FROM import_logs
            WHERE status IN ('success', 'warning')
              AND dataset_type != 'cross_check'
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()
        last_imported_at = last_log[0] if last_log else None

    ref_date = get_reference_date(db_path)
    return {
        "tables": tables_info,
        "reference_date": ref_date,
        "last_imported_at": last_imported_at,
        "has_core_data": (
            tables_info["course_master"]["rows"] > 0
            and (
                tables_info["applications_daily"]["rows"] > 0
                or tables_info["ga4_daily"]["rows"] > 0
            )
        ),
    }
