"""SQLite 永続化・UPSERT・クエリ取得リポジトリ。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.db.schema import (
    DEFAULT_DB_PATH,
    get_connection,
    get_read_transaction,
    get_write_transaction,
    init_db,
)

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
    if key_columns[0] == "date":
        dates = [str(k[0]) for k in key_tuples]
        min_d, max_d = min(dates), max(dates)
        rows = conn.execute(
            f"SELECT {cols_expr} FROM {table} WHERE date >= ? AND date <= ?",
            (min_d, max_d),
        ).fetchall()
    else:
        rows = conn.execute(f"SELECT {cols_expr} FROM {table}").fetchall()
    existing_keys = {tuple(row) for row in rows}
    if not existing_keys:
        return 0
    return sum(1 for k in key_tuples if k in existing_keys)


def upsert_course_master_in_conn(
    conn,
    df: pd.DataFrame,
) -> UpsertStats:
    """既存トランザクション内で course_master を論理主キー (term_id) により冪等 UPSERT する。"""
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
    total = len(records)
    return UpsertStats(total_rows=total, inserted_rows=total - existing, updated_rows=existing)


def upsert_course_master(
    df: pd.DataFrame,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> UpsertStats:
    """course_master を論理主キー (term_id) で冪等 UPSERT する。"""
    init_db(db_path)
    with get_write_transaction(db_path) as conn:
        return upsert_course_master_in_conn(conn, df)


def insert_course_master_in_conn(
    conn,
    record: dict[str, object],
) -> None:
    """既存トランザクション内で course_master へ単一レコードを新規登録する。"""
    conn.execute(
        """
        INSERT INTO course_master (
            term_id, course_id, course_name, landing_page, term_name,
            recruitment_start, recruitment_end, course_start,
            target_applications, ad_budget_jpy
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            str(record["term_id"]),
            str(record["course_id"]),
            str(record["course_name"]),
            str(record["landing_page"]),
            str(record["term_name"]),
            str(record["recruitment_start"]),
            str(record["recruitment_end"]),
            str(record["course_start"]),
            int(record["target_applications"]),
            int(record["ad_budget_jpy"]),
        ),
    )


def insert_course_master_record(
    record: dict[str, object],
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """course_master へ単一レコードを新規登録する（既存 term_id がある場合は IntegrityError）。"""
    init_db(db_path)
    with get_write_transaction(db_path) as conn:
        insert_course_master_in_conn(conn, record)


def update_course_master_in_conn(
    conn,
    record: dict[str, object],
    sync_course_name: bool = False,
) -> tuple[bool, int]:
    """既存トランザクション内で course_master を更新する（sync_course_name=True のときのみ同一講座名を同期）。"""
    term_id = str(record["term_id"])
    course_id = str(record["course_id"])
    course_name = str(record["course_name"])
    cur = conn.execute(
        """
        UPDATE course_master
        SET course_id = ?,
            course_name = ?,
            landing_page = ?,
            term_name = ?,
            recruitment_start = ?,
            recruitment_end = ?,
            course_start = ?,
            target_applications = ?,
            ad_budget_jpy = ?
        WHERE term_id = ?
        """,
        (
            course_id,
            course_name,
            str(record["landing_page"]),
            str(record["term_name"]),
            str(record["recruitment_start"]),
            str(record["recruitment_end"]),
            str(record["course_start"]),
            int(record["target_applications"]),
            int(record["ad_budget_jpy"]),
            term_id,
        ),
    )
    updated = cur.rowcount > 0
    synced_others = 0
    if updated and sync_course_name:
        sync_cur = conn.execute(
            """
            UPDATE course_master
            SET course_name = ?
            WHERE course_id = ?
              AND term_id != ?
              AND course_name != ?
            """,
            (course_name, course_id, term_id, course_name),
        )
        synced_others = max(int(sync_cur.rowcount), 0)
    return updated, synced_others


def update_course_master_record(
    record: dict[str, object],
    sync_course_name: bool = False,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> tuple[bool, int]:
    """course_master の既存募集回を更新する。

    sync_course_name=True の場合、同一 course_id の他募集回の course_name も同一トランザクションで同期更新する。
    戻り値: (対象行を更新したか, 同一講座の他回を同期更新した件数)
    """
    init_db(db_path)
    with get_write_transaction(db_path) as conn:
        return update_course_master_in_conn(
            conn, record, sync_course_name=sync_course_name
        )


def delete_course_master_in_conn(
    conn,
    term_id: str,
) -> bool:
    """既存トランザクション内で指定 term_id のレコードを削除する。"""
    cur = conn.execute(
        "DELETE FROM course_master WHERE term_id = ?",
        (str(term_id),),
    )
    return cur.rowcount > 0


def delete_course_master_record(
    term_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> bool:
    """course_master から指定 term_id のレコードを削除する。"""
    init_db(db_path)
    with get_write_transaction(db_path) as conn:
        return delete_course_master_in_conn(conn, term_id)


def load_course_master_in_conn(conn) -> pd.DataFrame:
    """既存コネクションから講座目標マスタ全件を取得する。"""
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


def get_source_max_dates_in_conn(conn) -> dict[str, str | None]:
    """既存コネクションからデータ源ごとの業務有効最新日（マスタ紐づきかつ募集期間内）を高速取得する。

    未登録 term_id・未紐づけ LP・募集期間外の異常未来日（例: 2036-01-01）が基準日や
    募集回ステータス（募集中／終了）を汚染しないよう、course_master に紐づく募集期間内レコードのみを
    業務基準日の算出対象とする。該当レコードが 0 件のデータ源は None を返す。
    """
    has_master = conn.execute("SELECT EXISTS(SELECT 1 FROM course_master)").fetchone()[0]
    if not has_master:
        return {
            "applications_daily": None,
            "ga4_daily": None,
            "ads_daily": None,
        }

    # マスタ紐づき かつ 募集期間内（CROSS JOIN + 複合インデックスレンジ検索）
    app_row = conn.execute(
        """
        SELECT MAX(a.date)
        FROM course_master m
        CROSS JOIN applications_daily a
        WHERE a.term_id = m.term_id
          AND a.course_id = m.course_id
          AND a.date >= m.recruitment_start
          AND a.date <= m.recruitment_end
        """
    ).fetchone()
    ga4_row = conn.execute(
        """
        SELECT MAX(g.date)
        FROM course_master m
        CROSS JOIN ga4_daily g
        WHERE g.landing_page = m.landing_page
          AND g.date >= m.recruitment_start
          AND g.date <= m.recruitment_end
        """
    ).fetchone()
    ad_row = conn.execute(
        """
        SELECT MAX(d.date)
        FROM course_master m
        CROSS JOIN ads_daily d
        WHERE d.term_id = m.term_id
          AND d.course_id = m.course_id
          AND d.date >= m.recruitment_start
          AND d.date <= m.recruitment_end
        """
    ).fetchone()

    return {
        "applications_daily": str(app_row[0]) if app_row and app_row[0] else None,
        "ga4_daily": str(ga4_row[0]) if ga4_row and ga4_row[0] else None,
        "ads_daily": str(ad_row[0]) if ad_row and ad_row[0] else None,
    }


def get_reference_date_in_conn(conn) -> str | None:
    """既存コネクションから安全な基準日（マスタ紐づき有効実績の最新日）を取得する。"""
    source_max = get_source_max_dates_in_conn(conn)
    dates = [d for d in source_max.values() if d]
    return max(dates) if dates else None


def get_term_actual_data_summary_in_conn(conn) -> dict[str, dict[str, object]]:
    """既存コネクション上で全募集回の実績紐づき件数と日付範囲を取得する（term_id 直接紐づき件数も含む）。"""
    summary: dict[str, dict[str, object]] = {}
    master_rows = conn.execute(
        "SELECT term_id, course_id FROM course_master"
    ).fetchall()
    term_to_course = {str(r[0]): str(r[1]) for r in master_rows}
    for tid in term_to_course:
        summary[tid] = {
            "apps_days": 0,
            "apps_min_date": None,
            "apps_max_date": None,
            "total_applications": 0,
            "ads_days": 0,
            "ads_min_date": None,
            "ads_max_date": None,
            "ga4_days": 0,
            "raw_apps_rows": 0,
            "raw_ads_rows": 0,
        }

    # term_id 単位での直接実績行数（course_id 不一致の残存行も削除保護に含める）
    raw_app_rows = conn.execute(
        "SELECT term_id, COUNT(*) FROM applications_daily GROUP BY term_id"
    ).fetchall()
    for r in raw_app_rows:
        tid = str(r[0])
        if tid in summary:
            summary[tid]["raw_apps_rows"] = int(r[1] or 0)

    raw_ad_rows = conn.execute(
        "SELECT term_id, COUNT(*) FROM ads_daily GROUP BY term_id"
    ).fetchall()
    for r in raw_ad_rows:
        tid = str(r[0])
        if tid in summary:
            summary[tid]["raw_ads_rows"] = int(r[1] or 0)

    # 申込実績（(course_id, term_id) 一致分）
    app_rows = conn.execute(
        """
        SELECT a.term_id, COUNT(DISTINCT a.date), MIN(a.date), MAX(a.date), SUM(a.applications)
        FROM applications_daily a
        INNER JOIN course_master m
          ON m.term_id = a.term_id AND m.course_id = a.course_id
        GROUP BY a.term_id
        """
    ).fetchall()
    for r in app_rows:
        tid = str(r[0])
        if tid in summary:
            summary[tid]["apps_days"] = int(r[1] or 0)
            summary[tid]["apps_min_date"] = str(r[2]) if r[2] else None
            summary[tid]["apps_max_date"] = str(r[3]) if r[3] else None
            summary[tid]["total_applications"] = int(r[4] or 0)

    # 広告実績（(course_id, term_id) 一致分）
    ad_rows = conn.execute(
        """
        SELECT d.term_id, COUNT(DISTINCT d.date), MIN(d.date), MAX(d.date)
        FROM ads_daily d
        INNER JOIN course_master m
          ON m.term_id = d.term_id AND m.course_id = d.course_id
        GROUP BY d.term_id
        """
    ).fetchall()
    for r in ad_rows:
        tid = str(r[0])
        if tid in summary:
            summary[tid]["ads_days"] = int(r[1] or 0)
            summary[tid]["ads_min_date"] = str(r[2]) if r[2] else None
            summary[tid]["ads_max_date"] = str(r[3]) if r[3] else None

    # 期間内 GA4（CROSS JOIN で course_master 外ループ固定＋idx_ga4_daily_lp_date レンジ検索）
    ga4_rows = conn.execute(
        """
        SELECT m.term_id, COUNT(DISTINCT g.date)
        FROM course_master m
        CROSS JOIN ga4_daily g
        WHERE g.landing_page = m.landing_page
          AND g.date >= m.recruitment_start
          AND g.date <= m.recruitment_end
        GROUP BY m.term_id
        """
    ).fetchall()
    for r in ga4_rows:
        tid = str(r[0])
        if tid in summary:
            summary[tid]["ga4_days"] = int(r[1] or 0)

    return summary


def get_term_actual_data_summary(
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, dict[str, object]]:
    """全募集回について、申込・広告・期間内 GA4 の実績紐づき件数と日付範囲を高速 SQL 取得する（R-2 用）。"""
    init_db(db_path)
    with get_connection(db_path) as conn:
        return get_term_actual_data_summary_in_conn(conn)


def load_master_edit_logs(
    db_path: Path | str = DEFAULT_DB_PATH,
    limit: int = 30,
) -> pd.DataFrame:
    """画面操作によるマスタ変更履歴（dataset_type='master_edit'）を取得する。"""
    init_db(db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT id, imported_at, dataset_type, file_name,
                   rows_processed, status, warning_count, warnings_json
            FROM import_logs
            WHERE dataset_type = 'master_edit'
            ORDER BY id DESC
            LIMIT ?
            """,
            conn,
            params=[int(limit)],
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


def load_ga4_daily_presence_summary(
    db_path: Path | str = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """画面 1（目標進捗一覧）向けに、募集期間内の GA4 存在・フォーム遷移・有料流入有無を SQL で軽量集約する。"""
    init_db(db_path)
    # CROSS JOIN で小テーブル course_master を外ループに固定し、
    # ga4_daily を複合インデックス (landing_page, date) のレンジ検索で引く（募集期間外の大量行スキャンを回避）
    sql = """
        SELECT
            g.date,
            g.landing_page,
            MAX(CASE WHEN g.form_start > 0 THEN 1 ELSE 0 END) AS has_form_start,
            MAX(
                CASE
                    WHEN g.channel_group IN ('Paid Search', 'Paid Social') AND g.sessions > 0
                    THEN 1 ELSE 0
                END
            ) AS has_paid_sessions
        FROM course_master m
        CROSS JOIN ga4_daily g
        WHERE g.landing_page = m.landing_page
          AND g.date >= m.recruitment_start
          AND g.date <= m.recruitment_end
        GROUP BY g.landing_page, g.date
        ORDER BY g.landing_page ASC, g.date ASC
    """
    with get_connection(db_path) as conn:
        return pd.read_sql_query(sql, conn)


def load_ads_daily_for_progress(
    db_path: Path | str = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """画面 1（目標進捗一覧）向けに、募集期間内の広告実績を (term_id, course_id, date, platform) 単位へ SQL 集約する。"""
    init_db(db_path)
    # CROSS JOIN で小テーブル course_master を外ループ固定し、
    # idx_ads_daily_term_date_platform のレンジ検索で募集期間内のみを集約する
    sql = """
        SELECT
            d.date,
            d.course_id,
            d.term_id,
            d.platform,
            SUM(d.cost_jpy) AS cost_jpy
        FROM course_master m
        CROSS JOIN ads_daily d
        WHERE d.term_id = m.term_id
          AND d.course_id = m.course_id
          AND d.date >= m.recruitment_start
          AND d.date <= m.recruitment_end
        GROUP BY d.term_id, d.course_id, d.date, d.platform
        ORDER BY d.date ASC, d.term_id ASC, d.platform ASC
    """
    with get_connection(db_path) as conn:
        return pd.read_sql_query(sql, conn)


def load_applications_daily_for_progress(
    db_path: Path | str = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """画面 1（目標進捗一覧）向けに、マスタ紐づきかつ募集期間内の申込実績のみをインデックス検索で取得する。"""
    init_db(db_path)
    sql = """
        SELECT
            a.date,
            a.course_id,
            a.term_id,
            a.applications
        FROM course_master m
        CROSS JOIN applications_daily a
        WHERE a.term_id = m.term_id
          AND a.course_id = m.course_id
          AND a.date >= m.recruitment_start
          AND a.date <= m.recruitment_end
        ORDER BY a.date ASC, a.term_id ASC
    """
    with get_connection(db_path) as conn:
        return pd.read_sql_query(sql, conn)


def load_lp_ga4_date_bounds(
    db_path: Path | str = DEFAULT_DB_PATH,
    landing_page: str = "",
) -> tuple[str | None, str | None]:
    """指定 LP の GA4 データ最小日・最大日をインデックス検索で高速取得する。"""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT MIN(date), MAX(date) FROM ga4_daily WHERE landing_page = ?",
            (landing_page,),
        ).fetchone()
    if not row or row[0] is None:
        return None, None
    return str(row[0]), str(row[1])


def load_lp_ga4_channels(
    db_path: Path | str = DEFAULT_DB_PATH,
    landing_page: str = "",
) -> list[str]:
    """指定 LP の GA4 データに存在するチャネル一覧を高速取得する。"""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT DISTINCT channel_group FROM ga4_daily WHERE landing_page = ? ORDER BY channel_group ASC",
            (landing_page,),
        ).fetchall()
    return [str(r[0]) for r in rows if r[0] is not None]


def load_term_common_max_date(
    db_path: Path | str = DEFAULT_DB_PATH,
    course_id: str = "",
    term_id: str = "",
    landing_page: str = "",
    start_date: str = "",
    end_date: str = "",
) -> str | None:
    """募集期間内において申込実績と当該募集回へ帰属可能な GA4 の両方に同じ日付が存在する共通最新日を SQL で取得する。"""
    init_db(db_path)
    with get_read_transaction(db_path) as conn:
        row = conn.execute(
            """
            SELECT MAX(a.date)
            FROM applications_daily a
            WHERE a.term_id = ?
              AND a.course_id = ?
              AND a.date >= ?
              AND a.date <= ?
              AND EXISTS (
                  SELECT 1
                  FROM ga4_daily g
                  WHERE g.landing_page = ?
                    AND g.date = a.date
                    AND NOT EXISTS (
                        SELECT 1
                        FROM course_master m2
                        WHERE m2.landing_page = g.landing_page
                          AND m2.term_id != ?
                          AND g.date >= m2.recruitment_start
                          AND g.date <= m2.recruitment_end
                    )
              )
            """,
            (term_id, course_id, start_date, end_date, landing_page, term_id),
        ).fetchone()
    return str(row[0]) if row and row[0] else None


def load_term_source_max_dates(
    db_path: Path | str = DEFAULT_DB_PATH,
    course_id: str = "",
    term_id: str = "",
    landing_page: str = "",
    start_date: str = "",
    end_date: str = "",
) -> dict[str, str | None]:
    """募集期間内における申込・帰属可能 GA4・広告それぞれの最新日を同一スナップショットで取得する。"""
    init_db(db_path)
    with get_read_transaction(db_path) as conn:
        app_row = conn.execute(
            """
            SELECT MAX(date)
            FROM applications_daily
            WHERE term_id = ? AND course_id = ? AND date >= ? AND date <= ?
            """,
            (term_id, course_id, start_date, end_date),
        ).fetchone()
        ga4_row = conn.execute(
            """
            SELECT MAX(g.date)
            FROM ga4_daily g
            WHERE g.landing_page = ?
              AND g.date >= ?
              AND g.date <= ?
              AND NOT EXISTS (
                  SELECT 1
                  FROM course_master m2
                  WHERE m2.landing_page = g.landing_page
                    AND m2.term_id != ?
                    AND g.date >= m2.recruitment_start
                    AND g.date <= m2.recruitment_end
              )
            """,
            (landing_page, start_date, end_date, term_id),
        ).fetchone()
        ad_row = conn.execute(
            """
            SELECT MAX(date)
            FROM ads_daily
            WHERE term_id = ? AND course_id = ? AND date >= ? AND date <= ?
            """,
            (term_id, course_id, start_date, end_date),
        ).fetchone()
    return {
        "apps_max_date": str(app_row[0]) if app_row and app_row[0] else None,
        "ga4_max_date": str(ga4_row[0]) if ga4_row and ga4_row[0] else None,
        "ads_max_date": str(ad_row[0]) if ad_row and ad_row[0] else None,
    }


def term_has_any_in_period_data(
    db_path: Path | str = DEFAULT_DB_PATH,
    course_id: str = "",
    term_id: str = "",
    landing_page: str = "",
    start_date: str = "",
    end_date: str = "",
) -> bool:
    """募集期間内（start_date〜end_date）に申込・GA4（LP到着ベース）・広告のいずれか 1 件以上存在するかを高速判定する。"""
    if start_date > end_date:
        return False
    init_db(db_path)
    with get_read_transaction(db_path) as conn:
        if conn.execute(
            """
            SELECT EXISTS(
                SELECT 1 FROM applications_daily
                WHERE term_id = ? AND course_id = ? AND date >= ? AND date <= ?
            )
            """,
            (term_id, course_id, start_date, end_date),
        ).fetchone()[0]:
            return True
        if conn.execute(
            """
            SELECT EXISTS(
                SELECT 1 FROM ga4_daily
                WHERE landing_page = ? AND date >= ? AND date <= ?
            )
            """,
            (landing_page, start_date, end_date),
        ).fetchone()[0]:
            return True
        if conn.execute(
            """
            SELECT EXISTS(
                SELECT 1 FROM ads_daily
                WHERE term_id = ? AND course_id = ? AND date >= ? AND date <= ?
            )
            """,
            (term_id, course_id, start_date, end_date),
        ).fetchone()[0]:
            return True
    return False


def load_cross_check_sql_snapshot(
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, object]:
    """テーブル横断検証（M-1 run_post_import_checks）用の軽量スナップショットを SQL インデックス集約で一括取得する。

    明示的な読み取りトランザクション（BEGIN DEFERRED）内で一連の SELECT を実行し、
    4 テーブル間の時点不整合を防ぎつつ 100 万行級でも数秒以内に完了する構造とする。
    """
    init_db(db_path)
    with get_read_transaction(db_path) as conn:
        master_df = load_course_master_in_conn(conn)
        has_ga4 = bool(conn.execute("SELECT EXISTS(SELECT 1 FROM ga4_daily)").fetchone()[0])
        has_ads = bool(conn.execute("SELECT EXISTS(SELECT 1 FROM ads_daily)").fetchone()[0])
        has_apps = bool(conn.execute("SELECT EXISTS(SELECT 1 FROM applications_daily)").fetchone()[0])

        if master_df.empty:
            return {
                "master_df": master_df,
                "reference_date": None,
                "has_ga4": has_ga4,
                "has_ads": has_ads,
                "has_apps": has_apps,
            }

        ref_date = get_reference_date_in_conn(conn)

        unknown_ads_terms = (
            [
                str(r[0])
                for r in conn.execute(
                    """
                    SELECT DISTINCT d.term_id
                    FROM ads_daily d
                    LEFT JOIN course_master m ON m.term_id = d.term_id
                    WHERE m.term_id IS NULL
                    ORDER BY d.term_id ASC
                    """
                ).fetchall()
            ]
            if has_ads
            else []
        )
        mismatched_ads = (
            [
                (str(r[0]), str(r[1]), str(r[2]))
                for r in conn.execute(
                    """
                    SELECT DISTINCT d.course_id, d.term_id, m.course_id
                    FROM ads_daily d
                    INNER JOIN course_master m ON m.term_id = d.term_id
                    WHERE d.course_id != m.course_id
                    ORDER BY d.course_id ASC, d.term_id ASC
                    """
                ).fetchall()
            ]
            if has_ads
            else []
        )
        unknown_app_terms = (
            [
                str(r[0])
                for r in conn.execute(
                    """
                    SELECT DISTINCT a.term_id
                    FROM applications_daily a
                    LEFT JOIN course_master m ON m.term_id = a.term_id
                    WHERE m.term_id IS NULL
                    ORDER BY a.term_id ASC
                    """
                ).fetchall()
            ]
            if has_apps
            else []
        )
        mismatched_apps = (
            [
                (str(r[0]), str(r[1]), str(r[2]))
                for r in conn.execute(
                    """
                    SELECT DISTINCT a.course_id, a.term_id, m.course_id
                    FROM applications_daily a
                    INNER JOIN course_master m ON m.term_id = a.term_id
                    WHERE a.course_id != m.course_id
                    ORDER BY a.course_id ASC, a.term_id ASC
                    """
                ).fetchall()
            ]
            if has_apps
            else []
        )
        unknown_lps = (
            [
                str(r[0])
                for r in conn.execute(
                    """
                    SELECT DISTINCT g.landing_page
                    FROM ga4_daily g
                    WHERE NOT EXISTS (
                        SELECT 1 FROM course_master m WHERE m.landing_page = g.landing_page
                    )
                    ORDER BY g.landing_page ASC
                    """
                ).fetchall()
            ]
            if has_ga4
            else []
        )

        out_ads_count = (
            int(
                conn.execute(
                    """
                    SELECT COUNT(*)
                    FROM ads_daily d
                    INNER JOIN course_master m ON m.term_id = d.term_id
                    WHERE d.date < m.recruitment_start OR d.date > m.recruitment_end
                    """
                ).fetchone()[0]
            )
            if has_ads
            else 0
        )
        out_apps_count = (
            int(
                conn.execute(
                    """
                    SELECT COUNT(*)
                    FROM applications_daily a
                    INNER JOIN course_master m ON m.term_id = a.term_id
                    WHERE a.date < m.recruitment_start OR a.date > m.recruitment_end
                    """
                ).fetchone()[0]
            )
            if has_apps
            else 0
        )

        apps_dates_rows = (
            conn.execute(
                """
                SELECT DISTINCT m.term_id, a.date
                FROM course_master m
                CROSS JOIN applications_daily a
                WHERE a.term_id = m.term_id
                  AND a.course_id = m.course_id
                  AND a.date >= m.recruitment_start
                  AND a.date <= m.recruitment_end
                """
            ).fetchall()
            if has_apps
            else []
        )
        ads_plat_dates_rows = (
            conn.execute(
                """
                SELECT DISTINCT m.term_id, d.platform, d.date
                FROM course_master m
                CROSS JOIN ads_daily d
                WHERE d.term_id = m.term_id
                  AND d.course_id = m.course_id
                  AND d.date >= m.recruitment_start
                  AND d.date <= m.recruitment_end
                """
            ).fetchall()
            if has_ads
            else []
        )
        ga4_presence_rows = (
            conn.execute(
                """
                SELECT
                    g.landing_page,
                    g.date,
                    MAX(CASE WHEN g.form_start > 0 THEN 1 ELSE 0 END),
                    MAX(
                        CASE
                            WHEN g.channel_group IN ('Paid Search', 'Paid Social') AND g.sessions > 0
                            THEN 1 ELSE 0
                        END
                    )
                FROM course_master m
                CROSS JOIN ga4_daily g
                WHERE g.landing_page = m.landing_page
                  AND g.date >= m.recruitment_start
                  AND g.date <= m.recruitment_end
                GROUP BY g.landing_page, g.date
                """
            ).fetchall()
            if has_ga4
            else []
        )

        out_of_period_ga4 = 0
        if has_ga4:
            total_ga4 = int(conn.execute("SELECT COUNT(*) FROM ga4_daily").fetchone()[0])
            in_period_ga4 = int(
                conn.execute(
                    """
                    SELECT COUNT(*) FROM (
                        SELECT DISTINCT g.date, g.landing_page, g.channel_group
                        FROM course_master m
                        CROSS JOIN ga4_daily g
                        WHERE g.landing_page = m.landing_page
                          AND g.date >= m.recruitment_start
                          AND g.date <= m.recruitment_end
                    )
                    """
                ).fetchone()[0]
            )
            out_of_period_ga4 = max(total_ga4 - in_period_ga4, 0)

        return {
            "master_df": master_df,
            "reference_date": ref_date,
            "has_ga4": has_ga4,
            "has_ads": has_ads,
            "has_apps": has_apps,
            "unknown_ads_terms": unknown_ads_terms,
            "mismatched_ads": mismatched_ads,
            "unknown_app_terms": unknown_app_terms,
            "mismatched_apps": mismatched_apps,
            "unknown_lps": unknown_lps,
            "out_ads_count": out_ads_count,
            "out_apps_count": out_apps_count,
            "apps_dates_rows": [(str(r[0]), str(r[1])) for r in apps_dates_rows],
            "ads_plat_dates_rows": [(str(r[0]), str(r[1]), str(r[2])) for r in ads_plat_dates_rows],
            "ga4_presence_rows": [
                (str(r[0]), str(r[1]), bool(r[2]), bool(r[3])) for r in ga4_presence_rows
            ],
            "out_of_period_ga4": out_of_period_ga4,
        }


def load_term_channel_funnel_summaries(
    db_path: Path | str = DEFAULT_DB_PATH,
    term_ids: Iterable[str] | None = None,
) -> pd.DataFrame:
    """募集回 × チャネル単位の募集期間内 GA4 ファネル合計を SQL インデックスレンジ検索で集約する（R-1 ベンチマーク用）。"""
    init_db(db_path)
    params: list[object] = []
    term_filter = ""
    if term_ids is not None:
        tid_list = [str(t) for t in term_ids]
        if not tid_list:
            return pd.DataFrame(
                columns=[
                    "term_id",
                    "course_id",
                    "channel_group",
                    "sessions",
                    "form_start",
                    "application_submit",
                ]
            )
        placeholders = ", ".join("?" for _ in tid_list)
        term_filter = f"AND m.term_id IN ({placeholders})"
        params.extend(tid_list)

    # CROSS JOIN で小テーブル course_master を外ループ固定し、idx_ga4_daily_lp_date のレンジ検索を使う
    # 同一 LP の他募集回と募集期間が重複する日は M-2 と同様に両回集計から除外する
    sql = f"""
        SELECT
            m.term_id,
            m.course_id,
            g.channel_group,
            SUM(g.sessions) AS sessions,
            SUM(g.form_start) AS form_start,
            SUM(g.application_submit) AS application_submit
        FROM course_master m
        CROSS JOIN ga4_daily g
        WHERE g.landing_page = m.landing_page
          AND g.date >= m.recruitment_start
          AND g.date <= m.recruitment_end
          AND NOT EXISTS (
              SELECT 1
              FROM course_master m2
              WHERE m2.landing_page = m.landing_page
                AND m2.term_id != m.term_id
                AND g.date >= m2.recruitment_start
                AND g.date <= m2.recruitment_end
          )
          {term_filter}
        GROUP BY m.term_id, m.course_id, g.channel_group
        ORDER BY m.term_id ASC, g.channel_group ASC
    """
    with get_connection(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def load_term_ga4_overall_summaries(
    db_path: Path | str = DEFAULT_DB_PATH,
    term_ids: Iterable[str] | None = None,
) -> pd.DataFrame:
    """募集回ごとの募集期間内 GA4 稼働日数・合計セッション等を SQL で軽量集約する（R-1 量の視点・参考値用）。"""
    init_db(db_path)
    params: list[object] = []
    term_filter = ""
    if term_ids is not None:
        tid_list = [str(t) for t in term_ids]
        if not tid_list:
            return pd.DataFrame(
                columns=[
                    "term_id",
                    "course_id",
                    "active_days",
                    "sessions",
                    "form_start",
                    "application_submit",
                ]
            )
        placeholders = ", ".join("?" for _ in tid_list)
        term_filter = f"AND m.term_id IN ({placeholders})"
        params.extend(tid_list)

    sql = f"""
        SELECT
            m.term_id,
            m.course_id,
            COUNT(DISTINCT g.date) AS active_days,
            SUM(g.sessions) AS sessions,
            SUM(g.form_start) AS form_start,
            SUM(g.application_submit) AS application_submit
        FROM course_master m
        CROSS JOIN ga4_daily g
        WHERE g.landing_page = m.landing_page
          AND g.date >= m.recruitment_start
          AND g.date <= m.recruitment_end
          AND NOT EXISTS (
              SELECT 1
              FROM course_master m2
              WHERE m2.landing_page = m.landing_page
                AND m2.term_id != m.term_id
                AND g.date >= m2.recruitment_start
                AND g.date <= m2.recruitment_end
          )
          {term_filter}
        GROUP BY m.term_id, m.course_id
        ORDER BY m.term_id ASC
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
    """取り込み済みデータ内の安全な基準日（マスタ紐づき募集期間内実績の最新日）を取得する。"""
    init_db(db_path)
    with get_read_transaction(db_path) as conn:
        return get_reference_date_in_conn(conn)


def get_database_summary(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, object]:
    """各テーブルの件数・日付範囲・安全な基準日・データ源別最新日・最終取込日時を同一スナップショットで返す。"""
    init_db(db_path)
    tables_info: dict[str, dict[str, object]] = {}
    with get_read_transaction(db_path) as conn:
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
            # COUNT(*) と MIN(date)/MAX(date) を分離することで、
            # MIN/MAX は PK 先頭列のインデックス端検索 O(log N)、COUNT(*) は最軽量インデックス走査になる
            cnt = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            min_d = conn.execute(f"SELECT MIN(date) FROM {table}").fetchone()[0]
            max_d = conn.execute(f"SELECT MAX(date) FROM {table}").fetchone()[0]
            tables_info[table] = {"rows": cnt, "min_date": min_d, "max_date": max_d}
        source_max_dates = get_source_max_dates_in_conn(conn)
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

    valid_max_dates = [d for d in source_max_dates.values() if d]
    ref_date = max(valid_max_dates) if valid_max_dates else None
    return {
        "tables": tables_info,
        "source_max_dates": source_max_dates,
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
