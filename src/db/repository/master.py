"""講座目標マスタ（course_master）の CRUD・実績紐づきサマリー・編集履歴リポジトリ。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.db.repository.common import (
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
    if total > 0:
        bump_source_generation_in_conn(conn)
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
    bump_source_generation_in_conn(conn)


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
    if updated:
        bump_source_generation_in_conn(conn)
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
    deleted = cur.rowcount > 0
    if deleted:
        bump_source_generation_in_conn(conn)
    return deleted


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


def load_course_master(db_path: Path | str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """講座目標マスタ全件を取得する。"""
    init_db(db_path)
    with get_connection(db_path) as conn:
        return load_course_master_in_conn(conn)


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
    for r in conn.execute(
        "SELECT term_id, COUNT(*) FROM applications_daily GROUP BY term_id"
    ).fetchall():
        tid = str(r[0])
        if tid in summary:
            summary[tid]["raw_apps_rows"] = int(r[1] or 0)

    for r in conn.execute(
        "SELECT term_id, COUNT(*) FROM ads_daily GROUP BY term_id"
    ).fetchall():
        tid = str(r[0])
        if tid in summary:
            summary[tid]["raw_ads_rows"] = int(r[1] or 0)

    # 申込実績（(course_id, term_id) 一致分）
    for r in conn.execute(
        """
        SELECT a.term_id, COUNT(DISTINCT a.date), MIN(a.date), MAX(a.date), SUM(a.applications)
        FROM applications_daily a
        INNER JOIN course_master m
          ON m.term_id = a.term_id AND m.course_id = a.course_id
        GROUP BY a.term_id
        """
    ).fetchall():
        tid = str(r[0])
        if tid in summary:
            summary[tid]["apps_days"] = int(r[1] or 0)
            summary[tid]["apps_min_date"] = str(r[2]) if r[2] else None
            summary[tid]["apps_max_date"] = str(r[3]) if r[3] else None
            summary[tid]["total_applications"] = int(r[4] or 0)

    # 広告実績（(course_id, term_id) 一致分）
    for r in conn.execute(
        """
        SELECT d.term_id, COUNT(DISTINCT d.date), MIN(d.date), MAX(d.date)
        FROM ads_daily d
        INNER JOIN course_master m
          ON m.term_id = d.term_id AND m.course_id = d.course_id
        GROUP BY d.term_id
        """
    ).fetchall():
        tid = str(r[0])
        if tid in summary:
            summary[tid]["ads_days"] = int(r[1] or 0)
            summary[tid]["ads_min_date"] = str(r[2]) if r[2] else None
            summary[tid]["ads_max_date"] = str(r[3]) if r[3] else None

    # 期間内 GA4（CROSS JOIN で course_master 外ループ固定＋idx_ga4_daily_lp_date レンジ検索）
    for r in conn.execute(
        """
        SELECT m.term_id, COUNT(DISTINCT g.date)
        FROM course_master m
        CROSS JOIN ga4_daily g
        WHERE g.landing_page = m.landing_page
          AND g.date >= m.recruitment_start
          AND g.date <= m.recruitment_end
        GROUP BY m.term_id
        """
    ).fetchall():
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
