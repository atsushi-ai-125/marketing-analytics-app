"""募集回・LP 単位のメタデータ取得およびファネル集約（R-1 ベンチマーク用）クエリ。"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from src.db.repository.common import get_reference_date_in_conn
from src.db.repository.master import load_course_master_in_conn
from src.db.schema import (
    DEFAULT_DB_PATH,
    get_connection,
    get_read_transaction,
    init_db,
)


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


def _query_applications_daily_up_to_date(
    conn,
    reference_date: str | None = None,
) -> pd.DataFrame:
    """既存コネクション上で基準日上限（date <= reference_date）付きで募集期間内の申込実績を取得する。"""
    params: list[object] = []
    ref_clause = ""
    if reference_date is not None:
        ref_clause = "AND a.date <= ?"
        params.append(str(reference_date))

    # CROSS JOIN で小テーブル course_master を外ループ固定し、idx_applications_daily_term_date のレンジ検索を使う
    sql = f"""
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
          {ref_clause}
        ORDER BY a.date ASC, a.term_id ASC
    """
    return pd.read_sql_query(sql, conn, params=params)


def load_applications_daily_up_to_date(
    db_path: Path | str = DEFAULT_DB_PATH,
    reference_date: str | None = None,
) -> pd.DataFrame:
    """着地予測（O-3）向けに基準日上限（date <= reference_date）付きで募集期間内の申込実績のみを取得する。"""
    init_db(db_path)
    with get_connection(db_path) as conn:
        return _query_applications_daily_up_to_date(conn, reference_date=reference_date)


def load_forecast_inputs_snapshot(
    db_path: Path | str = DEFAULT_DB_PATH,
    reference_date: str | None = None,
) -> tuple[str | None, pd.DataFrame, pd.DataFrame]:
    """着地予測・バックテスト向けに基準日・マスタ・基準日上限付き申込実績を単一スナップショットで取得する。"""
    init_db(db_path)
    with get_read_transaction(db_path) as conn:
        resolved_ref = (
            str(reference_date)
            if reference_date is not None
            else get_reference_date_in_conn(conn)
        )
        master_df = load_course_master_in_conn(conn)
        if resolved_ref is None or master_df.empty:
            empty_apps = pd.DataFrame(columns=["date", "course_id", "term_id", "applications"])
            return resolved_ref, master_df, empty_apps
        apps_df = _query_applications_daily_up_to_date(conn, reference_date=resolved_ref)
    return resolved_ref, master_df, apps_df
