"""日次実績テーブル（GA4・広告・申込）の条件付き取得および進捗一覧（M-3）向け軽量集約クエリ。"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from src.db.schema import (
    DEFAULT_DB_PATH,
    get_connection,
    init_db,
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
