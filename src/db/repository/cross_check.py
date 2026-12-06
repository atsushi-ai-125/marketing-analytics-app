"""テーブル横断検証（M-1 run_post_import_checks）用の軽量 SQL スナップショット取得。"""

from __future__ import annotations

from pathlib import Path

from src.db.schema import (
    DEFAULT_DB_PATH,
    get_read_transaction,
    init_db,
)


def _load_cross_check_unregistered_and_mismatches(
    conn,
    has_ga4: bool,
    has_ads: bool,
    has_apps: bool,
) -> dict[str, object]:
    """未登録 term_id・course_id 不一致・未登録 LP を SQL で検出する。"""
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
    return {
        "unknown_ads_terms": unknown_ads_terms,
        "mismatched_ads": mismatched_ads,
        "unknown_app_terms": unknown_app_terms,
        "mismatched_apps": mismatched_apps,
        "unknown_lps": unknown_lps,
    }


def _load_cross_check_out_of_period_counts(
    conn,
    has_ads: bool,
    has_apps: bool,
) -> dict[str, int]:
    """広告・申込の募集期間外レコード件数を SQL で集計する。"""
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
    return {
        "out_ads_count": out_ads_count,
        "out_apps_count": out_apps_count,
    }


def _load_cross_check_presence_and_out_of_period(
    conn,
    has_ga4: bool,
    has_ads: bool,
    has_apps: bool,
) -> dict[str, object]:
    """期間内実績の存在日リスト（申込・広告・GA4）および期間外 GA4 件数を集約する。"""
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
        "apps_dates_rows": [(str(r[0]), str(r[1])) for r in apps_dates_rows],
        "ads_plat_dates_rows": [(str(r[0]), str(r[1]), str(r[2])) for r in ads_plat_dates_rows],
        "ga4_presence_rows": [
            (str(r[0]), str(r[1]), bool(r[2]), bool(r[3])) for r in ga4_presence_rows
        ],
        "out_of_period_ga4": out_of_period_ga4,
    }


def load_cross_check_sql_snapshot(
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, object]:
    """テーブル横断検証（M-1 run_post_import_checks）用の軽量スナップショットを SQL インデックス集約で一括取得する。

    明示的な読み取りトランザクション（BEGIN DEFERRED）内で一連の SELECT を実行し、
    4 テーブル間の時点不整合を防ぎつつ 100 万行級でも数秒以内に完了する構造とする。
    """
    import src.db.repository as repo_pkg

    init_db(db_path)
    with get_read_transaction(db_path) as conn:
        master_df = repo_pkg.load_course_master_in_conn(conn)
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

        ref_date = repo_pkg.get_reference_date_in_conn(conn)
        unregistered_and_mismatches = _load_cross_check_unregistered_and_mismatches(
            conn, has_ga4, has_ads, has_apps
        )
        out_of_period_counts = _load_cross_check_out_of_period_counts(conn, has_ads, has_apps)
        presence = _load_cross_check_presence_and_out_of_period(conn, has_ga4, has_ads, has_apps)

        return {
            "master_df": master_df,
            "reference_date": ref_date,
            "has_ga4": has_ga4,
            "has_ads": has_ads,
            "has_apps": has_apps,
            **unregistered_and_mismatches,
            **out_of_period_counts,
            **presence,
        }
