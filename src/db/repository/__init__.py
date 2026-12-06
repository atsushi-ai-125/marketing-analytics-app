"""SQLite 永続化・UPSERT・クエリ取得リポジトリパッケージ。

既存呼び出し元との後方互換のため、公開シンボルおよび共有ヘルパーを本パッケージ直下から再エクスポートする。
"""

from __future__ import annotations

from src.db.repository.common import (
    JST,
    UpsertStats,
    _count_existing_keys,
    get_database_summary,
    get_reference_date,
    get_reference_date_in_conn,
    get_source_max_dates_in_conn,
)
from src.db.repository.cross_check import load_cross_check_sql_snapshot
from src.db.repository.daily_queries import (
    load_ads_daily,
    load_ads_daily_for_progress,
    load_applications_daily,
    load_applications_daily_for_progress,
    load_ga4_daily,
    load_ga4_daily_presence_summary,
)
from src.db.repository.ingestion import (
    insert_import_log_in_conn,
    load_import_logs,
    log_import,
    upsert_ads_daily,
    upsert_ads_daily_in_conn,
    upsert_applications_daily,
    upsert_applications_daily_in_conn,
    upsert_ga4_daily,
    upsert_ga4_daily_in_conn,
)
from src.db.repository.master import (
    delete_course_master_in_conn,
    delete_course_master_record,
    get_term_actual_data_summary,
    get_term_actual_data_summary_in_conn,
    insert_course_master_in_conn,
    insert_course_master_record,
    load_course_master,
    load_course_master_in_conn,
    load_master_edit_logs,
    update_course_master_in_conn,
    update_course_master_record,
    upsert_course_master,
    upsert_course_master_in_conn,
)
from src.db.repository.term_queries import (
    load_lp_ga4_channels,
    load_lp_ga4_date_bounds,
    load_term_channel_funnel_summaries,
    load_term_common_max_date,
    load_term_ga4_overall_summaries,
    load_term_source_max_dates,
    term_has_any_in_period_data,
)

__all__ = [
    "JST",
    "UpsertStats",
    "delete_course_master_in_conn",
    "delete_course_master_record",
    "get_database_summary",
    "get_reference_date",
    "get_reference_date_in_conn",
    "get_source_max_dates_in_conn",
    "get_term_actual_data_summary",
    "get_term_actual_data_summary_in_conn",
    "insert_course_master_in_conn",
    "insert_course_master_record",
    "insert_import_log_in_conn",
    "load_ads_daily",
    "load_ads_daily_for_progress",
    "load_applications_daily",
    "load_applications_daily_for_progress",
    "load_course_master",
    "load_course_master_in_conn",
    "load_cross_check_sql_snapshot",
    "load_ga4_daily",
    "load_ga4_daily_presence_summary",
    "load_import_logs",
    "load_lp_ga4_channels",
    "load_lp_ga4_date_bounds",
    "load_master_edit_logs",
    "load_term_channel_funnel_summaries",
    "load_term_common_max_date",
    "load_term_ga4_overall_summaries",
    "load_term_source_max_dates",
    "log_import",
    "term_has_any_in_period_data",
    "update_course_master_in_conn",
    "update_course_master_record",
    "upsert_ads_daily",
    "upsert_ads_daily_in_conn",
    "upsert_applications_daily",
    "upsert_applications_daily_in_conn",
    "upsert_course_master",
    "upsert_course_master_in_conn",
    "upsert_ga4_daily",
    "upsert_ga4_daily_in_conn",
]
