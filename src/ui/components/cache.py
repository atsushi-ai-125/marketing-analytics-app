"""Streamlit 世代付きキャッシュ読込ラッパーおよび DB パス解決。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.alerts.config import load_alert_config, resolve_alert_config_path
from src.alerts.evaluator import evaluate_alerts_with_coverage
from src.alerts.models import AlertRulesConfig
from src.analytics.channel_metrics import DashboardAnalysisResult
from src.analytics.forecast import BacktestReport, ForecastAnalysisResult
from src.analytics.progress import ReferenceCurveModel
from src.analytics.service import (
    load_completed_funnel_benchmarks,
    load_term_filter_metadata,
    run_dashboard_analysis,
    run_forecast_analysis,
    run_forecast_backtest,
    run_funnel_auxiliary_analysis,
    run_progress_analysis,
    run_term_comparison_analysis,
)
from src.analytics.term_comparison import TermComparisonResult
from src.db.repository import (
    count_unacknowledged_alerts,
    get_database_summary,
    get_term_actual_data_summary,
    load_ads_daily,
    load_applications_daily,
    load_course_master,
    load_ga4_daily,
)
from src.db.schema import get_default_db_path
from src.ingestion.loader import CrossTableCheckReport, run_post_import_checks


def get_db_version_token(db_path: Path | str) -> tuple[int, int, int, int, int]:
    """DB ファイルの更新世代トークンを返す（外部経路の同サイズ更新も SQLite change counter で検知）。"""
    path = Path(db_path)
    if not path.exists():
        return (0, 0, 0, 0, 0)
    try:
        st_main = path.stat()
        change_counter = 0
        if st_main.st_size >= 28:
            with path.open("rb") as fp:
                header = fp.read(28)
                if len(header) >= 28:
                    change_counter = int.from_bytes(header[24:28], "big")
        wal_path = Path(f"{path}-wal")
        if wal_path.exists():
            st_wal = wal_path.stat()
            wal_mtime, wal_size = st_wal.st_mtime_ns, st_wal.st_size
        else:
            wal_mtime, wal_size = 0, 0
        return (st_main.st_mtime_ns, st_main.st_size, change_counter, wal_mtime, wal_size)
    except OSError:
        return (0, 0, 0, 0, 0)


@st.cache_data(show_spinner=False, max_entries=16)
def _load_sidebar_context_impl(
    db_path_str: str,
    db_version: tuple[int, int, int, int, int],
) -> dict[str, object]:
    _ = db_version
    db_path = Path(db_path_str)
    return {
        "master": load_course_master(db_path),
        "summary": get_database_summary(db_path),
    }


def load_sidebar_context_cached(db_path_str: str) -> dict[str, object]:
    """サイドバー・マスタ選択に必要な軽量データ（course_master と DB サマリー）のみを世代付きキャッシュ読込する。"""
    return _load_sidebar_context_impl(db_path_str, get_db_version_token(db_path_str))


@st.cache_data(show_spinner=False, max_entries=16)
def _load_master_management_context_impl(
    db_path_str: str,
    db_version: tuple[int, int, int, int, int],
) -> dict[str, object]:
    _ = db_version
    db_path = Path(db_path_str)
    return {
        "master": load_course_master(db_path),
        "actuals": get_term_actual_data_summary(db_path),
        "summary": get_database_summary(db_path),
    }


def load_master_management_context_cached(db_path_str: str) -> dict[str, object]:
    """画面 R-2（講座・目標管理）向けにマスタ全件・実績紐づきサマリー・DB サマリーを世代付きキャッシュ取得する。"""
    return _load_master_management_context_impl(
        db_path_str, get_db_version_token(db_path_str)
    )


@st.cache_data(show_spinner=False, max_entries=16)
def _load_progress_analysis_impl(
    db_path_str: str,
    reference_date: str,
    db_version: tuple[int, int, int, int, int],
) -> tuple[pd.DataFrame, ReferenceCurveModel]:
    _ = db_version
    return run_progress_analysis(db_path=Path(db_path_str), reference_date=reference_date)


def load_progress_analysis_cached(
    db_path_str: str,
    reference_date: str,
) -> tuple[pd.DataFrame, ReferenceCurveModel]:
    """画面 1（目標進捗一覧）向けに SQL 軽量集約でデータ取得し、進捗テーブルと U 字カーブ基準を世代付きキャッシュ算出する。"""
    return _load_progress_analysis_impl(
        db_path_str, reference_date, get_db_version_token(db_path_str)
    )


@st.cache_data(show_spinner=False, max_entries=64)
def _load_term_filter_meta_impl(
    db_path_str: str,
    course_id: str,
    term_id: str,
    landing_page: str,
    rec_start: str,
    eff_rec_end: str,
    db_version: tuple[int, int, int, int, int],
) -> dict[str, object]:
    _ = db_version
    return load_term_filter_metadata(
        db_path=Path(db_path_str),
        course_id=course_id,
        term_id=term_id,
        landing_page=landing_page,
        rec_start=rec_start,
        eff_rec_end=eff_rec_end,
    )


def load_term_filter_meta_cached(
    db_path_str: str,
    course_id: str,
    term_id: str,
    landing_page: str,
    rec_start: str,
    eff_rec_end: str,
) -> dict[str, object]:
    """画面 2・3 の期間・チャネルフィルタ初期化に必要なメタ情報のみをインデックス検索・世代付きキャッシュで取得する。"""
    return _load_term_filter_meta_impl(
        db_path_str,
        course_id,
        term_id,
        landing_page,
        rec_start,
        eff_rec_end,
        get_db_version_token(db_path_str),
    )


@st.cache_data(show_spinner=False, max_entries=64)
def _load_dashboard_analysis_impl(
    db_path_str: str,
    term_id: str,
    start_date: str,
    end_date: str,
    selected_channels: tuple[str, ...] | None,
    reference_date: str,
    db_version: tuple[int, int, int, int, int],
) -> DashboardAnalysisResult:
    _ = db_version
    return run_dashboard_analysis(
        db_path=Path(db_path_str),
        term_id=term_id,
        start_date=start_date,
        end_date=end_date,
        selected_channels=selected_channels,
        reference_date=reference_date,
    )


def load_dashboard_analysis_cached(
    db_path_str: str,
    term_id: str,
    start_date: str,
    end_date: str,
    selected_channels: tuple[str, ...] | None,
    reference_date: str,
) -> DashboardAnalysisResult:
    """画面 2（M-2）および画面 3（R-1）向けに選択講座・選択期間（＋先行6日）のみ SQL 取得し、世代＋上限付きでキャッシュする。"""
    return _load_dashboard_analysis_impl(
        db_path_str,
        term_id,
        start_date,
        end_date,
        selected_channels,
        reference_date,
        get_db_version_token(db_path_str),
    )


@st.cache_data(show_spinner=False, max_entries=16)
def _load_completed_funnel_benchmarks_impl(
    db_path_str: str,
    reference_date: str,
    db_version: tuple[int, int, int, int, int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    _ = db_version
    return load_completed_funnel_benchmarks(
        db_path=Path(db_path_str),
        reference_date=reference_date,
    )


@st.cache_data(show_spinner=False, max_entries=32)
def _load_funnel_auxiliary_impl(
    db_path_str: str,
    term_id: str,
    reference_date: str,
    db_version: tuple[int, int, int, int, int],
) -> dict[str, object]:
    comp_ch, comp_ov = _load_completed_funnel_benchmarks_impl(
        db_path_str, reference_date, db_version
    )
    return run_funnel_auxiliary_analysis(
        db_path=Path(db_path_str),
        term_id=term_id,
        reference_date=reference_date,
        completed_channel_summaries=comp_ch,
        completed_overall_summaries=comp_ov,
    )


def load_funnel_auxiliary_cached(
    db_path_str: str,
    term_id: str,
    reference_date: str,
) -> dict[str, object]:
    """画面 3（R-1 ファネル分析）の過去ベンチマーク・量の視点用データをインデックス検索・世代付きキャッシュで取得する。"""
    return _load_funnel_auxiliary_impl(
        db_path_str,
        term_id,
        reference_date,
        get_db_version_token(db_path_str),
    )


@st.cache_data(show_spinner=False, max_entries=32)
def _load_term_comparison_impl(
    db_path_str: str,
    term_id: str,
    compare_term_id: str | None,
    reference_date: str,
    db_version: tuple[int, int, int, int, int],
) -> TermComparisonResult:
    _ = db_version
    _, curve_model = load_progress_analysis_cached(db_path_str, reference_date)
    return run_term_comparison_analysis(
        db_path=Path(db_path_str),
        term_id=term_id,
        compare_term_id=compare_term_id,
        reference_date=reference_date,
        curve_model=curve_model,
    )


def load_term_comparison_cached(
    db_path_str: str,
    term_id: str,
    compare_term_id: str | None,
    reference_date: str,
) -> TermComparisonResult:
    """画面 4（R-3 前回募集比較）向けに対象 1〜2 募集回のみ SQL 取得し、世代付きキャッシュ算出する。"""
    return _load_term_comparison_impl(
        db_path_str,
        term_id,
        compare_term_id,
        reference_date,
        get_db_version_token(db_path_str),
    )


@st.cache_data(show_spinner=False, max_entries=16)
def _load_post_import_checks_impl(
    db_path_str: str,
    db_version: tuple[int, int, int, int, int],
) -> CrossTableCheckReport:
    _ = db_version
    return run_post_import_checks(db_path=Path(db_path_str))


def load_post_import_checks_cached(db_path_str: str) -> CrossTableCheckReport:
    """画面 3 の現在データ横断検証結果を世代付きキャッシュ取得する。"""
    return _load_post_import_checks_impl(db_path_str, get_db_version_token(db_path_str))


@st.cache_data(show_spinner=False, max_entries=8)
def _load_all_tables_impl(
    db_path_str: str,
    db_version: tuple[int, int, int, int, int],
) -> dict[str, object]:
    _ = db_version
    db_path = Path(db_path_str)
    return {
        "master": load_course_master(db_path),
        "ga4": load_ga4_daily(db_path),
        "ads": load_ads_daily(db_path),
        "apps": load_applications_daily(db_path),
        "summary": get_database_summary(db_path),
    }


def load_all_tables_cached(db_path_str: str) -> dict[str, object]:
    """後方互換用：SQLite の 4 テーブルとサマリーを世代付きキャッシュ読込する。"""
    return _load_all_tables_impl(db_path_str, get_db_version_token(db_path_str))


def _get_alert_config_token() -> tuple[str, int]:
    cfg_path = resolve_alert_config_path()
    try:
        mtime = cfg_path.stat().st_mtime_ns if cfg_path.exists() else 0
    except OSError:
        mtime = 0
    return (str(cfg_path), mtime)


@st.cache_data(show_spinner=False, max_entries=4)
def _load_alert_config_impl(cfg_token: tuple[str, int]) -> AlertRulesConfig:
    _ = cfg_token
    return load_alert_config()


def load_alert_config_cached() -> AlertRulesConfig:
    """適用中のアラート設定（config/alert_rules.toml）を mtime トークン付きキャッシュで取得する。"""
    return _load_alert_config_impl(_get_alert_config_token())


@st.cache_data(show_spinner=False, max_entries=16)
def _load_alert_snapshot_impl(
    db_path_str: str,
    reference_date: str,
    db_version: tuple[int, int, int, int, int],
    cfg_token: tuple[str, int],
) -> dict[str, object]:
    _ = (db_version, cfg_token)
    ref_d, evaluated_terms, events, cfg, coverage = evaluate_alerts_with_coverage(
        db_path=Path(db_path_str),
        reference_date=reference_date,
    )
    return {
        "reference_date": ref_d,
        "evaluated_terms": evaluated_terms,
        "events": events,
        "config": cfg,
        "coverage": coverage,
    }


def load_alert_snapshot_cached(
    db_path_str: str,
    reference_date: str,
) -> dict[str, object]:
    """Pull 画面（🔔 アラート・通知）向けに最新基準日の検知スナップショットを世代付きキャッシュ算出する。"""
    return _load_alert_snapshot_impl(
        db_path_str,
        reference_date,
        get_db_version_token(db_path_str),
        _get_alert_config_token(),
    )


@st.cache_data(show_spinner=False, max_entries=16)
def _load_unacknowledged_alert_counts_impl(
    db_path_str: str,
    reference_date: str | None,
    db_version: tuple[int, int, int, int, int],
) -> dict[str, int]:
    _ = db_version
    return count_unacknowledged_alerts(db_path=Path(db_path_str), reference_date=reference_date)


def load_unacknowledged_alert_counts_cached(
    db_path_str: str,
    reference_date: str | None = None,
) -> dict[str, int]:
    """トップ画面 1 行バナー向けに未確認アラート件数を軽量キャッシュ取得する。"""
    return _load_unacknowledged_alert_counts_impl(
        db_path_str,
        reference_date,
        get_db_version_token(db_path_str),
    )


@st.cache_data(show_spinner=False, max_entries=16)
def _load_forecast_analysis_impl(
    db_path_str: str,
    reference_date: str,
    db_version: tuple[int, int, int, int, int],
) -> ForecastAnalysisResult:
    _ = db_version
    return run_forecast_analysis(db_path=Path(db_path_str), reference_date=reference_date)


def load_forecast_analysis_cached(
    db_path_str: str,
    reference_date: str,
) -> ForecastAnalysisResult:
    """O-3（着地予測）向けに軽量申込＋マスタのみで全募集回予測を世代付きキャッシュ算出する。"""
    return _load_forecast_analysis_impl(
        db_path_str,
        reference_date,
        get_db_version_token(db_path_str),
    )


@st.cache_data(show_spinner=False, max_entries=8)
def _load_forecast_backtest_impl(
    db_path_str: str,
    reference_date: str,
    db_version: tuple[int, int, int, int, int],
) -> BacktestReport:
    _ = db_version
    return run_forecast_backtest(db_path=Path(db_path_str), reference_date=reference_date)


def load_forecast_backtest_cached(
    db_path_str: str,
    reference_date: str,
) -> BacktestReport:
    """O-3 バックテスト結果を明示実行トリガー向けに世代付きキャッシュ算出する。"""
    return _load_forecast_backtest_impl(
        db_path_str,
        reference_date,
        get_db_version_token(db_path_str),
    )


def clear_data_cache() -> None:
    """CSV 取り込み完了後に全データキャッシュを破棄し、最新データを即時反映する。"""
    st.cache_data.clear()


def get_active_db_path() -> Path:
    """セッションまたは環境変数／デフォルトの DB パスを返す（テスト時に差し替え可能）。"""
    return Path(st.session_state.get("db_path", str(get_default_db_path())))
