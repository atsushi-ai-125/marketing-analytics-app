"""O-2 Fact Pack 生成エントリポイント（全体ブリーフィング・講座別インサイト共通ファサード）。"""

from __future__ import annotations

from pathlib import Path

from src.alerts.config import load_alert_config
from src.alerts.models import AlertRulesConfig
from src.analytics.service import (
    load_completed_funnel_benchmarks,
    run_forecast_analysis,
    run_progress_analysis,
)
from src.db.repository import (
    get_reference_date,
    load_course_master,
)
from src.db.schema import DEFAULT_DB_PATH, init_db
from src.insights.fact_pack_helpers import (
    load_unacknowledged_alerts_up_to_date,
    resolve_overall_source_max_dates,
)
from src.insights.fact_pack_overall import build_overall_fact_pack_from_context
from src.insights.fact_pack_term import analyze_term_bundle, finalize_term_fact_pack
from src.insights.models import (
    FactPack,
    OVERALL_SCOPE_KEY,
    SCOPE_OVERALL,
    SCOPE_TERM,
)


def _resolve_ref_date(db_path: Path | str, reference_date: str | None) -> str:
    if reference_date is not None:
        return str(reference_date)
    ref = get_reference_date(db_path)
    if ref is None:
        raise ValueError("基準日（取り込み済み実績データ）が存在しません。")
    return ref


def build_overall_fact_pack(
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    reference_date: str | None = None,
    alert_config: AlertRulesConfig | None = None,
    alert_config_path: Path | str | None = None,
) -> FactPack:
    """全体ブリーフィング（scope_type='overall'）の FactPack を生成する。"""
    init_db(db_path)
    ref_date = _resolve_ref_date(db_path, reference_date)
    resolved_cfg = alert_config if alert_config is not None else load_alert_config(alert_config_path)
    master_df = load_course_master(db_path)
    progress_df, curve_model = run_progress_analysis(db_path=db_path, reference_date=ref_date)
    forecast_res = run_forecast_analysis(db_path=db_path, reference_date=ref_date)
    source_max_dates = resolve_overall_source_max_dates(db_path, ref_date)
    unack_total, unack_critical = load_unacknowledged_alerts_up_to_date(db_path, ref_date)
    comp_ch, comp_ov = load_completed_funnel_benchmarks(db_path, reference_date=ref_date)
    return build_overall_fact_pack_from_context(
        db_path=db_path,
        reference_date=ref_date,
        progress_df=progress_df,
        master_df=master_df,
        curve_model=curve_model,
        forecast_result=forecast_res,
        alert_config=resolved_cfg,
        source_max_dates=source_max_dates,
        unacknowledged_count=unack_total,
        unack_critical_alerts=unack_critical,
        completed_ch_bench=comp_ch,
        completed_ov_bench=comp_ov,
    )


def build_term_fact_pack(
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    term_id: str,
    reference_date: str | None = None,
    alert_config: AlertRulesConfig | None = None,
    alert_config_path: Path | str | None = None,
) -> FactPack:
    """単一募集回（scope_type='term'）の FactPack を生成する。"""
    init_db(db_path)
    ref_date = _resolve_ref_date(db_path, reference_date)
    resolved_cfg = alert_config if alert_config is not None else load_alert_config(alert_config_path)
    master_df = load_course_master(db_path)
    progress_df, curve_model = run_progress_analysis(db_path=db_path, reference_date=ref_date)
    matched = progress_df[progress_df["term_id"] == str(term_id)]
    if matched.empty:
        raise ValueError(f"指定された募集回が見つかりません: {term_id}")
    term_row = matched.iloc[0]

    forecast_res = run_forecast_analysis(db_path=db_path, reference_date=ref_date)
    unack_total, unack_critical = load_unacknowledged_alerts_up_to_date(
        db_path, ref_date, term_id=str(term_id)
    )
    comp_ch, comp_ov = load_completed_funnel_benchmarks(db_path, reference_date=ref_date)

    bundle, raw_facts = analyze_term_bundle(
        db_path=db_path,
        term_row=term_row,
        master_df=master_df,
        curve_model=curve_model,
        reference_date=ref_date,
        forecast_res=forecast_res.by_term_id.get(str(term_id)),
        alert_config=resolved_cfg,
        unack_critical_alerts=unack_critical,
        completed_ch_bench=comp_ch,
        completed_ov_bench=comp_ov,
        include_comparison=True,
    )
    return finalize_term_fact_pack(
        bundle,
        raw_facts,
        reference_date=ref_date,
        has_unacknowledged_alerts=unack_total > 0,
    )


def build_fact_pack(
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    scope_type: str = SCOPE_OVERALL,
    scope_key: str = OVERALL_SCOPE_KEY,
    reference_date: str | None = None,
    alert_config: AlertRulesConfig | None = None,
    alert_config_path: Path | str | None = None,
) -> FactPack:
    """scope_type に応じて全体または講座別の FactPack を生成する統一ファサード。"""
    if scope_type == SCOPE_OVERALL:
        return build_overall_fact_pack(
            db_path=db_path,
            reference_date=reference_date,
            alert_config=alert_config,
            alert_config_path=alert_config_path,
        )
    if scope_type == SCOPE_TERM:
        return build_term_fact_pack(
            db_path=db_path,
            term_id=scope_key,
            reference_date=reference_date,
            alert_config=alert_config,
            alert_config_path=alert_config_path,
        )
    raise ValueError(f"不正な scope_type です: {scope_type}")
