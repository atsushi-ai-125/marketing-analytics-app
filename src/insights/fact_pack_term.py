"""講座別インサイト（scope_type='term'）の分析統合・Fact Pack 構築。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.alerts.detectors import detect_term_alerts_with_coverage
from src.alerts.models import (
    AlertEvent,
    AlertRulesConfig,
    RULE_CPA_SPIKE,
    RULE_CVR_DROP,
    RULE_PACE_DEVIATION,
    SEVERITY_CRITICAL,
)
from src.analytics.channel_metrics.models import DashboardAnalysisResult
from src.analytics.constants import PAID_CHANNELS
from src.analytics.forecast.models import TermForecastResult
from src.analytics.funnel import compute_funnel_volume_context
from src.analytics.progress import ReferenceCurveModel
from src.analytics.service import (
    FunnelConclusion,
    evaluate_funnel_conclusion,
    run_dashboard_analysis,
    run_funnel_auxiliary_analysis,
    run_term_comparison_analysis,
)
from src.analytics.term_comparison import TermComparisonResult, list_previous_terms
from src.db.repository import load_applications_daily, load_term_source_max_dates
from src.insights.collectors_channels import (
    collect_period_channel_and_comparison_facts,
    collect_wow_facts,
)
from src.insights.collectors_core import (
    collect_forecast_facts,
    collect_funnel_facts,
    collect_progress_facts,
)
from src.insights.fact_pack_helpers import (
    alert_event_to_fact,
    build_stale_source_facts,
    detect_stale_sources,
    finalize_fact_pack,
    max_severity,
    unacknowledged_history_to_fact,
)
from src.insights.models import (
    FactItem,
    FactPack,
    SCOPE_TERM,
    SEVERITY_DANGER,
    SEVERITY_WARNING,
)
from src.insights.transitions import TermTransitionContext, build_term_allowed_transitions
from src.insights.wow_metrics import compute_term_wow
from src.insights.wow_models import TermWoWResult


@dataclass(frozen=True)
class TermAnalysisBundle:
    """1 募集回分のヘッドレス分析結果（全体・講座別 Fact Pack で共用）。"""

    term_id: str
    course_name: str
    term_state: str
    eff_end: str
    effective_progress_status: str
    progress_row: pd.Series
    source_max_dates: dict[str, str | None]
    stale_sources: tuple[str, ...]
    dash_res: DashboardAnalysisResult | None
    funnel_conclusion: FunnelConclusion | None
    volume_ratio: float | None
    recent_7d_sessions: float | None
    req_daily_sessions_est: float | None
    forecast_res: TermForecastResult | None
    comparison_res: TermComparisonResult | None
    wow: TermWoWResult | None
    term_alerts: tuple[AlertEvent, ...]
    has_previous_term: bool
    recommended_severity: str
    transition_ctx: TermTransitionContext


def _is_alert_suppressed_by_stale(ev: AlertEvent, stale_set: set[str]) -> bool:
    """依存データソースが鮮度遅れのアラートを保留対象として判定する。"""
    if ev.rule_id == RULE_PACE_DEVIATION:
        return "applications" in stale_set
    if ev.rule_id == RULE_CVR_DROP:
        return "ga4" in stale_set
    if ev.rule_id == RULE_CPA_SPIKE:
        if "ads" in stale_set:
            return True
        return ev.scope_key != "budget_overrun" and ("ga4" in stale_set)
    return False


def _evaluate_alerts_for_term(
    *,
    dash_res: DashboardAnalysisResult,
    term_row: pd.Series,
    curve_model: ReferenceCurveModel,
    reference_date: str,
    alert_config: AlertRulesConfig,
    stale_sources: tuple[str, ...] = (),
) -> list[AlertEvent]:
    """既存 O-1 ルール設定（active_terms_only 準拠）で 1 募集回のアラートを評価する（鮮度遅れ依存は保留）。"""
    term_state = str(term_row["term_state"])
    if alert_config.general.active_terms_only and term_state != "募集中":
        return []
    if term_state == "募集前":
        return []
    events, _ = detect_term_alerts_with_coverage(
        dash_res,
        term_row,
        curve_model,
        reference_date=reference_date,
        config=alert_config,
    )
    stale_set = set(stale_sources)
    filtered = [ev for ev in events if not _is_alert_suppressed_by_stale(ev, stale_set)]
    filtered.sort(key=lambda e: (-e.severity_rank, e.term_id, e.rule_id, e.scope_key))
    return filtered


def _has_actuals_in_dates(dash_res: DashboardAnalysisResult, target_dates: frozenset[str]) -> bool:
    """指定日付集合内に GA4 または広告の実績が 1 件以上存在するかを判定する。"""
    ch_df = dash_res.channel_daily_df
    if not ch_df.empty:
        in_ch = ch_df[ch_df["date"].isin(target_dates) & ch_df["sessions"].notna()]
        if not in_ch.empty:
            return True
    plat_df = dash_res.platform_daily_df
    if not plat_df.empty:
        in_pl = plat_df[plat_df["date"].isin(target_dates) & (~plat_df["is_ad_missing"])]
        if not in_pl.empty:
            return True
    return False


def analyze_term_bundle(
    *,
    db_path: Path | str,
    term_row: pd.Series,
    master_df: pd.DataFrame,
    curve_model: ReferenceCurveModel,
    reference_date: str,
    forecast_res: TermForecastResult | None,
    alert_config: AlertRulesConfig,
    unack_critical_alerts: list[dict[str, Any]] | None = None,
    completed_ch_bench: pd.DataFrame | None = None,
    completed_ov_bench: pd.DataFrame | None = None,
    include_comparison: bool = True,
) -> tuple[TermAnalysisBundle, list[FactItem]]:
    """単一募集回をヘッドレス分析し、TermAnalysisBundle と生 FactItem リストを返す。"""
    term_id = str(term_row["term_id"])
    course_id = str(term_row["course_id"])
    course_name = str(term_row["course_name"])
    lp = str(term_row["landing_page"])
    rec_start = str(term_row["recruitment_start"])
    rec_end = str(term_row["recruitment_end"])
    term_state = str(term_row["term_state"])
    eff_end = min(rec_end, reference_date)
    label = f"{course_name}（{term_id}）"
    has_prev = not list_previous_terms(master_df, term_id).empty

    raw_src = (
        load_term_source_max_dates(
            db_path,
            course_id=course_id,
            term_id=term_id,
            landing_page=lp,
            start_date=rec_start,
            end_date=eff_end,
        )
        if term_state != "募集前"
        else {"apps_max_date": None, "ga4_max_date": None, "ads_max_date": None}
    )
    source_max_dates: dict[str, str | None] = {
        "applications": raw_src["apps_max_date"],
        "ga4": raw_src["ga4_max_date"],
        "ads": raw_src["ads_max_date"],
    }

    if term_state == "募集前":
        facts, sev, eff_status = collect_progress_facts(term_row, eff_end)
        t_ctx = TermTransitionContext(
            term_id=term_id,
            course_name=course_name,
            term_state=term_state,
            start_date=rec_start,
            end_date=rec_end,
            has_ga4_data=False,
            has_ads_data=False,
            has_previous_term=has_prev,
            has_alerts=False,
            has_data_issues=False,
        )
        return (
            TermAnalysisBundle(
                term_id, course_name, term_state, eff_end, eff_status, term_row, source_max_dates, (),
                None, None, None, None, None, forecast_res, None, None, (), has_prev, sev, t_ctx,
            ),
            facts,
        )

    # 鮮度判定を先行させ、古いソースに依存する確定判定・アラート・集客診断を保留する
    dash_res = run_dashboard_analysis(
        db_path=db_path,
        term_id=term_id,
        start_date=rec_start,
        end_date=eff_end,
        selected_channels=None,
        reference_date=reference_date,
    )
    has_paid_ga4 = (
        (not dash_res.channel_summary_df.empty)
        and any(ch in PAID_CHANNELS for ch in dash_res.channel_summary_df["channel_group"].tolist())
    )
    expect_ads = (
        (not dash_res.platform_daily_df.empty)
        or bool(dash_res.missing_ads.all_affected_dates)
        or bool(term_row.get("ad_cost_is_missing", False))
        or (int(term_row.get("ad_budget_jpy", 0) or 0) > 0 and has_paid_ga4)
    )
    stale_sources = detect_stale_sources(source_max_dates, eff_end, expect_ads=expect_ads)
    stale_set = set(stale_sources)

    facts, sev, eff_status = collect_progress_facts(term_row, eff_end, stale_sources=stale_sources)
    fc_facts, fc_sev = collect_forecast_facts(forecast_res, apps_stale=("applications" in stale_set))
    facts.extend(fc_facts)
    sev = max_severity(sev, fc_sev)

    if stale_sources:
        sev = max_severity(sev, SEVERITY_WARNING)
        facts.extend(
            build_stale_source_facts(
                source_max_dates, stale_sources, eff_end,
                term_id=term_id, course_name=course_name, scope_label=label,
            )
        )

    term_alerts = _evaluate_alerts_for_term(
        dash_res=dash_res,
        term_row=term_row,
        curve_model=curve_model,
        reference_date=reference_date,
        alert_config=alert_config,
        stale_sources=stale_sources,
    )
    detected_fps = {ev.fingerprint for ev in term_alerts}
    for ev in term_alerts:
        facts.append(alert_event_to_fact(ev))
        sev = max_severity(sev, SEVERITY_DANGER if ev.severity == SEVERITY_CRITICAL else SEVERITY_WARNING)

    # 当日検知に含まれない過去の未確認緊急アラートを fingerprint 重複排除で Priority 1 反映
    unack_crit_for_term = [
        rec
        for rec in (unack_critical_alerts or [])
        if str(rec.get("term_id")) == term_id and str(rec.get("fingerprint")) not in detected_fps
    ]
    for rec in unack_crit_for_term:
        facts.append(unacknowledged_history_to_fact(rec))
        sev = max_severity(sev, SEVERITY_DANGER)

    aux = run_funnel_auxiliary_analysis(
        db_path=db_path,
        term_id=term_id,
        reference_date=reference_date,
        completed_channel_summaries=completed_ch_bench,
        completed_overall_summaries=completed_ov_bench,
    )
    vol_ctx = compute_funnel_volume_context(
        term_id=term_id,
        selected_period_total_sessions=dash_res.overall.total_sessions,
        selected_period_ga4_days=dash_res.overall.ga4_active_days,
        term_all_ch_daily_sessions_df=aux["term_all_ch_daily_sessions"],  # type: ignore[arg-type]
        term_overall_actual_cvr=aux["term_overall_actual_cvr"],  # type: ignore[arg-type]
        progress_row=term_row,
        completed_overall_summaries_df=aux["completed_overall_summaries"],  # type: ignore[arg-type]
        reference_date=reference_date,
        term_recruitment_end=rec_end,
    )
    all_chs = dash_res.channel_summary_df["channel_group"].tolist() if not dash_res.channel_summary_df.empty else []
    funnel_conc = evaluate_funnel_conclusion(
        res=dash_res, volume_ctx=vol_ctx, course_name=course_name,
        selected_channels=all_chs, hide_unassigned=True,
    )
    f_facts, f_sev, funnel_focus = collect_funnel_facts(
        term_id=term_id,
        course_name=course_name,
        dash_res=dash_res,
        funnel_conclusion=funnel_conc,
        volume_ratio=vol_ctx.daily_session_sufficiency_ratio,
        recent_7d_sessions=vol_ctx.recent_7d_daily_sessions,
        req_daily_sessions_est=vol_ctx.required_daily_sessions_estimate,
        is_active=(term_state == "募集中"),
        ga4_stale=("ga4" in stale_set),
        apps_stale=("applications" in stale_set),
    )
    facts.extend(f_facts)
    sev = max_severity(sev, f_sev)

    apps_df = load_applications_daily(db_path, term_id=term_id, start_date=rec_start, end_date=eff_end)
    if not apps_df.empty and "course_id" in apps_df.columns:
        apps_df = apps_df[apps_df["course_id"] == course_id].copy()
    wow = compute_term_wow(
        term_id=term_id,
        course_name=course_name,
        recruitment_start=rec_start,
        recruitment_end=rec_end,
        reference_date=reference_date,
        source_max_dates=source_max_dates,
        apps_df=apps_df,
        dash_res=dash_res,
    )
    wow_facts, focus_chs = collect_wow_facts(wow)
    facts.extend(wow_facts)

    comp_res: TermComparisonResult | None = None
    if include_comparison and has_prev:
        comp_res = run_term_comparison_analysis(
            db_path=db_path, term_id=term_id, reference_date=reference_date, curve_model=curve_model
        )
    facts.extend(
        collect_period_channel_and_comparison_facts(
            term_id=term_id, course_name=course_name, dash_res=dash_res, comparison_res=comp_res
        )
    )

    elapsed_days = int(term_row.get("elapsed_days", 0) or 0)
    has_ga4_gap = (
        (dash_res.overall.has_ga4_data and dash_res.overall.ga4_active_days < elapsed_days)
        or (not dash_res.channel_daily_df.empty and bool(dash_res.channel_daily_df["is_ga4_missing"].any()))
        or bool(dash_res.calendar_gap_dates)
    )
    has_data_issues = (
        bool(stale_sources)
        or bool(dash_res.missing_ads.all_affected_dates)
        or bool(term_row.get("apps_missing_days", 0))
        or bool(term_row.get("apps_no_data", False))
        or (not dash_res.overall.has_ga4_data)
        or has_ga4_gap
    )
    dash_focus_period = (
        (wow.window.prev_start, wow.window.recent_end)
        if wow.window.has_full_14d and _has_actuals_in_dates(dash_res, wow.window.all_14_dates)
        else None
    )
    t_ctx = TermTransitionContext(
        term_id=term_id,
        course_name=course_name,
        term_state=term_state,
        start_date=rec_start,
        end_date=eff_end,
        has_ga4_data=dash_res.overall.has_ga4_data,
        has_ads_data=(not dash_res.platform_daily_df.empty),
        has_previous_term=has_prev,
        has_alerts=bool(term_alerts) or bool(unack_crit_for_term),
        has_data_issues=has_data_issues,
        focus_channels=tuple(dict.fromkeys(focus_chs)),
        focus_period=dash_focus_period,
        funnel_focus_period=funnel_focus,
    )
    bundle = TermAnalysisBundle(
        term_id, course_name, term_state, eff_end, eff_status, term_row, source_max_dates, stale_sources,
        dash_res, funnel_conc, vol_ctx.daily_session_sufficiency_ratio,
        vol_ctx.recent_7d_daily_sessions, vol_ctx.required_daily_sessions_estimate,
        forecast_res, comp_res, wow, tuple(term_alerts), has_prev, sev, t_ctx,
    )
    return bundle, facts


def finalize_term_fact_pack(
    bundle: TermAnalysisBundle,
    raw_facts: list[FactItem],
    *,
    reference_date: str,
    has_unacknowledged_alerts: bool,
) -> FactPack:
    """TermAnalysisBundle から講座別 FactPack を完成させる。"""
    transitions = build_term_allowed_transitions(
        bundle.transition_ctx,
        has_unacknowledged_alerts=has_unacknowledged_alerts,
    )
    metadata: dict[str, Any] = {
        "term_id": bundle.term_id,
        "course_name": bundle.course_name,
        "term_state": bundle.term_state,
        "eff_end": bundle.eff_end,
        "has_previous_term": bundle.has_previous_term,
        "alert_count": len(bundle.term_alerts),
    }
    return finalize_fact_pack(
        scope_type=SCOPE_TERM,
        scope_key=bundle.term_id,
        scope_title=f"{bundle.course_name}（{bundle.term_id}）",
        reference_date=reference_date,
        source_max_dates=bundle.source_max_dates,
        stale_sources=bundle.stale_sources,
        recommended_severity=bundle.recommended_severity,
        raw_facts=raw_facts,
        allowed_transitions=transitions,
        metadata=metadata,
    )
