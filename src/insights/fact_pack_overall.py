"""全体ブリーフィング（scope_type='overall'）の Fact Pack 生成ロジック。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.alerts.models import AlertEvent, AlertRulesConfig
from src.analytics.constants import STATUS_DELAYED, STATUS_ON_TRACK, STATUS_WARNING
from src.analytics.forecast.models import ForecastAnalysisResult
from src.analytics.formatters import (
    fmt_int,
    fmt_jpy,
    fmt_pct,
    fmt_signed_int,
    fmt_signed_jpy,
    fmt_signed_pct,
    fmt_signed_pct_pt,
)
from src.analytics.progress import ReferenceCurveModel
from src.insights.fact_pack_helpers import (
    build_stale_source_facts,
    detect_stale_sources,
    direction_from_delta,
    finalize_fact_pack,
    make_fact,
    max_severity,
    unacknowledged_history_to_fact,
)
from src.insights.fact_pack_term import TermAnalysisBundle, analyze_term_bundle
from src.insights.models import (
    BADGE_SHORT_ACTUAL,
    BADGE_SHORT_GA4,
    CATEGORY_AD_CPA,
    CATEGORY_CHANNEL_WOW,
    CATEGORY_DATA_QUALITY,
    CATEGORY_FORECAST,
    CATEGORY_FUNNEL,
    CATEGORY_PROGRESS,
    COMPARISON_WOW_7D,
    FACT_STATUS_OK,
    FACT_STATUS_SUSPENDED,
    FactItem,
    FactPack,
    KIND_DIAGNOSIS,
    KIND_FACT,
    OVERALL_SCOPE_KEY,
    SCOPE_OVERALL,
    SEVERITY_DANGER,
    SEVERITY_INFO,
    SEVERITY_WARNING,
    SOURCE_LABELS,
)
from src.insights.transitions import build_overall_allowed_transitions
from src.insights.wow_metrics import compute_overall_wow
from src.insights.wow_models import OverallWoWGroup, OverallWoWResult


def _format_cohort_note(group: OverallWoWGroup) -> str:
    """全体前週比の対象講座数・除外講座数・除外理由を簡潔に整形する。"""
    inc_cnt, exc_cnt = len(group.included_term_ids), len(group.excluded_terms)
    if exc_cnt == 0:
        return f"同一比較対象 {inc_cnt}講座（除外 0講座）"
    reasons = "・".join(f"{e.term_id}:{e.reason}" for e in group.excluded_terms[:3])
    if exc_cnt > 3:
        reasons += f" ほか{exc_cnt - 3}件"
    return f"同一比較対象 {inc_cnt}講座・除外 {exc_cnt}講座（{reasons}）"


def _collect_overall_wow_facts(ov_wow: OverallWoWResult) -> list[FactItem]:
    facts: list[FactItem] = []

    g_apps = ov_wow.apps
    win = g_apps.window
    cohort_apps = _format_cohort_note(g_apps)
    if g_apps.metric.status == FACT_STATUS_OK and win is not None:
        facts.append(
            make_fact(
                category=CATEGORY_CHANNEL_WOW,
                kind=KIND_FACT,
                term_id=None,
                course_name=None,
                scope_label=f"募集中{len(g_apps.included_term_ids)}講座合計（同一集合）",
                metric_name="全体 申込実数 前週比（7日対比）",
                metric_badge=BADGE_SHORT_ACTUAL,
                period_start=win.recent_start,
                period_end=win.recent_end,
                baseline_start=win.prev_start,
                baseline_end=win.prev_end,
                comparison_mode=COMPARISON_WOW_7D,
                days_available=14,
                numeric_value=g_apps.metric.recent_value,
                unit="count",
                direction=direction_from_delta(g_apps.metric.diff),
                priority=3,
                rendered_text=(
                    f"全体前週比（申込実数・{cohort_apps}）は直近7日 {fmt_int(g_apps.metric.recent_value)}件で"
                    f"直前7日比 {fmt_signed_int(g_apps.metric.diff)}件（{fmt_signed_pct(g_apps.metric.change_pct)}）"
                ),
            )
        )
    elif ov_wow.active_term_count > 0:
        facts.append(
            make_fact(
                category=CATEGORY_DATA_QUALITY,
                kind=KIND_DIAGNOSIS,
                term_id=None,
                course_name=None,
                scope_label="募集中講座全体",
                metric_name="全体 申込実数 前週比（保留）",
                metric_badge=BADGE_SHORT_ACTUAL,
                period_start=win.recent_start if win else None,
                period_end=win.recent_end if win else None,
                baseline_start=win.prev_start if win else None,
                baseline_end=win.prev_end if win else None,
                comparison_mode=COMPARISON_WOW_7D,
                priority=2,
                rendered_text=f"全体前週比（申込実数）は比較保留（{cohort_apps}）",
                status=FACT_STATUS_SUSPENDED,
                suspended_reason=g_apps.metric.suspended_reason,
            )
        )

    g_ga4 = ov_wow.ga4_sessions
    cohort_ga4 = _format_cohort_note(g_ga4)
    if g_ga4.metric.status == FACT_STATUS_OK and g_ga4.window is not None:
        rate_parts: list[str] = []
        fs, sc = g_ga4.extra_rates.get("form_start_rate"), g_ga4.extra_rates.get("submit_completion_rate")
        if fs and fs.status == FACT_STATUS_OK:
            rate_parts.append(f"①フォーム遷移率 {fmt_pct(fs.recent_rate)}（前週比 {fmt_signed_pct_pt(fs.diff_pt)}）")
        if sc and sc.status == FACT_STATUS_OK:
            rate_parts.append(f"②申込完了率 {fmt_pct(sc.recent_rate)}（前週比 {fmt_signed_pct_pt(sc.diff_pt)}）")
        suffix = f"、{'・'.join(rate_parts)}" if rate_parts else ""
        facts.append(
            make_fact(
                category=CATEGORY_CHANNEL_WOW,
                kind=KIND_FACT,
                term_id=None,
                course_name=None,
                scope_label=f"募集中{len(g_ga4.included_term_ids)}講座合計（同一集合）",
                metric_name="全体 GA4 セッション・CVR 前週比（7日対比）",
                metric_badge=BADGE_SHORT_GA4,
                period_start=g_ga4.window.recent_start,
                period_end=g_ga4.window.recent_end,
                baseline_start=g_ga4.window.prev_start,
                baseline_end=g_ga4.window.prev_end,
                comparison_mode=COMPARISON_WOW_7D,
                days_available=14,
                numeric_value=g_ga4.metric.recent_value,
                unit="count",
                direction=direction_from_delta(g_ga4.metric.diff),
                priority=3,
                rendered_text=(
                    f"全体前週比（GA4セッション・{cohort_ga4}）は直近7日 {fmt_int(g_ga4.metric.recent_value)}件"
                    f"（前週比 {fmt_signed_int(g_ga4.metric.diff)}件／{fmt_signed_pct(g_ga4.metric.change_pct)}）{suffix}"
                ),
            )
        )
    elif ov_wow.active_term_count > 0:
        facts.append(
            make_fact(
                category=CATEGORY_DATA_QUALITY,
                kind=KIND_DIAGNOSIS,
                term_id=None,
                course_name=None,
                scope_label="募集中講座全体",
                metric_name="全体 GA4 前週比（保留）",
                metric_badge=BADGE_SHORT_GA4,
                comparison_mode=COMPARISON_WOW_7D,
                priority=3,
                rendered_text=f"全体前週比（GA4セッション・CVR）は比較保留（{cohort_ga4}）",
                status=FACT_STATUS_SUSPENDED,
                suspended_reason=g_ga4.metric.suspended_reason,
            )
        )

    # 3. 全体 広告費 前週比（母集団を CPA と分離して明記）
    g_cost, g_cpa = ov_wow.ads_cost, ov_wow.ads_cpa
    cohort_cost = _format_cohort_note(g_cost)
    if g_cost.metric.status == FACT_STATUS_OK and g_cost.window is not None:
        facts.append(
            make_fact(
                category=CATEGORY_AD_CPA,
                kind=KIND_FACT,
                term_id=None,
                course_name=None,
                scope_label=f"募集中{len(g_cost.included_term_ids)}講座合計（同一集合）",
                metric_name="全体 広告費 前週比（7日対比）",
                metric_badge=BADGE_SHORT_ACTUAL,
                period_start=g_cost.window.recent_start,
                period_end=g_cost.window.recent_end,
                baseline_start=g_cost.window.prev_start,
                baseline_end=g_cost.window.prev_end,
                comparison_mode=COMPARISON_WOW_7D,
                days_available=14,
                numeric_value=g_cost.metric.recent_value,
                unit="jpy",
                direction=direction_from_delta(g_cost.metric.diff),
                priority=3,
                rendered_text=(
                    f"全体前週比（広告費・{cohort_cost}）は直近7日 {fmt_jpy(g_cost.metric.recent_value)}"
                    f"（前週比 {fmt_signed_jpy(g_cost.metric.diff)}／{fmt_signed_pct(g_cost.metric.change_pct)}）"
                ),
            )
        )
    elif ov_wow.active_term_count > 0 and (g_cost.excluded_terms or g_cost.metric.status == FACT_STATUS_SUSPENDED):
        reason = g_cost.metric.suspended_reason or cohort_cost
        facts.append(
            make_fact(
                category=CATEGORY_DATA_QUALITY,
                kind=KIND_DIAGNOSIS,
                term_id=None,
                course_name=None,
                scope_label="募集中講座全体",
                metric_name="全体 広告費 前週比（保留）",
                metric_badge=BADGE_SHORT_ACTUAL,
                comparison_mode=COMPARISON_WOW_7D,
                priority=3,
                rendered_text=f"全体前週比（広告費・{cohort_cost}）は比較保留（{reason}）",
                status=FACT_STATUS_SUSPENDED,
                suspended_reason=g_cost.metric.suspended_reason,
            )
        )

    # 4. 全体 有料主指標 CPA 前週比（広告費と独立した母集団・除外理由を明記）
    cohort_cpa = _format_cohort_note(g_cpa)
    if g_cpa.metric.status == FACT_STATUS_OK and g_cpa.window is not None:
        facts.append(
            make_fact(
                category=CATEGORY_AD_CPA,
                kind=KIND_FACT,
                term_id=None,
                course_name=None,
                scope_label=f"募集中{len(g_cpa.included_term_ids)}講座合計（同一集合）",
                metric_name="全体 有料主指標CPA 前週比（7日対比）",
                metric_badge=BADGE_SHORT_GA4,
                period_start=g_cpa.window.recent_start,
                period_end=g_cpa.window.recent_end,
                baseline_start=g_cpa.window.prev_start,
                baseline_end=g_cpa.window.prev_end,
                comparison_mode=COMPARISON_WOW_7D,
                days_available=14,
                numeric_value=g_cpa.metric.recent_value,
                unit="jpy",
                direction=direction_from_delta(g_cpa.metric.diff),
                priority=3,
                rendered_text=(
                    f"全体前週比（有料主指標CPA・{cohort_cpa}）は直近7日 {fmt_jpy(g_cpa.metric.recent_value)}"
                    f"（前週比 {fmt_signed_jpy(g_cpa.metric.diff)}／{fmt_signed_pct(g_cpa.metric.change_pct)}）"
                ),
            )
        )
    elif ov_wow.active_term_count > 0 and (g_cpa.excluded_terms or g_cpa.metric.status == FACT_STATUS_SUSPENDED):
        reason = g_cpa.metric.suspended_reason or cohort_cpa
        facts.append(
            make_fact(
                category=CATEGORY_DATA_QUALITY,
                kind=KIND_DIAGNOSIS,
                term_id=None,
                course_name=None,
                scope_label="募集中講座全体",
                metric_name="全体 有料主指標CPA 前週比（保留）",
                metric_badge=BADGE_SHORT_GA4,
                comparison_mode=COMPARISON_WOW_7D,
                priority=3,
                rendered_text=f"全体前週比（有料主指標CPA・{cohort_cpa}）は比較保留（{reason}）",
                status=FACT_STATUS_SUSPENDED,
                suspended_reason=g_cpa.metric.suspended_reason,
            )
        )
    return facts


def _wow_group_meta(group: OverallWoWGroup) -> dict[str, Any]:
    return {
        "included_term_ids": list(group.included_term_ids),
        "excluded_terms": [
            {"term_id": e.term_id, "course_name": e.course_name, "reason": e.reason}
            for e in group.excluded_terms
        ],
    }


def build_overall_fact_pack_from_context(
    *,
    db_path: Path | str,
    reference_date: str,
    progress_df: pd.DataFrame,
    master_df: pd.DataFrame,
    curve_model: ReferenceCurveModel,
    forecast_result: ForecastAnalysisResult | None,
    alert_config: AlertRulesConfig,
    source_max_dates: dict[str, str | None],
    unacknowledged_count: int,
    unack_critical_alerts: list[dict[str, Any]] | None = None,
    completed_ch_bench: pd.DataFrame | None = None,
    completed_ov_bench: pd.DataFrame | None = None,
) -> FactPack:
    """全体ブリーフィング（scope_type='overall'）の FactPack を構築する。"""
    active_df = progress_df[progress_df["term_state"] == "募集中"].reset_index(drop=True)
    raw_facts: list[FactItem] = []
    sev = SEVERITY_INFO

    has_any_ads = (not active_df.empty) and bool(
        (active_df["ad_budget_jpy"].fillna(0) > 0).any()
        or (active_df["actual_ad_cost_jpy"].fillna(0) > 0).any()
        or active_df["ad_cost_is_missing"].fillna(False).any()
    )
    stale_sources = (
        detect_stale_sources(source_max_dates, reference_date, expect_ads=has_any_ads)
        if not active_df.empty
        else ()
    )
    if stale_sources:
        sev = max_severity(sev, SEVERITY_WARNING)
        raw_facts.extend(
            build_stale_source_facts(
                source_max_dates, stale_sources, reference_date,
                term_id=None, course_name=None, scope_label="全講座共通",
            )
        )

    if active_df.empty:
        ended_df = progress_df[progress_df["term_state"] == "終了"].reset_index(drop=True)
        raw_facts.append(
            make_fact(
                category=CATEGORY_PROGRESS,
                kind=KIND_FACT,
                term_id=None,
                course_name=None,
                scope_label="全講座全体",
                metric_name="募集中講座数",
                metric_badge=BADGE_SHORT_ACTUAL,
                period_end=reference_date,
                numeric_value=0.0,
                unit="count",
                priority=1,
                must_mention=True,
                rendered_text=f"基準日 {reference_date} 時点で募集中の講座は 0件（募集終了済み {len(ended_df)}件）",
            )
        )
        for rec in (unack_critical_alerts or []):
            raw_facts.append(unacknowledged_history_to_fact(rec))
            sev = max_severity(sev, SEVERITY_DANGER)
        transitions = build_overall_allowed_transitions(
            [], has_any_alerts=bool(unack_critical_alerts),
            has_unacknowledged_alerts=unacknowledged_count > 0,
            has_data_issues=bool(stale_sources),
        )
        return finalize_fact_pack(
            scope_type=SCOPE_OVERALL,
            scope_key=OVERALL_SCOPE_KEY,
            scope_title="全体ブリーフィング",
            reference_date=reference_date,
            source_max_dates=source_max_dates,
            stale_sources=stale_sources,
            recommended_severity=sev,
            raw_facts=raw_facts,
            allowed_transitions=transitions,
            metadata={
                "active_term_count": 0,
                "ended_term_count": len(ended_df),
                "alert_count": 0,
                "unacknowledged_alert_count": unacknowledged_count,
            },
        )

    fc_map = forecast_result.by_term_id if forecast_result is not None else {}
    bundles: list[TermAnalysisBundle] = []
    term_facts_map: dict[str, list[FactItem]] = {}
    all_alerts: list[AlertEvent] = []
    for _, row in active_df.iterrows():
        tid = str(row["term_id"])
        bundle, t_facts = analyze_term_bundle(
            db_path=db_path,
            term_row=row,
            master_df=master_df,
            curve_model=curve_model,
            reference_date=reference_date,
            forecast_res=fc_map.get(tid),
            alert_config=alert_config,
            unack_critical_alerts=unack_critical_alerts,
            completed_ch_bench=completed_ch_bench,
            completed_ov_bench=completed_ov_bench,
            include_comparison=False,
        )
        bundles.append(bundle)
        term_facts_map[tid] = t_facts
        all_alerts.extend(bundle.term_alerts)
        sev = max_severity(sev, bundle.recommended_severity)

    # 募集中以外（終了回等）に残存する未確認緊急アラートも重複排除で反映
    active_tids = {b.term_id for b in bundles}
    detected_fps = {ev.fingerprint for ev in all_alerts}
    for rec in (unack_critical_alerts or []):
        if str(rec.get("term_id")) not in active_tids and str(rec.get("fingerprint")) not in detected_fps:
            raw_facts.append(unacknowledged_history_to_fact(rec))
            sev = max_severity(sev, SEVERITY_DANGER)

    # 鮮度保留・欠損・未取得を含む正確なステータス内訳（合計 == 募集中件数）
    delayed_cnt = sum(1 for b in bundles if b.effective_progress_status == STATUS_DELAYED)
    warn_cnt = sum(1 for b in bundles if b.effective_progress_status == STATUS_WARNING)
    ok_cnt = sum(1 for b in bundles if b.effective_progress_status == STATUS_ON_TRACK)
    pending_cnt = len(bundles) - (delayed_cnt + warn_cnt + ok_cnt)
    pending_suffix = f"・判定保留/未取得 {pending_cnt}件" if pending_cnt > 0 else ""
    raw_facts.append(
        make_fact(
            category=CATEGORY_PROGRESS,
            kind=KIND_FACT,
            term_id=None,
            course_name=None,
            scope_label=f"募集中{len(bundles)}講座",
            metric_name="募集中講座ステータス内訳",
            metric_badge=BADGE_SHORT_ACTUAL,
            period_end=reference_date,
            numeric_value=float(len(bundles)),
            unit="count",
            priority=2 if (delayed_cnt > 0 or pending_cnt > 0) else 3,
            rendered_text=(
                f"基準日 {reference_date} 時点の募集中講座は {len(bundles)}件"
                f"（遅れ {delayed_cnt}件・要注意 {warn_cnt}件・順調 {ok_cnt}件{pending_suffix}）"
            ),
        )
    )

    global_stale_metric_names = {f"{SOURCE_LABELS.get(k, k)}の最新日鮮度" for k in stale_sources}
    for idx, bundle in enumerate(bundles):
        for f in term_facts_map[bundle.term_id]:
            if f.metric_name in global_stale_metric_names:
                continue
            if f.priority <= 2 or f.category in (CATEGORY_PROGRESS, CATEGORY_FORECAST):
                raw_facts.append(f)
            elif idx == 0 and f.category in (CATEGORY_CHANNEL_WOW, CATEGORY_AD_CPA, CATEGORY_FUNNEL) and f.priority <= 4:
                raw_facts.append(f)

    ov_wow = compute_overall_wow([b.wow for b in bundles if b.wow is not None], reference_date)
    raw_facts.extend(_collect_overall_wow_facts(ov_wow))

    has_data_issues = bool(stale_sources) or any(b.transition_ctx.has_data_issues for b in bundles)
    transitions = build_overall_allowed_transitions(
        [b.transition_ctx for b in bundles],
        has_any_alerts=bool(all_alerts) or bool(unack_critical_alerts),
        has_unacknowledged_alerts=unacknowledged_count > 0,
        has_data_issues=has_data_issues,
    )
    metadata: dict[str, Any] = {
        "active_term_count": len(bundles),
        "active_term_ids": [b.term_id for b in bundles],
        "delayed_count": delayed_cnt,
        "warning_count": warn_cnt,
        "on_track_count": ok_cnt,
        "pending_count": pending_cnt,
        "alert_count": len(all_alerts),
        "unacknowledged_alert_count": unacknowledged_count,
        "overall_wow_apps": _wow_group_meta(ov_wow.apps),
        "overall_wow_ga4": _wow_group_meta(ov_wow.ga4_sessions),
        "overall_wow_ads": _wow_group_meta(ov_wow.ads_cost),
        "overall_wow_ads_cpa": _wow_group_meta(ov_wow.ads_cpa),
    }
    return finalize_fact_pack(
        scope_type=SCOPE_OVERALL,
        scope_key=OVERALL_SCOPE_KEY,
        scope_title="全体ブリーフィング",
        reference_date=reference_date,
        source_max_dates=source_max_dates,
        stale_sources=stale_sources,
        recommended_severity=sev,
        raw_facts=raw_facts,
        allowed_transitions=transitions,
        metadata=metadata,
    )
