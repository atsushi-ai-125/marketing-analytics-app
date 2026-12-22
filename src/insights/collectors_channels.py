"""講座別 Fact Pack コレクター（前週比・期間チャネル・媒体 CPA・前回募集比較）。"""

from __future__ import annotations

import pandas as pd

from src.analytics.channel_metrics.models import DashboardAnalysisResult
from src.analytics.formatters import (
    fmt_int,
    fmt_jpy,
    fmt_pct,
    fmt_signed_int,
    fmt_signed_jpy,
    fmt_signed_pct,
    fmt_signed_pct_pt,
)
from src.analytics.term_comparison import TermComparisonResult
from src.insights.fact_pack_helpers import direction_from_delta, make_fact
from src.insights.models import (
    BADGE_SHORT_ACTUAL,
    BADGE_SHORT_ACTUAL_X_GA4,
    BADGE_SHORT_GA4,
    BADGE_SHORT_PLATFORM,
    CATEGORY_AD_CPA,
    CATEGORY_CHANNEL_WOW,
    CATEGORY_COMPARISON,
    CATEGORY_DATA_QUALITY,
    CATEGORY_FUNNEL,
    COMPARISON_PREVIOUS_TERM,
    COMPARISON_WOW_7D,
    FACT_STATUS_OK,
    FACT_STATUS_SUSPENDED,
    FactItem,
    KIND_DIAGNOSIS,
    KIND_FACT,
)
from src.insights.wow_models import TermWoWResult


def collect_wow_facts(wow: TermWoWResult) -> tuple[list[FactItem], list[str]]:
    """O-2 講座別前週比（wow_7d）のファクトと注目チャネル一覧を収集する。"""
    facts: list[FactItem] = []
    focus_channels: list[str] = []
    label = f"{wow.course_name}（{wow.term_id}）"
    win = wow.window

    if wow.apps.status == FACT_STATUS_OK:
        facts.append(
            make_fact(
                category=CATEGORY_CHANNEL_WOW,
                kind=KIND_FACT,
                term_id=wow.term_id,
                course_name=wow.course_name,
                scope_label=label,
                metric_name="申込実数 前週比（7日対比）",
                metric_badge=BADGE_SHORT_ACTUAL,
                period_start=win.recent_start,
                period_end=win.recent_end,
                baseline_start=win.prev_start,
                baseline_end=win.prev_end,
                comparison_mode=COMPARISON_WOW_7D,
                days_available=14,
                numeric_value=wow.apps.recent_value,
                unit="count",
                direction=direction_from_delta(wow.apps.diff),
                priority=3,
                rendered_text=(
                    f"{label}の直近7日申込実数（{win.recent_start}〜{win.recent_end}）は "
                    f"{fmt_int(wow.apps.recent_value)}件で直前7日比 {fmt_signed_int(wow.apps.diff)}件"
                    f"（{fmt_signed_pct(wow.apps.change_pct)}）"
                ),
            )
        )
    elif wow.apps.status == FACT_STATUS_SUSPENDED:
        facts.append(
            make_fact(
                category=CATEGORY_DATA_QUALITY,
                kind=KIND_DIAGNOSIS,
                term_id=wow.term_id,
                course_name=wow.course_name,
                scope_label=label,
                metric_name="申込実数 前週比（保留）",
                metric_badge=BADGE_SHORT_ACTUAL,
                period_start=win.recent_start,
                period_end=win.recent_end,
                baseline_start=win.prev_start,
                baseline_end=win.prev_end,
                comparison_mode=COMPARISON_WOW_7D,
                days_available=wow.apps.days_available,
                priority=3,
                rendered_text=f"{label}の申込実数前週比は保留（{wow.apps.suspended_reason}）",
                status=FACT_STATUS_SUSPENDED,
                suspended_reason=wow.apps.suspended_reason,
            )
        )

    _append_ga4_wow_facts(facts, focus_channels, wow, label)
    _append_ads_wow_facts(facts, wow, label)
    return facts, focus_channels


def _append_ga4_wow_facts(
    facts: list[FactItem],
    focus_channels: list[str],
    wow: TermWoWResult,
    label: str,
) -> None:
    win, ga4 = wow.window, wow.ga4_overall
    if ga4.status == FACT_STATUS_OK and ga4.sessions.status == FACT_STATUS_OK:
        cvr_parts: list[str] = []
        if ga4.form_start_rate.status == FACT_STATUS_OK:
            cvr_parts.append(
                f"①フォーム遷移率 {fmt_pct(ga4.form_start_rate.recent_rate)}"
                f"（前週比 {fmt_signed_pct_pt(ga4.form_start_rate.diff_pt)}）"
            )
        else:
            cvr_parts.append("①フォーム遷移率前週比は保留")
        if ga4.submit_completion_rate.status == FACT_STATUS_OK:
            cvr_parts.append(
                f"②申込完了率 {fmt_pct(ga4.submit_completion_rate.recent_rate)}"
                f"（前週比 {fmt_signed_pct_pt(ga4.submit_completion_rate.diff_pt)}）"
            )
        else:
            cvr_parts.append("②申込完了率前週比は保留")
        facts.append(
            make_fact(
                category=CATEGORY_CHANNEL_WOW,
                kind=KIND_FACT,
                term_id=wow.term_id,
                course_name=wow.course_name,
                scope_label=label,
                metric_name="GA4 セッション・CVR 前週比（7日対比）",
                metric_badge=BADGE_SHORT_GA4,
                period_start=win.recent_start,
                period_end=win.recent_end,
                baseline_start=win.prev_start,
                baseline_end=win.prev_end,
                comparison_mode=COMPARISON_WOW_7D,
                days_available=14,
                numeric_value=float(ga4.recent_sessions),
                unit="count",
                direction=direction_from_delta(ga4.sessions.diff),
                priority=3,
                rendered_text=(
                    f"{label}の直近7日セッション（GA4計測）は {fmt_int(ga4.recent_sessions)}件"
                    f"（前週比 {fmt_signed_int(ga4.sessions.diff)}件／{fmt_signed_pct(ga4.sessions.change_pct)}）、"
                    f"{'・'.join(cvr_parts)}"
                ),
            )
        )
    elif ga4.status == FACT_STATUS_SUSPENDED or ga4.sessions.status == FACT_STATUS_SUSPENDED:
        reason = ga4.suspended_reason or ga4.sessions.suspended_reason or "GA4 前週比の算出条件未達のため比較保留"
        facts.append(
            make_fact(
                category=CATEGORY_DATA_QUALITY,
                kind=KIND_DIAGNOSIS,
                term_id=wow.term_id,
                course_name=wow.course_name,
                scope_label=label,
                metric_name="GA4 前週比（保留）",
                metric_badge=BADGE_SHORT_GA4,
                period_start=win.recent_start,
                period_end=win.recent_end,
                baseline_start=win.prev_start,
                baseline_end=win.prev_end,
                comparison_mode=COMPARISON_WOW_7D,
                days_available=ga4.days_available,
                priority=3,
                rendered_text=f"{label}の GA4 セッション・CVR 前週比は保留（{reason}）",
                status=FACT_STATUS_SUSPENDED,
                suspended_reason=reason,
            )
        )

    notable = [
        c
        for c in wow.channels
        if c.channel_group != "Unassigned"
        and (
            c.recent_sessions >= 30
            or c.prev_sessions >= 30
            or (c.sessions.status == FACT_STATUS_SUSPENDED and "欠損" in (c.sessions.suspended_reason or ""))
        )
    ]
    for ch in notable[:3]:
        is_non_ad = not ch.is_paid
        if ch.sessions.status == FACT_STATUS_SUSPENDED and "欠損" in (ch.sessions.suspended_reason or ""):
            facts.append(
                make_fact(
                    category=CATEGORY_DATA_QUALITY,
                    kind=KIND_DIAGNOSIS,
                    term_id=wow.term_id,
                    course_name=wow.course_name,
                    scope_label=f"{wow.term_id} / {ch.channel_group}",
                    metric_name=f"{ch.channel_group} 前週比（保留）",
                    metric_badge=BADGE_SHORT_GA4,
                    period_start=win.recent_start,
                    period_end=win.recent_end,
                    baseline_start=win.prev_start,
                    baseline_end=win.prev_end,
                    comparison_mode=COMPARISON_WOW_7D,
                    days_available=ch.sessions.days_available,
                    non_ad_channel=is_non_ad,
                    priority=2,
                    rendered_text=f"{wow.course_name}の {ch.channel_group} 前週比は保留（{ch.sessions.suspended_reason}）",
                    status=FACT_STATUS_SUSPENDED,
                    suspended_reason=ch.sessions.suspended_reason,
                )
            )
            continue
        cpa_txt, is_cpa_bad = "", False
        if ch.is_paid and ch.cpa.status == FACT_STATUS_OK:
            cpa_txt = f"・主指標CPA {fmt_jpy(ch.cpa.recent_value)}（前週比 {fmt_signed_jpy(ch.cpa.diff)}／{fmt_signed_pct(ch.cpa.change_pct)}）"
            if ch.cpa.change_pct is not None and ch.cpa.change_pct >= 0.20:
                is_cpa_bad = True
                focus_channels.append(ch.channel_group)
        elif ch.is_paid and ch.cpa.status == FACT_STATUS_SUSPENDED:
            cpa_txt = "・主指標CPA前週比は保留"
        elif is_non_ad:
            cpa_txt = "（非広告チャネルのためCPA対象外）"

        sess_txt = (
            f"セッション {fmt_int(ch.recent_sessions)}件（前週比 {fmt_signed_pct(ch.sessions.change_pct)}）"
            if ch.sessions.status == FACT_STATUS_OK
            else f"セッション {fmt_int(ch.recent_sessions)}件（前週比は保留）"
        )
        cvr_txt = (
            f"・チャネルCVR {fmt_pct(ch.channel_cvr.recent_rate)}（前週比 {fmt_signed_pct_pt(ch.channel_cvr.diff_pt)}）"
            if ch.channel_cvr.status == FACT_STATUS_OK
            else ""
        )
        if ch.submit_completion_rate.status == FACT_STATUS_OK and (ch.submit_completion_rate.diff_pt or 0.0) <= -0.05:
            focus_channels.append(ch.channel_group)
        facts.append(
            make_fact(
                category=CATEGORY_AD_CPA if is_cpa_bad else CATEGORY_CHANNEL_WOW,
                kind=KIND_FACT,
                term_id=wow.term_id,
                course_name=wow.course_name,
                scope_label=f"{wow.term_id} / {ch.channel_group}",
                metric_name=f"{ch.channel_group} 前週比（7日対比）",
                metric_badge=BADGE_SHORT_GA4,
                period_start=win.recent_start,
                period_end=win.recent_end,
                baseline_start=win.prev_start,
                baseline_end=win.prev_end,
                comparison_mode=COMPARISON_WOW_7D,
                days_available=14,
                numeric_value=ch.cpa.recent_value if is_cpa_bad else float(ch.recent_sessions),
                unit="jpy" if is_cpa_bad else "count",
                direction=direction_from_delta(ch.cpa.diff if is_cpa_bad else ch.sessions.diff),
                non_ad_channel=is_non_ad,
                priority=2 if is_cpa_bad else 4,
                must_mention=is_cpa_bad,
                rendered_text=f"{wow.course_name}の {ch.channel_group}（直近7日）は {sess_txt}{cvr_txt}{cpa_txt}",
            )
        )


def _append_ads_wow_facts(facts: list[FactItem], wow: TermWoWResult, label: str) -> None:
    win, ads = wow.window, wow.ads_overall
    if ads.status == FACT_STATUS_OK and ads.cost.status == FACT_STATUS_OK:
        cpa_part = (
            f"、有料主指標CPA {fmt_jpy(ads.paid_cpa.recent_value)}"
            f"（前週比 {fmt_signed_jpy(ads.paid_cpa.diff)}／{fmt_signed_pct(ads.paid_cpa.change_pct)}）"
            if ads.paid_cpa.status == FACT_STATUS_OK
            else "、有料主指標CPA前週比は保留"
        )
        facts.append(
            make_fact(
                category=CATEGORY_AD_CPA,
                kind=KIND_FACT,
                term_id=wow.term_id,
                course_name=wow.course_name,
                scope_label=label,
                metric_name="広告費・有料CPA 前週比（7日対比）",
                metric_badge=BADGE_SHORT_ACTUAL,
                period_start=win.recent_start,
                period_end=win.recent_end,
                baseline_start=win.prev_start,
                baseline_end=win.prev_end,
                comparison_mode=COMPARISON_WOW_7D,
                days_available=14,
                numeric_value=float(ads.recent_cost_jpy),
                unit="jpy",
                direction=direction_from_delta(ads.cost.diff),
                priority=3,
                rendered_text=(
                    f"{label}の直近7日広告費は {fmt_jpy(ads.recent_cost_jpy)}"
                    f"（前週比 {fmt_signed_jpy(ads.cost.diff)}／{fmt_signed_pct(ads.cost.change_pct)}）{cpa_part}"
                ),
            )
        )
    elif ads.status == FACT_STATUS_SUSPENDED or ads.cost.status == FACT_STATUS_SUSPENDED:
        reason = ads.suspended_reason or ads.cost.suspended_reason or "広告費前週比の算出条件未達のため比較保留"
        facts.append(
            make_fact(
                category=CATEGORY_DATA_QUALITY,
                kind=KIND_DIAGNOSIS,
                term_id=wow.term_id,
                course_name=wow.course_name,
                scope_label=label,
                metric_name="広告費・CPA 前週比（保留）",
                metric_badge=BADGE_SHORT_ACTUAL,
                period_start=win.recent_start,
                period_end=win.recent_end,
                baseline_start=win.prev_start,
                baseline_end=win.prev_end,
                comparison_mode=COMPARISON_WOW_7D,
                days_available=ads.days_available,
                priority=3,
                rendered_text=f"{label}の広告費・CPA 前週比は保留（{reason}）",
                status=FACT_STATUS_SUSPENDED,
                suspended_reason=reason,
            )
        )


def collect_period_channel_and_comparison_facts(
    *,
    term_id: str,
    course_name: str,
    dash_res: DashboardAnalysisResult,
    comparison_res: TermComparisonResult | None,
) -> list[FactItem]:
    """期間全体の全体実申込 CVR・主力チャネル・媒体別補助 CPA・広告欠損・前回募集比較を収集する。"""
    facts: list[FactItem] = []
    label = f"{course_name}（{term_id}）"
    ov = dash_res.overall

    if ov.overall_actual_cvr is not None and ov.total_sessions > 0:
        facts.append(
            make_fact(
                category=CATEGORY_FUNNEL,
                kind=KIND_FACT,
                term_id=term_id,
                course_name=course_name,
                scope_label=label,
                metric_name="全体実申込CVR（実測×GA4複合）",
                metric_badge=BADGE_SHORT_ACTUAL_X_GA4,
                period_start=ov.start_date,
                period_end=ov.end_date,
                days_available=ov.common_days,
                numeric_value=ov.overall_actual_cvr,
                unit="pct",
                priority=4,
                rendered_text=(
                    f"{label}の期間全体実申込CVR（実測×GA4複合）は {fmt_pct(ov.overall_actual_cvr)}"
                    f"（累計セッション {fmt_int(ov.total_sessions)}件）"
                ),
            )
        )

    ch_sum = dash_res.channel_summary_df
    if not ch_sum.empty:
        valid_ch = ch_sum[(ch_sum["channel_group"] != "Unassigned") & (ch_sum["sessions"] > 0)]
        total_sess = int(ch_sum["sessions"].sum())
        for r in valid_ch.head(2).itertuples(index=False):
            ch_name, is_paid = str(r.channel_group), bool(r.is_paid)
            share = (int(r.sessions) / total_sess) if total_sess > 0 else None
            cpa_suffix = (
                f"・期間主指標CPA {fmt_jpy(r.cpa_ga4)}"
                if is_paid and pd.notna(r.cpa_ga4)
                else ("（非広告チャネルのためCPA対象外）" if not is_paid else "")
            )
            facts.append(
                make_fact(
                    category=CATEGORY_AD_CPA if is_paid else CATEGORY_CHANNEL_WOW,
                    kind=KIND_FACT,
                    term_id=term_id,
                    course_name=course_name,
                    scope_label=f"{term_id} / {ch_name}",
                    metric_name=f"{ch_name} 期間実績",
                    metric_badge=BADGE_SHORT_GA4,
                    period_start=ov.start_date,
                    period_end=ov.end_date,
                    numeric_value=float(r.sessions),
                    unit="count",
                    non_ad_channel=not is_paid,
                    priority=4,
                    rendered_text=(
                        f"{course_name}の期間主力チャネル {ch_name} はセッション {fmt_int(r.sessions)}件"
                        f"（構成比 {fmt_pct(share)}・チャネルCVR {fmt_pct(r.channel_cvr)}）{cpa_suffix}"
                    ),
                )
            )

    plat_sum = dash_res.platform_summary_df
    if not plat_sum.empty:
        for r in plat_sum.head(2).itertuples(index=False):
            if pd.isna(r.cpa_platform):
                continue
            facts.append(
                make_fact(
                    category=CATEGORY_AD_CPA,
                    kind=KIND_FACT,
                    term_id=term_id,
                    course_name=course_name,
                    scope_label=f"{term_id} / {r.platform}",
                    metric_name=f"{r.platform} 期間補助CPA（媒体計測）",
                    metric_badge=BADGE_SHORT_PLATFORM,
                    period_start=ov.start_date,
                    period_end=ov.end_date,
                    numeric_value=float(r.cpa_platform),
                    unit="jpy",
                    priority=5,
                    rendered_text=(
                        f"{course_name}の {r.platform}（媒体計測ベース補助指標）は期間広告費 "
                        f"{fmt_jpy(r.cost_jpy)}・補助CPA {fmt_jpy(r.cpa_platform)}"
                    ),
                )
            )

    if dash_res.missing_ads.all_affected_dates:
        miss_cnt = len(dash_res.missing_ads.all_affected_dates)
        facts.append(
            make_fact(
                category=CATEGORY_DATA_QUALITY,
                kind=KIND_FACT,
                term_id=term_id,
                course_name=course_name,
                scope_label=label,
                metric_name="広告データ欠損日",
                metric_badge=BADGE_SHORT_ACTUAL,
                period_start=ov.start_date,
                period_end=ov.end_date,
                numeric_value=float(miss_cnt),
                unit="days",
                priority=2,
                rendered_text=(
                    f"{label}の募集期間内に広告データ欠損日が {miss_cnt}日あり、"
                    "期間CPAは欠損日の分子・分母を両側除外して集計"
                ),
            )
        )

    if comparison_res is not None and comparison_res.mode == "previous_term" and comparison_res.common_snapshot:
        snap = comparison_res.common_snapshot
        prev_tid = comparison_res.previous.term_id if comparison_res.previous else ""
        parts: list[str] = []
        if snap.diff_apps is not None:
            parts.append(f"累積申込 {fmt_signed_int(snap.diff_apps)}件（{fmt_signed_pct(snap.apps_change_rate)}）")
        if snap.diff_sessions is not None:
            parts.append(f"セッション {fmt_signed_pct(snap.sessions_change_rate)}")
        if snap.diff_ad_cost is not None:
            parts.append(f"広告費 {fmt_signed_jpy(snap.diff_ad_cost)}")
        if parts:
            facts.append(
                make_fact(
                    category=CATEGORY_COMPARISON,
                    kind=KIND_FACT,
                    term_id=term_id,
                    course_name=course_name,
                    scope_label=label,
                    metric_name="前回募集比較（同経過時点）",
                    metric_badge=BADGE_SHORT_ACTUAL,
                    period_start=ov.start_date,
                    period_end=snap.cur.date or ov.end_date,
                    comparison_mode=COMPARISON_PREVIOUS_TERM,
                    days_available=comparison_res.common_day,
                    numeric_value=float(snap.diff_apps) if snap.diff_apps is not None else None,
                    unit="count",
                    direction=direction_from_delta(float(snap.diff_apps)) if snap.diff_apps is not None else None,
                    priority=3,
                    rendered_text=(
                        f"{label}は前回回（{prev_tid}）と Day {comparison_res.common_day} 時点で比較し、"
                        f"{'・'.join(parts)}"
                    ),
                )
            )
    return facts
