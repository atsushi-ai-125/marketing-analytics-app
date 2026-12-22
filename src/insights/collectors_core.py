"""講座別 Fact Pack コレクター（進捗・着地予測・ファネル診断）。"""

from __future__ import annotations

import pandas as pd

from src.analytics.channel_metrics.models import DashboardAnalysisResult
from src.analytics.constants import (
    FLOAT_CMP_TOL,
    FUNNEL_VOLUME_CRITICAL_THRESHOLD,
    FUNNEL_VOLUME_WARNING_THRESHOLD,
    STATUS_ACHIEVED,
    STATUS_DELAYED,
    STATUS_INDETERMINATE,
    STATUS_NO_DATA,
    STATUS_WARNING,
)
from src.analytics.forecast.models import (
    FORECAST_STATUS_OK,
    OUTLOOK_BELOW_TARGET,
    OUTLOOK_IN_RANGE,
    TermForecastResult,
)
from src.analytics.formatters import (
    fmt_float,
    fmt_int,
    fmt_jpy,
    fmt_pct,
    fmt_signed_int,
    fmt_signed_pct_pt,
)
from src.analytics.service import FunnelConclusion
from src.insights.fact_pack_helpers import make_fact, max_severity
from src.insights.models import (
    BADGE_SHORT_ACTUAL,
    BADGE_SHORT_ESTIMATE,
    BADGE_SHORT_GA4,
    BADGE_SHORT_REFERENCE,
    CATEGORY_AD_CPA,
    CATEGORY_DATA_QUALITY,
    CATEGORY_FORECAST,
    CATEGORY_FUNNEL,
    CATEGORY_PROGRESS,
    COMPARISON_REFERENCE_CURVE,
    COMPARISON_WORST_7D_VS_AVG,
    FACT_STATUS_SUSPENDED,
    FactItem,
    KIND_DIAGNOSIS,
    KIND_FACT,
    KIND_HYPOTHESIS_HINT,
    SEVERITY_DANGER,
    SEVERITY_INFO,
    SEVERITY_OK,
    SEVERITY_WARNING,
)


def collect_progress_facts(
    row: pd.Series,
    eff_end: str,
    *,
    stale_sources: tuple[str, ...] = (),
) -> tuple[list[FactItem], str, str]:
    """M-3 目標進捗・日次ペース・広告予算消化率のファクト、重要度、有効進捗ステータスを返す。"""
    facts: list[FactItem] = []
    stale_set = set(stale_sources)
    term_id, course_name = str(row["term_id"]), str(row["course_name"])
    label = f"{course_name}（{term_id}）"
    status, term_state = str(row["status"]), str(row["term_state"])
    rec_start, target_apps = str(row["recruitment_start"]), int(row["target_applications"])
    actual_apps = None if pd.isna(row["actual_applications"]) else int(row["actual_applications"])
    ach = None if pd.isna(row["achievement_rate"]) else float(row["achievement_rate"])
    exp_ach = None if pd.isna(row["expected_achievement_rate"]) else float(row["expected_achievement_rate"])
    pace = None if pd.isna(row["pace_index"]) else float(row["pace_index"])
    rem_days = int(row["remaining_days"])

    if term_state == "募集前":
        facts.append(
            make_fact(
                category=CATEGORY_PROGRESS,
                kind=KIND_FACT,
                term_id=term_id,
                course_name=course_name,
                scope_label=label,
                metric_name="募集ステータス",
                metric_badge=BADGE_SHORT_ACTUAL,
                period_start=rec_start,
                period_end=str(row["recruitment_end"]),
                priority=3,
                rendered_text=f"{label}は募集開始前（開始予定 {rec_start}・目標 {fmt_int(target_apps)}件）",
            )
        )
        return facts, SEVERITY_INFO, status

    if "applications" in stale_set:
        reason = "申込実績の最新日が基準日未到達のため進捗・日次ペース判定を保留"
        facts.append(
            make_fact(
                category=CATEGORY_DATA_QUALITY,
                kind=KIND_DIAGNOSIS,
                term_id=term_id,
                course_name=course_name,
                scope_label=label,
                metric_name="目標進捗判定（保留）",
                metric_badge=BADGE_SHORT_ACTUAL,
                period_start=rec_start,
                period_end=eff_end,
                priority=1,
                must_mention=True,
                rendered_text=f"{label}は{reason}",
                status=FACT_STATUS_SUSPENDED,
                suspended_reason=reason,
            )
        )
        sev = _append_budget_fact(facts, row, label, rec_start, eff_end, SEVERITY_WARNING, ads_stale=("ads" in stale_set))
        return facts, sev, STATUS_INDETERMINATE

    if status in (STATUS_NO_DATA, STATUS_INDETERMINATE):
        miss = int(row["apps_missing_days"])
        reason = (
            "申込実績が未取得のため進捗判定を保留"
            if status == STATUS_NO_DATA
            else f"申込実績に欠損日（{miss}日）があるため進捗判定を保留"
        )
        facts.append(
            make_fact(
                category=CATEGORY_DATA_QUALITY,
                kind=KIND_DIAGNOSIS,
                term_id=term_id,
                course_name=course_name,
                scope_label=label,
                metric_name="目標進捗判定",
                metric_badge=BADGE_SHORT_ACTUAL,
                period_start=rec_start,
                period_end=eff_end,
                priority=1,
                must_mention=True,
                rendered_text=f"{label}は{reason}",
                status=FACT_STATUS_SUSPENDED,
                suspended_reason=reason,
            )
        )
        sev = _append_budget_fact(facts, row, label, rec_start, eff_end, SEVERITY_WARNING, ads_stale=("ads" in stale_set))
        return facts, sev, status

    gap = (actual_apps - target_apps) if actual_apps is not None else None
    if term_state == "募集中":
        is_delayed, is_warn = status == STATUS_DELAYED, status == STATUS_WARNING
        sev = SEVERITY_DANGER if is_delayed else (SEVERITY_WARNING if is_warn else SEVERITY_OK)
        facts.append(
            make_fact(
                category=CATEGORY_PROGRESS,
                kind=KIND_DIAGNOSIS,
                term_id=term_id,
                course_name=course_name,
                scope_label=label,
                metric_name="目標達成率・進捗ペース",
                metric_badge=BADGE_SHORT_REFERENCE,
                period_start=rec_start,
                period_end=eff_end,
                comparison_mode=COMPARISON_REFERENCE_CURVE,
                days_available=int(row["elapsed_days"]),
                numeric_value=ach,
                unit="pct",
                direction="below_target" if (pace is not None and pace < 0.95) else "above_target",
                priority=1 if is_delayed else (2 if is_warn else 3),
                must_mention=is_delayed,
                rendered_text=(
                    f"{label}は目標達成率 {fmt_pct(ach)}（実績 {fmt_int(actual_apps)}件／目標 {fmt_int(target_apps)}件・"
                    f"目標差 {fmt_signed_int(gap)}件、参考基準 {fmt_pct(exp_ach)}・R={fmt_float(pace, 2)}・残 {rem_days}日）で"
                    f"「{status}」判定"
                ),
            )
        )
        req_pace = None if pd.isna(row["required_daily_pace"]) else float(row["required_daily_pace"])
        rec_7d = None if pd.isna(row["recent_7d_avg"]) else float(row["recent_7d_avg"])
        if req_pace is not None and rec_7d is not None:
            if rec_7d < req_pace - FLOAT_CMP_TOL:
                pace_dir, pace_phrase = "below_target", "下回っている"
            elif rec_7d > req_pace + FLOAT_CMP_TOL:
                pace_dir, pace_phrase = "above_target", "上回っている"
            else:
                pace_dir, pace_phrase = "flat", "同水準"
            facts.append(
                make_fact(
                    category=CATEGORY_PROGRESS,
                    kind=KIND_FACT,
                    term_id=term_id,
                    course_name=course_name,
                    scope_label=label,
                    metric_name="日次申込ペース対比",
                    metric_badge=BADGE_SHORT_ACTUAL,
                    period_end=eff_end,
                    numeric_value=rec_7d,
                    unit="count",
                    direction=pace_dir,
                    priority=2 if is_delayed else 3,
                    rendered_text=(
                        f"{label}の直近7日平均申込は {fmt_float(rec_7d, 1)}件/日で、"
                        f"目標達成に必要な日次ペース {fmt_float(req_pace, 1)}件/日と"
                        + ("同水準" if pace_dir == "flat" else f"比べ{pace_phrase}")
                    ),
                )
            )
    else:
        achieved = status == STATUS_ACHIEVED
        sev = SEVERITY_OK if achieved else SEVERITY_WARNING
        facts.append(
            make_fact(
                category=CATEGORY_PROGRESS,
                kind=KIND_FACT,
                term_id=term_id,
                course_name=course_name,
                scope_label=label,
                metric_name="最終目標達成率",
                metric_badge=BADGE_SHORT_ACTUAL,
                period_start=rec_start,
                period_end=eff_end,
                days_available=int(row["total_days"]),
                numeric_value=ach,
                unit="pct",
                direction="above_target" if achieved else "below_target",
                priority=2 if not achieved else 3,
                must_mention=not achieved,
                rendered_text=(
                    f"{label}（募集終了）の最終実績は {fmt_int(actual_apps)}件／目標 {fmt_int(target_apps)}件"
                    f"（達成率 {fmt_pct(ach)}・目標差 {fmt_signed_int(gap)}件）で「{status}」"
                ),
            )
        )

    sev = _append_budget_fact(facts, row, label, rec_start, eff_end, sev, ads_stale=("ads" in stale_set))
    return facts, sev, status


def _append_budget_fact(
    facts: list[FactItem],
    row: pd.Series,
    label: str,
    rec_start: str,
    eff_end: str,
    sev: str,
    *,
    ads_stale: bool = False,
) -> str:
    term_id, course_name = str(row["term_id"]), str(row["course_name"])
    budget = int(row["ad_budget_jpy"])
    ad_cost = None if pd.isna(row["actual_ad_cost_jpy"]) else int(row["actual_ad_cost_jpy"])
    util = None if pd.isna(row["budget_utilization"]) else float(row["budget_utilization"])
    if ads_stale:
        return max_severity(sev, SEVERITY_WARNING)
    if budget > 0 and ad_cost is not None and util is not None:
        overrun = ad_cost > budget
        if overrun:
            sev = max_severity(sev, SEVERITY_WARNING)
        facts.append(
            make_fact(
                category=CATEGORY_AD_CPA,
                kind=KIND_FACT,
                term_id=term_id,
                course_name=course_name,
                scope_label=label,
                metric_name="広告予算消化率",
                metric_badge=BADGE_SHORT_ACTUAL,
                period_start=rec_start,
                period_end=eff_end,
                numeric_value=util,
                unit="pct",
                direction="above_target" if overrun else "flat",
                priority=2 if overrun else 4,
                must_mention=overrun,
                rendered_text=(
                    f"{label}の累計広告費は {fmt_jpy(ad_cost)}（予算 {fmt_jpy(budget)}・"
                    f"予算消化率 {fmt_pct(util)}" + ("・予算超過" if overrun else "") + "）"
                ),
            )
        )
    elif bool(row.get("ad_cost_is_missing", False)):
        sev = max_severity(sev, SEVERITY_WARNING)
        facts.append(
            make_fact(
                category=CATEGORY_DATA_QUALITY,
                kind=KIND_DIAGNOSIS,
                term_id=term_id,
                course_name=course_name,
                scope_label=label,
                metric_name="広告費データ欠損",
                metric_badge=BADGE_SHORT_ACTUAL,
                period_start=rec_start,
                period_end=eff_end,
                priority=1,
                must_mention=True,
                rendered_text=f"{label}の広告実績は全日未取得（欠損）のため広告費・予算消化率を保留",
                status=FACT_STATUS_SUSPENDED,
                suspended_reason="広告実績が全日未取得のため保留",
            )
        )
    return sev


def collect_forecast_facts(
    fc: TermForecastResult | None,
    *,
    apps_stale: bool = False,
) -> tuple[list[FactItem], str]:
    """O-3 着地予測【推定】のファクトを収集する（募集中講座のみ）。"""
    if fc is None or fc.term_state != "募集中":
        return [], SEVERITY_INFO
    label = f"{fc.course_name}（{fc.term_id}）"
    if apps_stale:
        reason = "申込実績の最新日が基準日未到達のため着地見込み【推定】を保留"
        return (
            [
                make_fact(
                    category=CATEGORY_FORECAST,
                    kind=KIND_DIAGNOSIS,
                    term_id=fc.term_id,
                    course_name=fc.course_name,
                    scope_label=label,
                    metric_name="着地見込み【推定】（保留）",
                    metric_badge=BADGE_SHORT_ESTIMATE,
                    period_end=fc.reference_date,
                    is_estimate=True,
                    priority=2,
                    rendered_text=f"{label}は{reason}",
                    status=FACT_STATUS_SUSPENDED,
                    suspended_reason=reason,
                )
            ],
            SEVERITY_WARNING,
        )
    if fc.status != FORECAST_STATUS_OK or fc.point_forecast is None:
        return (
            [
                make_fact(
                    category=CATEGORY_FORECAST,
                    kind=KIND_DIAGNOSIS,
                    term_id=fc.term_id,
                    course_name=fc.course_name,
                    scope_label=label,
                    metric_name="着地見込み【推定】",
                    metric_badge=BADGE_SHORT_ESTIMATE,
                    period_end=fc.reference_date,
                    is_estimate=True,
                    priority=3,
                    rendered_text=f"{label}の着地見込み【推定】は算出不可（理由：{fc.status_reason}）",
                    status=FACT_STATUS_SUSPENDED,
                    suspended_reason=fc.status_reason,
                )
            ],
            SEVERITY_INFO,
        )

    is_below = fc.outlook_status == OUTLOOK_BELOW_TARGET
    is_border = fc.outlook_status == OUTLOOK_IN_RANGE
    sev = SEVERITY_DANGER if is_below else (SEVERITY_WARNING if is_border else SEVERITY_OK)
    diff = fc.forecast_minus_target
    if diff is None or abs(diff) <= FLOAT_CMP_TOL:
        fc_direction = "flat"
    elif diff < 0:
        fc_direction = "below_target"
    else:
        fc_direction = "above_target"
    range_part = (
        f"・シナリオ幅 {fmt_int(fc.range_low)}〜{fmt_int(fc.range_high)}件"
        if fc.range_available and fc.range_low is not None and fc.range_high is not None
        else ""
    )
    return (
        [
            make_fact(
                category=CATEGORY_FORECAST,
                kind=KIND_DIAGNOSIS,
                term_id=fc.term_id,
                course_name=fc.course_name,
                scope_label=label,
                metric_name="着地見込み【推定】",
                metric_badge=BADGE_SHORT_ESTIMATE,
                period_start=fc.recruitment_start,
                period_end=fc.recruitment_end,
                comparison_mode=COMPARISON_REFERENCE_CURVE,
                days_available=fc.elapsed_days,
                numeric_value=fc.point_forecast,
                unit="count",
                direction=fc_direction,
                is_estimate=True,
                priority=1 if is_below else (2 if is_border else 3),
                must_mention=is_below,
                rendered_text=(
                    f"{label}の着地見込み【推定】は {fmt_int(fc.point_forecast)}件"
                    f"（目標差 {fmt_signed_int(fc.forecast_minus_target)}件{range_part}）で「{fc.outlook_status}」"
                ),
            )
        ],
        sev,
    )


def collect_funnel_facts(
    *,
    term_id: str,
    course_name: str,
    dash_res: DashboardAnalysisResult,
    funnel_conclusion: FunnelConclusion,
    volume_ratio: float | None,
    recent_7d_sessions: float | None,
    req_daily_sessions_est: float | None,
    is_active: bool,
    ga4_stale: bool = False,
    apps_stale: bool = False,
) -> tuple[list[FactItem], str, tuple[str, str] | None]:
    """R-1 ファネル分析（入口ボリューム・期間内最悪 7 日間）のファクトを収集する。"""
    facts: list[FactItem] = []
    label = f"{course_name}（{term_id}）"
    sev = SEVERITY_INFO
    focus_period: tuple[str, str] | None = None

    if is_active and (ga4_stale or apps_stale):
        reason = "GA4 または申込実績の最新日が基準日未到達のため直近の入口集客診断【推定】を保留"
        facts.append(
            make_fact(
                category=CATEGORY_FUNNEL,
                kind=KIND_DIAGNOSIS,
                term_id=term_id,
                course_name=course_name,
                scope_label=label,
                metric_name="入口セッション充足率【推定】（保留）",
                metric_badge=BADGE_SHORT_ESTIMATE,
                period_end=dash_res.overall.end_date,
                is_estimate=True,
                priority=2,
                rendered_text=f"{label}は{reason}",
                status=FACT_STATUS_SUSPENDED,
                suspended_reason=reason,
            )
        )
    elif is_active and volume_ratio is not None and recent_7d_sessions is not None and req_daily_sessions_est is not None:
        is_crit = volume_ratio < FUNNEL_VOLUME_CRITICAL_THRESHOLD
        is_warn = volume_ratio < FUNNEL_VOLUME_WARNING_THRESHOLD
        sev = max_severity(sev, SEVERITY_DANGER if is_crit else (SEVERITY_WARNING if is_warn else SEVERITY_INFO))
        status_txt = "大きく不足" if is_crit else ("やや不足" if is_warn else "目安水準")
        facts.append(
            make_fact(
                category=CATEGORY_FUNNEL,
                kind=KIND_DIAGNOSIS,
                term_id=term_id,
                course_name=course_name,
                scope_label=label,
                metric_name="入口セッション充足率【推定】",
                metric_badge=BADGE_SHORT_ESTIMATE,
                period_end=dash_res.overall.end_date,
                numeric_value=volume_ratio,
                unit="pct",
                direction="below_target" if is_warn else "above_target",
                is_estimate=True,
                priority=2 if (is_crit or is_warn) else 4,
                must_mention=is_crit or is_warn,
                rendered_text=(
                    f"{label}の直近7日平均セッションは {fmt_int(recent_7d_sessions)}/日で、"
                    f"必要日次セッション目安 {fmt_int(req_daily_sessions_est)}/日【推定値】に対し"
                    f"充足率 {fmt_pct(volume_ratio)}（{status_txt}）"
                ),
            )
        )

    w = funnel_conclusion.worst_window
    if w.available and w.diff_pt is not None and w.completion_rate is not None and w.window_start and w.window_end:
        if w.diff_pt <= -0.03:
            sev = max_severity(sev, SEVERITY_WARNING)
            focus_period = (w.window_start, w.window_end)
            facts.append(
                make_fact(
                    category=CATEGORY_FUNNEL,
                    kind=KIND_FACT,
                    term_id=term_id,
                    course_name=course_name,
                    scope_label=label,
                    metric_name="期間内最小7日間・申込完了率（②）",
                    metric_badge=BADGE_SHORT_GA4,
                    period_start=w.window_start,
                    period_end=w.window_end,
                    baseline_start=dash_res.overall.start_date,
                    baseline_end=dash_res.overall.end_date,
                    comparison_mode=COMPARISON_WORST_7D_VS_AVG,
                    days_available=7,
                    numeric_value=w.completion_rate,
                    unit="pct",
                    direction="down",
                    priority=2,
                    must_mention=True,
                    rendered_text=(
                        f"{label}は {w.window_start}〜{w.window_end} に②申込完了率（GA4計測）が "
                        f"{fmt_pct(w.completion_rate)}（期間平均 {fmt_pct(w.period_avg_rate)} 比 "
                        f"{fmt_signed_pct_pt(w.diff_pt)}）へ低下"
                    ),
                )
            )
            facts.append(
                make_fact(
                    category=CATEGORY_FUNNEL,
                    kind=KIND_HYPOTHESIS_HINT,
                    term_id=term_id,
                    course_name=course_name,
                    scope_label=label,
                    metric_name="申込完了率低下の確認ポイント",
                    metric_badge=BADGE_SHORT_GA4,
                    period_start=w.window_start,
                    period_end=w.window_end,
                    comparison_mode=COMPARISON_WORST_7D_VS_AVG,
                    priority=3,
                    rendered_text=(
                        f"{w.window_start}〜{w.window_end} の完了率低下は、全チャネル共通のフォーム要因か"
                        "特定チャネルの流入質変化かを確認する必要あり"
                    ),
                )
            )
    return facts, sev, focus_period
