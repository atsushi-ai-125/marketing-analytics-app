"""ルール③：有料チャネル別 CPA 高騰・CV ゼロ浪費・広告予算超過/消化先行の検知。"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd

from src.alerts.models import (
    AlertEvent,
    CpaAlertConfig,
    RULE_CPA_SPIKE,
    SEVERITY_CRITICAL,
    SEVERITY_WARNING,
    TARGET_PAGE_DASHBOARD,
)
from src.analytics.channel_metrics.models import DashboardAnalysisResult, safe_div
from src.analytics.constants import BADGE_AD_ACTUAL, BADGE_CPA_GA4, PAID_CHANNELS

_FLOAT_EPS = 1e-12


def _parse_date(val: str) -> date:
    return datetime.strptime(str(val), "%Y-%m-%d").date()


def _fmt_date(d: date) -> str:
    return d.strftime("%Y-%m-%d")


def _window_range(end_d: date, days: int) -> tuple[str, str]:
    start_d = end_d - timedelta(days=days - 1)
    return _fmt_date(start_d), _fmt_date(end_d)


def _sum_cpa_window(
    df: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> tuple[int, float, float, float | None]:
    """欠損日（広告・GA4 いずれか欠損）を両側除外した有効日のみで合算 CPA を算出する。"""
    sub = df[
        (df["date"] >= start_date)
        & (df["date"] <= end_date)
        & (~df["is_ad_missing"])
        & (~df["is_ga4_missing"])
        & df["cost_jpy"].notna()
    ]
    if sub.empty:
        return 0, 0.0, 0.0, None
    active_days = int(sub["date"].nunique())
    cost_sum = float(sub["cost_jpy"].sum())
    submits_sum = float(sub["application_submit"].fillna(0).sum())
    return active_days, cost_sum, submits_sum, safe_div(cost_sum, submits_sum)


def _evaluate_cpa_scope(
    scope_df: pd.DataFrame,
    *,
    term_id: str,
    course_name: str,
    rec_start: str,
    reference_date: str,
    scope_key: str,
    scope_label: str,
    cpa_cfg: CpaAlertConfig,
) -> tuple[AlertEvent | None, bool]:
    """単一有料スコープの CPA 異常を判定し、(イベント, 判定可能だったか) を返す。"""
    if scope_df.empty:
        return None, False

    ref_d = _parse_date(reference_date)
    rec_start_d = _parse_date(rec_start)
    elapsed_days = (ref_d - rec_start_d).days + 1
    w_start, w_end = _window_range(ref_d, cpa_cfg.window_days)
    w_days, w_cost, w_submits, w_cpa = _sum_cpa_window(scope_df, w_start, w_end)
    if w_days < cpa_cfg.min_active_days:
        return None, False

    # 1. Critical: CV ゼロ浪費（初動期除外の対象外・独立 fingerprint で効率悪化通知と分離）
    if w_submits == 0.0 and w_cost >= cpa_cfg.zero_cv_critical_min_cost_jpy:
        return (
            AlertEvent(
                reference_date=reference_date,
                rule_id=RULE_CPA_SPIKE,
                severity=SEVERITY_CRITICAL,
                term_id=term_id,
                course_name=course_name,
                scope_key=f"{scope_key}:zero_cv",
                scope_label=scope_label,
                metric_name="主指標 CPA（CV ゼロ浪費）",
                metric_badge=BADGE_CPA_GA4,
                current_value=None,
                baseline_value=None,
                summary_text=(
                    f"{course_name}（{term_id}）の {scope_label} で直近{cpa_cfg.window_days}日間に"
                    f"広告費 ¥{w_cost:,.0f} を消化するも GA4 本申込が 0 件です"
                ),
                detail={
                    "trigger": "zero_cv_spend",
                    "recent_range": f"{w_start}〜{w_end}",
                    "recent_active_days": w_days,
                    "recent_cost_jpy": int(round(w_cost)),
                    "recent_submits": 0,
                },
                recommended_page=TARGET_PAGE_DASHBOARD,
                recommended_action=(
                    "チャネル別ダッシュボードでリンク先・計測タグ・配信設定を確認し、問題があれば配信の一時停止を検討してください。"
                ),
            ),
            True,
        )

    if w_cpa is None:
        return None, False

    judged = False
    # 2. Critical: 任意設定の上限 CPA 超過（初動期除外の対象外・独立 fingerprint・既存広告費下限を維持）
    max_cpa = cpa_cfg.resolve_max_cpa_jpy(term_id)
    if (
        max_cpa is not None
        and w_cost >= cpa_cfg.max_cpa_min_cost_jpy
        and w_submits >= cpa_cfg.critical_min_submits
    ):
        judged = True
        if w_cpa > float(max_cpa):
            over_pct = (w_cpa - float(max_cpa)) / float(max_cpa)
            return (
                AlertEvent(
                    reference_date=reference_date,
                    rule_id=RULE_CPA_SPIKE,
                    severity=SEVERITY_CRITICAL,
                    term_id=term_id,
                    course_name=course_name,
                    scope_key=f"{scope_key}:max_cpa",
                    scope_label=scope_label,
                    metric_name="主指標 CPA（上限超過）",
                    metric_badge=BADGE_CPA_GA4,
                    current_value=w_cpa,
                    baseline_value=float(max_cpa),
                    summary_text=(
                        f"{course_name}（{term_id}）の {scope_label} CPA が設定上限を超過"
                        f"（¥{w_cpa:,.0f} vs 上限 ¥{max_cpa:,}｜+{over_pct * 100:.1f}%）"
                    ),
                    detail={
                        "trigger": "max_cpa_exceeded",
                        "recent_range": f"{w_start}〜{w_end}",
                        "recent_active_days": w_days,
                        "recent_cost_jpy": int(round(w_cost)),
                        "recent_submits": int(round(w_submits)),
                        "max_cpa_jpy": max_cpa,
                        "relative_increase": round(over_pct, 4),
                    },
                    recommended_page=TARGET_PAGE_DASHBOARD,
                    recommended_action="チャネル別ダッシュボードの主指標・媒体別 CPA を確認し、入札・予算配分を調整してください。",
                ),
                True,
            )

    # 直前ベースライン（募集開始から初動 N 日間を除外した範囲で最大 14 日）
    baseline_floor_d = rec_start_d + timedelta(days=cpa_cfg.spike_exclude_initial_days)
    b_end_d = _parse_date(w_start) - timedelta(days=1)
    if b_end_d < baseline_floor_d:
        return None, judged
    b_start_d = max(baseline_floor_d, b_end_d - timedelta(days=cpa_cfg.baseline_days - 1))
    b_days, b_cost, b_submits, b_cpa = _sum_cpa_window(
        scope_df, _fmt_date(b_start_d), _fmt_date(b_end_d)
    )

    # 3. Critical: 直近 7 日 vs 初動除外後ベースラインで +60% 以上悪化（平常規模は比較期間 CV で確認）
    if (
        b_days >= cpa_cfg.baseline_min_active_days
        and b_cpa is not None
        and b_cpa > 0.0
        and b_submits >= cpa_cfg.critical_baseline_min_submits
        and w_cost >= cpa_cfg.critical_min_cost_jpy
        and w_submits >= cpa_cfg.critical_min_submits
    ):
        judged = True
        rel_inc = (w_cpa - b_cpa) / b_cpa
        if rel_inc + _FLOAT_EPS >= cpa_cfg.critical_relative_increase:
            return (
                AlertEvent(
                    reference_date=reference_date,
                    rule_id=RULE_CPA_SPIKE,
                    severity=SEVERITY_CRITICAL,
                    term_id=term_id,
                    course_name=course_name,
                    scope_key=scope_key,
                    scope_label=scope_label,
                    metric_name="主指標 CPA（急騰）",
                    metric_badge=BADGE_CPA_GA4,
                    current_value=w_cpa,
                    baseline_value=b_cpa,
                    summary_text=(
                        f"{course_name}（{term_id}）の {scope_label} CPA が直近{cpa_cfg.window_days}日で急騰"
                        f"（¥{w_cpa:,.0f} vs 基準 ¥{b_cpa:,.0f}｜+{rel_inc * 100:.1f}%）"
                    ),
                    detail={
                        "trigger": "short_term_cpa_spike",
                        "recent_range": f"{w_start}〜{w_end}",
                        "baseline_range": f"{_fmt_date(b_start_d)}〜{_fmt_date(b_end_d)}",
                        "recent_active_days": w_days,
                        "baseline_active_days": b_days,
                        "recent_cost_jpy": int(round(w_cost)),
                        "recent_submits": int(round(w_submits)),
                        "baseline_cost_jpy": int(round(b_cost)),
                        "baseline_submits": int(round(b_submits)),
                        "relative_increase": round(rel_inc, 4),
                    },
                    recommended_page=TARGET_PAGE_DASHBOARD,
                    recommended_action=(
                        "チャネル別ダッシュボードで媒体別（Google/Meta/X）の CPA 推移と CVR 変化を確認し、"
                        "クリエイティブ疲労や入札単価高騰への対処を行ってください。"
                    ),
                ),
                True,
            )

    # 4. Warning: 直近 7 日 vs 初動除外後直前 14 日 (+20%) または 初動除外後募集累計 (+25%)
    candidates: list[tuple[float, str, str, float, int, float, float]] = []
    if (
        b_days >= cpa_cfg.baseline_min_active_days
        and b_cpa is not None
        and b_cpa > 0.0
        and b_submits >= cpa_cfg.warning_baseline_min_submits
        and w_cost >= cpa_cfg.warning_min_cost_jpy
        and w_submits >= cpa_cfg.warning_min_submits
    ):
        judged = True
        rel_inc = (w_cpa - b_cpa) / b_cpa
        if rel_inc + _FLOAT_EPS >= cpa_cfg.warning_relative_increase:
            candidates.append(
                (
                    rel_inc,
                    "rolling_7d_cpa_increase",
                    f"{_fmt_date(b_start_d)}〜{_fmt_date(b_end_d)}",
                    b_cpa,
                    b_days,
                    b_cost,
                    b_submits,
                )
            )

    if elapsed_days >= cpa_cfg.sustained_min_elapsed_days and baseline_floor_d < b_start_d:
        sb_days, sb_cost, sb_submits, sb_cpa = _sum_cpa_window(
            scope_df, _fmt_date(baseline_floor_d), _fmt_date(b_end_d)
        )
        if (
            sb_days >= cpa_cfg.baseline_min_active_days
            and sb_cpa is not None
            and sb_cpa > 0.0
            and sb_submits >= cpa_cfg.warning_baseline_min_submits
            and w_cost >= cpa_cfg.warning_min_cost_jpy
            and w_submits >= cpa_cfg.warning_min_submits
        ):
            judged = True
            rel_inc = (w_cpa - sb_cpa) / sb_cpa
            if rel_inc + _FLOAT_EPS >= cpa_cfg.sustained_warning_relative_increase:
                candidates.append(
                    (
                        rel_inc,
                        "sustained_cpa_increase",
                        f"{_fmt_date(baseline_floor_d)}〜{_fmt_date(b_end_d)}",
                        sb_cpa,
                        sb_days,
                        sb_cost,
                        sb_submits,
                    )
                )

    if not candidates:
        return None, judged

    candidates.sort(key=lambda item: item[0], reverse=True)
    rel_inc, trigger, b_range, ref_cpa, ref_days, ref_cost, ref_submits = candidates[0]
    kind_label = "継続的に上昇" if trigger == "sustained_cpa_increase" else "上昇"
    base_label = "募集累計基準" if trigger == "sustained_cpa_increase" else "直前基準"

    return (
        AlertEvent(
            reference_date=reference_date,
            rule_id=RULE_CPA_SPIKE,
            severity=SEVERITY_WARNING,
            term_id=term_id,
            course_name=course_name,
            scope_key=scope_key,
            scope_label=scope_label,
            metric_name="主指標 CPA",
            metric_badge=BADGE_CPA_GA4,
            current_value=w_cpa,
            baseline_value=ref_cpa,
            summary_text=(
                f"{course_name}（{term_id}）の {scope_label} CPA が直近{cpa_cfg.window_days}日で{kind_label}"
                f"（¥{w_cpa:,.0f} vs {base_label} ¥{ref_cpa:,.0f}｜+{rel_inc * 100:.1f}%）"
            ),
            detail={
                "trigger": trigger,
                "recent_range": f"{w_start}〜{w_end}",
                "baseline_range": b_range,
                "recent_active_days": w_days,
                "baseline_active_days": ref_days,
                "recent_cost_jpy": int(round(w_cost)),
                "recent_submits": int(round(w_submits)),
                "baseline_cost_jpy": int(round(ref_cost)),
                "baseline_submits": int(round(ref_submits)),
                "relative_increase": round(rel_inc, 4),
            },
            recommended_page=TARGET_PAGE_DASHBOARD,
            recommended_action="チャネル別ダッシュボードで媒体別 CPA・クリック効率・LP 側 CVR の変化を確認してください。",
        ),
        True,
    )


def _detect_budget_alerts_with_status(
    progress_row: pd.Series,
    *,
    reference_date: str,
    cpa_cfg: CpaAlertConfig,
) -> tuple[AlertEvent | None, int, list[str]]:
    """広告予算超過（Critical）および予算消化先行（Warning）を検知し、判定状況も返す。"""
    term_id = str(progress_row["term_id"])
    ad_budget = float(progress_row.get("ad_budget_jpy", 0) or 0)
    if ad_budget <= 0:
        return None, 0, []
    if bool(progress_row.get("ad_cost_is_missing", False)):
        return None, 0, [f"{term_id} 広告予算: 広告データ未取得/全欠損のため判定保留"]
    util_raw = progress_row.get("budget_utilization")
    if util_raw is None or pd.isna(util_raw):
        return None, 0, [f"{term_id} 広告予算: 予算消化率算出不可のため判定保留"]

    util = float(util_raw)
    ad_cost = float(progress_row.get("actual_ad_cost_jpy", 0) or 0)
    course_name = str(progress_row["course_name"])
    elapsed_days = int(progress_row.get("elapsed_days", 0) or 0)
    ach_raw = progress_row.get("achievement_rate")
    apps_missing_days = int(progress_row.get("apps_missing_days", 0) or 0)

    if util > cpa_cfg.budget_overrun_critical_ratio:
        return (
            AlertEvent(
                reference_date=reference_date,
                rule_id=RULE_CPA_SPIKE,
                severity=SEVERITY_CRITICAL,
                term_id=term_id,
                course_name=course_name,
                scope_key="budget",
                scope_label="講座全体（広告予算）",
                metric_name="広告予算消化率",
                metric_badge=BADGE_AD_ACTUAL,
                current_value=util,
                baseline_value=cpa_cfg.budget_overrun_critical_ratio,
                summary_text=(
                    f"{course_name}（{term_id}）の累積広告費が予算を超過しています"
                    f"（消化率 {util * 100:.1f}%｜¥{ad_cost:,.0f} / 予算 ¥{ad_budget:,.0f}）"
                ),
                detail={
                    "trigger": "budget_overrun",
                    "actual_ad_cost_jpy": int(round(ad_cost)),
                    "ad_budget_jpy": int(round(ad_budget)),
                    "budget_utilization": round(util, 4),
                },
                recommended_page=TARGET_PAGE_DASHBOARD,
                recommended_action="チャネル別ダッシュボードで媒体別消化額と CPA を確認し、予算上限調整または配信抑制を行ってください。",
            ),
            1,
            [],
        )

    skipped: list[str] = []
    if elapsed_days >= cpa_cfg.budget_ahead_min_elapsed_days:
        if bool(progress_row.get("apps_no_data", False)) or apps_missing_days > 0:
            skipped.append(
                f"{term_id} 予算消化先行: 申込実績データ欠損（{apps_missing_days}日）のため判定保留"
            )
            return None, 1, skipped
        if ach_raw is not None and pd.notna(ach_raw):
            ach = float(ach_raw)
            gap_pt = util - ach
            if gap_pt >= cpa_cfg.budget_ahead_warning_gap_pt:
                return (
                    AlertEvent(
                        reference_date=reference_date,
                        rule_id=RULE_CPA_SPIKE,
                        severity=SEVERITY_WARNING,
                        term_id=term_id,
                        course_name=course_name,
                        scope_key="budget",
                        scope_label="講座全体（広告予算）",
                        metric_name="予算消化先行（消化率 − 達成率）",
                        metric_badge=BADGE_AD_ACTUAL,
                        current_value=util,
                        baseline_value=ach,
                        summary_text=(
                            f"{course_name}（{term_id}）で広告予算の消化が目標達成率を大きく先行しています"
                            f"（予算消化 {util * 100:.1f}% vs 達成率 {ach * 100:.1f}%｜差 +{gap_pt * 100:.1f}pt）"
                        ),
                        detail={
                            "trigger": "budget_ahead_of_achievement",
                            "actual_ad_cost_jpy": int(round(ad_cost)),
                            "ad_budget_jpy": int(round(ad_budget)),
                            "budget_utilization": round(util, 4),
                            "achievement_rate": round(ach, 4),
                            "gap_pt": round(gap_pt, 4),
                            "elapsed_days": elapsed_days,
                        },
                        recommended_page=TARGET_PAGE_DASHBOARD,
                        recommended_action="チャネル別ダッシュボードで CPA 推移と広告配分を確認し、獲得効率の改善余地を点検してください。",
                    ),
                    1,
                    [],
                )
    return None, 1, skipped


def detect_cpa_alerts_with_coverage(
    res: DashboardAnalysisResult,
    progress_row: pd.Series,
    *,
    rec_start: str,
    reference_date: str,
    cpa_cfg: CpaAlertConfig,
) -> tuple[list[AlertEvent], int, list[str]]:
    """ルール③：CPA・予算異常検知とともに (events, judged_count, skipped_reasons) を返す。"""
    term_id = res.overall.term_id
    events: list[AlertEvent] = []
    judged_count = 0
    skipped_reasons: list[str] = []

    paid_df = res.paid_cpa_daily_df
    if not paid_df.empty:
        work = paid_df[paid_df["date"] <= str(reference_date)]
        channel_events: list[AlertEvent] = []
        any_channel_judged = False
        for ch in PAID_CHANNELS:
            ch_sub = work[work["channel_group"] == ch]
            ev, ch_judged = _evaluate_cpa_scope(
                ch_sub,
                term_id=term_id,
                course_name=res.overall.course_name,
                rec_start=rec_start,
                reference_date=reference_date,
                scope_key=ch,
                scope_label=ch,
                cpa_cfg=cpa_cfg,
            )
            if ch_judged:
                any_channel_judged = True
            if ev is not None:
                channel_events.append(ev)

        if channel_events:
            events.extend(channel_events)
            judged_count += 1
        else:
            total_ev, total_judged = _evaluate_cpa_scope(
                work,
                term_id=term_id,
                course_name=res.overall.course_name,
                rec_start=rec_start,
                reference_date=reference_date,
                scope_key="paid_total",
                scope_label="有料全体",
                cpa_cfg=cpa_cfg,
            )
            if total_ev is not None:
                events.append(total_ev)
                judged_count += 1
            elif any_channel_judged or total_judged:
                judged_count += 1
            else:
                skipped_reasons.append(f"{term_id} 有料 CPA: 有効日数・広告費・GA4本申込母数不足のため判定保留")
    else:
        skipped_reasons.append(f"{term_id} 有料 CPA: 有料チャネル広告・GA4 データ未取得のため判定保留")

    budget_ev, b_judged, b_skipped = _detect_budget_alerts_with_status(
        progress_row,
        reference_date=reference_date,
        cpa_cfg=cpa_cfg,
    )
    if budget_ev is not None:
        events.append(budget_ev)
    judged_count += b_judged
    skipped_reasons.extend(b_skipped)
    return events, judged_count, skipped_reasons


def detect_cpa_alerts(
    res: DashboardAnalysisResult,
    progress_row: pd.Series,
    *,
    rec_start: str,
    reference_date: str,
    cpa_cfg: CpaAlertConfig,
) -> list[AlertEvent]:
    """ルール③：有料チャネル別 CPA 高騰・CV ゼロ浪費・予算超過/消化先行を検知する。"""
    events, _, _ = detect_cpa_alerts_with_coverage(
        res, progress_row, rec_start=rec_start, reference_date=reference_date, cpa_cfg=cpa_cfg
    )
    return events
