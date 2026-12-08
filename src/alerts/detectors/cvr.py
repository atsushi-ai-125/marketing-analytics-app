"""ルール①：CVR（②申込完了率・①フォーム遷移率）の急落・継続悪化検知。"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd

from src.alerts.detectors.cvr_channel import (
    attach_affected_channels_to_overall_event,
    detect_channel_cvr_drops,
)
from src.alerts.models import (
    AlertEvent,
    CvrAlertConfig,
    CvrMetricRuleConfig,
    RULE_CVR_DROP,
    SEVERITY_CRITICAL,
    SEVERITY_WARNING,
    TARGET_PAGE_FUNNEL,
)
from src.analytics.channel_metrics.models import DashboardAnalysisResult, safe_div
from src.analytics.constants import BADGE_GA4

_FLOAT_EPS = 1e-12


def _parse_date(val: str) -> date:
    return datetime.strptime(str(val), "%Y-%m-%d").date()


def _fmt_date(d: date) -> str:
    return d.strftime("%Y-%m-%d")


def _window_range(end_d: date, days: int) -> tuple[str, str]:
    start_d = end_d - timedelta(days=days - 1)
    return _fmt_date(start_d), _fmt_date(end_d)


def _sum_ga4_window(
    daily_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    num_col: str,
    den_col: str,
) -> tuple[int, float, float, float | None]:
    """指定期間内の有効日数・分子合計・分母合計・合算率を返す。"""
    sub = daily_df[(daily_df["date"] >= start_date) & (daily_df["date"] <= end_date)]
    if sub.empty:
        return 0, 0.0, 0.0, None
    active_days = int(sub["date"].nunique())
    num_sum = float(sub[num_col].sum())
    den_sum = float(sub[den_col].sum())
    return active_days, num_sum, den_sum, safe_div(num_sum, den_sum)


def _check_critical_cvr_drop(
    daily_df: pd.DataFrame,
    *,
    term_id: str,
    course_name: str,
    rec_start_d: date,
    ref_d: date,
    reference_date: str,
    metric_key: str,
    metric_name: str,
    scope_label: str,
    num_col: str,
    den_col: str,
    den_label: str,
    rule_cfg: CvrMetricRuleConfig,
    cvr_cfg: CvrAlertConfig,
) -> tuple[AlertEvent | None, bool]:
    """直近短期窓 vs 直前ベースラインでの急落（Critical）を評価し、(イベント, 判定可能だったか) を返す。"""
    c_start, c_end = _window_range(ref_d, rule_cfg.critical_window_days)
    cb_end_d = _parse_date(c_start) - timedelta(days=1)
    cb_start_d = max(rec_start_d, cb_end_d - timedelta(days=cvr_cfg.baseline_days - 1))
    if cb_start_d > cb_end_d:
        return None, False

    c_days, c_num, c_den, c_rate = _sum_ga4_window(daily_df, c_start, c_end, num_col, den_col)
    cb_days, cb_num, cb_den, cb_rate = _sum_ga4_window(
        daily_df, _fmt_date(cb_start_d), _fmt_date(cb_end_d), num_col, den_col
    )
    if (
        c_days < rule_cfg.critical_min_active_days
        or c_den < rule_cfg.critical_min_denominator
        or cb_days < cvr_cfg.baseline_min_active_days
        or cb_den < rule_cfg.critical_min_denominator
        or c_rate is None
        or cb_rate is None
        or cb_rate <= 0.0
    ):
        return None, False

    abs_drop = cb_rate - c_rate
    rel_drop = abs_drop / cb_rate
    if (
        rel_drop + _FLOAT_EPS < rule_cfg.critical_relative_drop
        or abs_drop + _FLOAT_EPS < rule_cfg.critical_absolute_drop_pt
    ):
        return None, True

    return (
        AlertEvent(
            reference_date=reference_date,
            rule_id=RULE_CVR_DROP,
            severity=SEVERITY_CRITICAL,
            term_id=term_id,
            course_name=course_name,
            scope_key=metric_key,
            scope_label=scope_label,
            metric_name=metric_name,
            metric_badge=BADGE_GA4,
            current_value=c_rate,
            baseline_value=cb_rate,
            summary_text=(
                f"{course_name}（{term_id}）の{metric_name}が直近{rule_cfg.critical_window_days}日で急落"
                f"（{c_rate * 100:.1f}% vs 基準 {cb_rate * 100:.1f}%｜相対 {-rel_drop * 100:.1f}% / {-abs_drop * 100:.1f}pt）"
            ),
            detail={
                "trigger": "short_term_drop",
                "recent_range": f"{c_start}〜{c_end}",
                "baseline_range": f"{_fmt_date(cb_start_d)}〜{_fmt_date(cb_end_d)}",
                "recent_active_days": c_days,
                "baseline_active_days": cb_days,
                "recent_denominator": int(c_den),
                "recent_numerator": int(c_num),
                "baseline_denominator": int(cb_den),
                "baseline_numerator": int(cb_num),
                "denominator_label": den_label,
                "relative_drop": round(rel_drop, 4),
                "absolute_drop_pt": round(abs_drop, 4),
            },
            recommended_page=TARGET_PAGE_FUNNEL,
            recommended_action=(
                "ファネル分析画面で全チャネル一斉の低下（フォーム障害・計測タグ不具合疑い）か、"
                "特定チャネルのみの低下かを直ちに切り分けてください。"
            ),
        ),
        True,
    )


def _check_warning_cvr_drop(
    daily_df: pd.DataFrame,
    *,
    term_id: str,
    course_name: str,
    rec_start: str,
    rec_start_d: date,
    ref_d: date,
    reference_date: str,
    metric_key: str,
    metric_name: str,
    scope_label: str,
    num_col: str,
    den_col: str,
    den_label: str,
    rule_cfg: CvrMetricRuleConfig,
    cvr_cfg: CvrAlertConfig,
) -> tuple[AlertEvent | None, bool]:
    """中期低下（直近 7 日 vs 直前 14 日）および継続的悪化（vs 募集期間累計）を評価し、(イベント, 判定可能だったか) を返す。"""
    elapsed_days = (ref_d - rec_start_d).days + 1
    w_start, w_end = _window_range(ref_d, rule_cfg.warning_window_days)
    wb_end_d = _parse_date(w_start) - timedelta(days=1)
    w_days, w_num, w_den, w_rate = _sum_ga4_window(daily_df, w_start, w_end, num_col, den_col)
    if (
        w_days < rule_cfg.warning_min_active_days
        or w_den < rule_cfg.warning_min_denominator
        or w_rate is None
        or wb_end_d < rec_start_d
    ):
        return None, False

    judged = False
    candidates: list[tuple[float, str, str, float, int, float, float, float, float]] = []

    recent_base_start_d = max(rec_start_d, wb_end_d - timedelta(days=cvr_cfg.baseline_days - 1))
    rb_days, rb_num, rb_den, rb_rate = _sum_ga4_window(
        daily_df, _fmt_date(recent_base_start_d), _fmt_date(wb_end_d), num_col, den_col
    )
    if (
        rb_days >= cvr_cfg.baseline_min_active_days
        and rb_den >= rule_cfg.warning_min_denominator
        and rb_rate is not None
        and rb_rate > 0.0
    ):
        judged = True
        abs_drop = rb_rate - w_rate
        rel_drop = abs_drop / rb_rate
        if (
            rel_drop + _FLOAT_EPS >= rule_cfg.warning_relative_drop
            and abs_drop + _FLOAT_EPS >= rule_cfg.warning_absolute_drop_pt
        ):
            candidates.append(
                (
                    rel_drop,
                    "rolling_7d_drop",
                    f"{_fmt_date(recent_base_start_d)}〜{_fmt_date(wb_end_d)}",
                    rb_rate,
                    rb_days,
                    rb_den,
                    rb_num,
                    rel_drop,
                    abs_drop,
                )
            )

    if elapsed_days >= cvr_cfg.sustained_min_elapsed_days and rec_start_d < recent_base_start_d:
        sb_days, sb_num, sb_den, sb_rate = _sum_ga4_window(
            daily_df, rec_start, _fmt_date(wb_end_d), num_col, den_col
        )
        if (
            sb_days >= cvr_cfg.baseline_min_active_days
            and sb_den >= rule_cfg.warning_min_denominator
            and sb_rate is not None
            and sb_rate > 0.0
        ):
            judged = True
            abs_drop = sb_rate - w_rate
            rel_drop = abs_drop / sb_rate
            if (
                rel_drop + _FLOAT_EPS >= rule_cfg.sustained_warning_relative_drop
                and abs_drop + _FLOAT_EPS >= rule_cfg.sustained_warning_absolute_drop_pt
            ):
                candidates.append(
                    (
                        rel_drop,
                        "sustained_drop",
                        f"{rec_start}〜{_fmt_date(wb_end_d)}",
                        sb_rate,
                        sb_days,
                        sb_den,
                        sb_num,
                        rel_drop,
                        abs_drop,
                    )
                )

    if not candidates:
        return None, judged

    candidates.sort(key=lambda item: item[0], reverse=True)
    _, trigger, b_range, b_rate, b_days, b_den, b_num, rel_drop, abs_drop = candidates[0]
    kind_label = "継続的に低下" if trigger == "sustained_drop" else "低下"
    base_label = "募集累計基準" if trigger == "sustained_drop" else "直前基準"

    return (
        AlertEvent(
            reference_date=reference_date,
            rule_id=RULE_CVR_DROP,
            severity=SEVERITY_WARNING,
            term_id=term_id,
            course_name=course_name,
            scope_key=metric_key,
            scope_label=scope_label,
            metric_name=metric_name,
            metric_badge=BADGE_GA4,
            current_value=w_rate,
            baseline_value=b_rate,
            summary_text=(
                f"{course_name}（{term_id}）の{metric_name}が直近{rule_cfg.warning_window_days}日で{kind_label}"
                f"（{w_rate * 100:.1f}% vs {base_label} {b_rate * 100:.1f}%｜相対 {-rel_drop * 100:.1f}% / {-abs_drop * 100:.1f}pt）"
            ),
            detail={
                "trigger": trigger,
                "recent_range": f"{w_start}〜{w_end}",
                "baseline_range": b_range,
                "recent_active_days": w_days,
                "baseline_active_days": b_days,
                "recent_denominator": int(w_den),
                "recent_numerator": int(w_num),
                "baseline_denominator": int(b_den),
                "baseline_numerator": int(b_num),
                "denominator_label": den_label,
                "relative_drop": round(rel_drop, 4),
                "absolute_drop_pt": round(abs_drop, 4),
            },
            recommended_page=TARGET_PAGE_FUNNEL,
            recommended_action=(
                "ファネル分析画面で直近の時期別推移とチャネル別効率を確認し、LP 訴求・フォーム導線・流入構成の変化を点検してください。"
            ),
        ),
        True,
    )


def detect_cvr_alerts_with_coverage(
    res: DashboardAnalysisResult,
    *,
    rec_start: str,
    reference_date: str,
    cvr_cfg: CvrAlertConfig,
) -> tuple[list[AlertEvent], int, list[str]]:
    """ルール①：CVR の異常検知とともに (events, judged_count, skipped_reasons) を返す。"""
    term_id = res.overall.term_id
    ch_df = res.channel_daily_df
    if ch_df.empty:
        return [], 0, [f"{term_id} CVR: GA4 データ未取得のため判定保留"]

    work = ch_df[ch_df["date"] <= str(reference_date)].copy()
    if cvr_cfg.exclude_unassigned:
        work = work[work["channel_group"] != "Unassigned"]
        if work.empty:
            return [], 0, [f"{term_id} CVR: Unassigned 除外後に有効な GA4 データがないため判定保留"]

    valid = work[work["sessions"].notna()]
    if valid.empty:
        return [], 0, [f"{term_id} CVR: 有効な GA4 セッションデータがないため判定保留"]

    daily = (
        valid.groupby("date", as_index=False)
        .agg(
            sessions=("sessions", "sum"),
            form_start=("form_start", "sum"),
            application_submit=("application_submit", "sum"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )

    ref_d = _parse_date(reference_date)
    rec_start_d = _parse_date(rec_start)
    scope_label = "全チャネル合算（Unassigned除外）" if cvr_cfg.exclude_unassigned else "全チャネル合算"

    events: list[AlertEvent] = []
    judged_count = 0
    skipped_reasons: list[str] = []
    metric_specs = (
        (
            "completion_rate",
            "②申込完了率（GA4）",
            "application_submit",
            "form_start",
            "フォーム遷移数",
            cvr_cfg.completion_rate,
            cvr_cfg.channel_completion_rate,
        ),
        (
            "form_start_rate",
            "①フォーム遷移率（GA4）",
            "form_start",
            "sessions",
            "セッション数",
            cvr_cfg.form_start_rate,
            cvr_cfg.channel_form_start_rate,
        ),
    )
    for m_key, m_name, num_col, den_col, den_label, rule_cfg, ch_rule_cfg in metric_specs:
        ch_events, ch_judged = detect_channel_cvr_drops(
            valid,
            term_id=term_id,
            course_name=res.overall.course_name,
            rec_start_d=rec_start_d,
            ref_d=ref_d,
            reference_date=reference_date,
            metric_key=m_key,
            metric_name=m_name,
            num_col=num_col,
            den_col=den_col,
            den_label=den_label,
            ch_rule_cfg=ch_rule_cfg,
            cvr_cfg=cvr_cfg,
        )

        crit, crit_judged = _check_critical_cvr_drop(
            daily,
            term_id=term_id,
            course_name=res.overall.course_name,
            rec_start_d=rec_start_d,
            ref_d=ref_d,
            reference_date=reference_date,
            metric_key=m_key,
            metric_name=m_name,
            scope_label=scope_label,
            num_col=num_col,
            den_col=den_col,
            den_label=den_label,
            rule_cfg=rule_cfg,
            cvr_cfg=cvr_cfg,
        )
        if crit is not None:
            events.append(attach_affected_channels_to_overall_event(crit, ch_events))
            judged_count += 1
            continue

        warn, warn_judged = _check_warning_cvr_drop(
            daily,
            term_id=term_id,
            course_name=res.overall.course_name,
            rec_start=rec_start,
            rec_start_d=rec_start_d,
            ref_d=ref_d,
            reference_date=reference_date,
            metric_key=m_key,
            metric_name=m_name,
            scope_label=scope_label,
            num_col=num_col,
            den_col=den_col,
            den_label=den_label,
            rule_cfg=rule_cfg,
            cvr_cfg=cvr_cfg,
        )
        if warn is not None:
            events.append(attach_affected_channels_to_overall_event(warn, ch_events))
            judged_count += 1
        elif ch_events:
            events.extend(ch_events)
            judged_count += 1
        elif crit_judged or warn_judged or ch_judged:
            judged_count += 1
        else:
            skipped_reasons.append(f"{term_id} {m_name}: 有効日数または{den_label}母数不足のため判定保留")
    return events, judged_count, skipped_reasons


def detect_cvr_alerts(
    res: DashboardAnalysisResult,
    *,
    rec_start: str,
    reference_date: str,
    cvr_cfg: CvrAlertConfig,
) -> list[AlertEvent]:
    """ルール①：CVR（②申込完了率・①フォーム遷移率）の急落・継続悪化を検知する。"""
    events, _, _ = detect_cvr_alerts_with_coverage(
        res, rec_start=rec_start, reference_date=reference_date, cvr_cfg=cvr_cfg
    )
    return events
