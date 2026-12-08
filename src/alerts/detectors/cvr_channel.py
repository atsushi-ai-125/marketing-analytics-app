"""ルール①補助：チャネル別（Unassigned 除外）の短期 3 日合算 CVR 急落検知（Warning）。

全体合算では大規模チャネルに希釈される特定チャネルの局所異常（SNS 拡散による低関心層流入急増や
特定経路の導線不具合など）を捕捉する。同一指標で全体アラートも成立している場合は、
通知を全体 1 件へ集約し、該当チャネルを全体アラートの内訳へ保持する。
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta

import pandas as pd

from src.alerts.models import (
    AlertEvent,
    CvrAlertConfig,
    CvrChannelRuleConfig,
    RULE_CVR_DROP,
    SEVERITY_WARNING,
    TARGET_PAGE_FUNNEL,
)
from src.analytics.channel_metrics.models import safe_div
from src.analytics.constants import BADGE_GA4

_FLOAT_EPS = 1e-12


def _fmt_date(d: date) -> str:
    return d.strftime("%Y-%m-%d")


def _sum_channel_window(
    ch_daily: pd.DataFrame,
    start_date: str,
    end_date: str,
    num_col: str,
    den_col: str,
) -> tuple[int, float, float, float | None]:
    sub = ch_daily[(ch_daily["date"] >= start_date) & (ch_daily["date"] <= end_date)]
    if sub.empty:
        return 0, 0.0, 0.0, None
    active_days = int(sub["date"].nunique())
    num_sum = float(sub[num_col].sum())
    den_sum = float(sub[den_col].sum())
    return active_days, num_sum, den_sum, safe_div(num_sum, den_sum)


def detect_channel_cvr_drops(
    valid_df: pd.DataFrame,
    *,
    term_id: str,
    course_name: str,
    rec_start_d: date,
    ref_d: date,
    reference_date: str,
    metric_key: str,
    metric_name: str,
    num_col: str,
    den_col: str,
    den_label: str,
    ch_rule_cfg: CvrChannelRuleConfig,
    cvr_cfg: CvrAlertConfig,
) -> tuple[list[AlertEvent], bool]:
    """チャネル別の直近短期合算 CVR 急落 Warning イベントと、1 チャネル以上評価可能だったかを返す。"""
    if not ch_rule_cfg.enabled or valid_df.empty:
        return [], False

    w_start_d = ref_d - timedelta(days=ch_rule_cfg.window_days - 1)
    w_start = _fmt_date(w_start_d)
    w_end = _fmt_date(ref_d)
    b_end_d = w_start_d - timedelta(days=1)
    b_start_d = max(rec_start_d, b_end_d - timedelta(days=cvr_cfg.baseline_days - 1))
    if b_start_d > b_end_d:
        return [], False

    b_start = _fmt_date(b_start_d)
    b_end = _fmt_date(b_end_d)

    events: list[AlertEvent] = []
    any_judged = False
    channels = sorted(str(c) for c in valid_df["channel_group"].dropna().unique())
    for ch in channels:
        ch_sub = valid_df[valid_df["channel_group"] == ch]
        ch_daily = (
            ch_sub.groupby("date", as_index=False)
            .agg(
                sessions=("sessions", "sum"),
                form_start=("form_start", "sum"),
                application_submit=("application_submit", "sum"),
            )
            .sort_values("date")
            .reset_index(drop=True)
        )
        w_days, w_num, w_den, w_rate = _sum_channel_window(ch_daily, w_start, w_end, num_col, den_col)
        b_days, b_num, b_den, b_rate = _sum_channel_window(ch_daily, b_start, b_end, num_col, den_col)
        if (
            w_days < ch_rule_cfg.min_active_days
            or w_den < ch_rule_cfg.min_denominator
            or b_days < cvr_cfg.baseline_min_active_days
            or b_den < ch_rule_cfg.baseline_min_denominator
            or w_rate is None
            or b_rate is None
            or b_rate <= 0.0
        ):
            continue

        any_judged = True
        abs_drop = b_rate - w_rate
        rel_drop = abs_drop / b_rate
        if (
            rel_drop + _FLOAT_EPS < ch_rule_cfg.relative_drop
            or abs_drop + _FLOAT_EPS < ch_rule_cfg.absolute_drop_pt
        ):
            continue

        events.append(
            AlertEvent(
                reference_date=reference_date,
                rule_id=RULE_CVR_DROP,
                severity=SEVERITY_WARNING,
                term_id=term_id,
                course_name=course_name,
                scope_key=f"{ch}:{metric_key}",
                scope_label=f"{ch}（チャネル別）",
                metric_name=metric_name,
                metric_badge=BADGE_GA4,
                current_value=w_rate,
                baseline_value=b_rate,
                summary_text=(
                    f"{course_name}（{term_id}）の {ch} で{metric_name}が直近{ch_rule_cfg.window_days}日に低下"
                    f"（{w_rate * 100:.1f}% vs 基準 {b_rate * 100:.1f}%｜相対 {-rel_drop * 100:.1f}% / {-abs_drop * 100:.1f}pt）"
                ),
                detail={
                    "trigger": "channel_short_term_drop",
                    "channel_group": ch,
                    "recent_range": f"{w_start}〜{w_end}",
                    "baseline_range": f"{b_start}〜{b_end}",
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
                    f"ファネル分析画面で {ch} の流入急増（低関心層の増加）か導線不具合かを確認してください。"
                ),
            )
        )
    return events, any_judged


def attach_affected_channels_to_overall_event(
    overall_ev: AlertEvent,
    channel_events: list[AlertEvent],
) -> AlertEvent:
    """全体 CVR アラートと同時成立したチャネル別低下を内訳へ統合し、重複通知を防ぐ。"""
    if not channel_events:
        return overall_ev

    affected = [
        {
            "channel_group": str(ev.detail.get("channel_group", ev.scope_label)),
            "current_rate": round(float(ev.current_value), 4) if ev.current_value is not None else None,
            "baseline_rate": round(float(ev.baseline_value), 4) if ev.baseline_value is not None else None,
            "relative_drop": ev.detail.get("relative_drop"),
            "absolute_drop_pt": ev.detail.get("absolute_drop_pt"),
        }
        for ev in channel_events
    ]
    ch_labels = [
        f"{item['channel_group']} ({-float(item['relative_drop']) * 100:.0f}%)"
        if item["relative_drop"] is not None
        else str(item["channel_group"])
        for item in affected
    ]
    merged_detail = dict(overall_ev.detail)
    merged_detail["affected_channels"] = affected
    merged_summary = f"{overall_ev.summary_text}｜主な低下チャネル: {', '.join(ch_labels)}"
    return replace(overall_ev, summary_text=merged_summary, detail=merged_detail)
