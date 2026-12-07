"""ルール②：目標進捗ペース指数 R = A / S(p) の乖離検知。"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.alerts.models import (
    AlertEvent,
    PaceAlertConfig,
    RULE_PACE_DEVIATION,
    SEVERITY_CRITICAL,
    SEVERITY_WARNING,
    TARGET_PAGE_PROGRESS,
)
from src.analytics.constants import BADGE_REFERENCE_CURVE, BADGE_REFERENCE_LINEAR
from src.analytics.progress import ReferenceCurveModel


def detect_pace_alerts_with_coverage(
    progress_row: pd.Series,
    curve_model: ReferenceCurveModel,
    *,
    reference_date: str,
    pace_cfg: PaceAlertConfig,
) -> tuple[list[AlertEvent], int, list[str]]:
    """目標進捗ペース指数 R の乖離を検知し、(events, judged_count, skipped_reasons) を返す。"""
    term_id = str(progress_row["term_id"])
    if str(progress_row.get("term_state", "")) != "募集中":
        return [], 0, []
    if bool(progress_row.get("apps_no_data", False)):
        return [], 0, [f"{term_id} 目標ペース: 申込実績データ未取得のため判定保留"]

    apps_missing_days = int(progress_row.get("apps_missing_days", 0) or 0)
    pace_index_raw = progress_row.get("pace_index")
    if apps_missing_days > 0 or pace_index_raw is None or pd.isna(pace_index_raw):
        return [], 0, [f"{term_id} 目標ペース: 申込データ欠損または基準未定義のため判定保留"]

    elapsed_days = int(progress_row.get("elapsed_days", 0) or 0)
    elapsed_ratio = float(progress_row.get("elapsed_ratio", 0.0) or 0.0)
    if elapsed_days < pace_cfg.min_elapsed_days or elapsed_ratio < pace_cfg.min_elapsed_ratio:
        return [], 0, [f"{term_id} 目標ペース: 募集初期ガード（経過{elapsed_days}日）のため判定保留"]

    pace_index = float(pace_index_raw)
    remaining_days = int(progress_row.get("remaining_days", 0) or 0)
    actual_apps = int(progress_row.get("actual_applications", 0) or 0)
    target_apps = int(progress_row.get("target_applications", 0) or 0)
    ach_rate = float(progress_row.get("achievement_rate", 0.0) or 0.0)
    exp_rate = float(progress_row.get("expected_achievement_rate", 0.0) or 0.0)
    req_pace = progress_row.get("required_daily_pace")
    rec_7d = progress_row.get("recent_7d_avg")

    severity: str | None = None
    trigger = ""
    if pace_index < pace_cfg.critical_pace_index:
        severity = SEVERITY_CRITICAL
        trigger = "severe_pace_delay"
    elif (
        remaining_days <= pace_cfg.critical_near_deadline_days
        and pace_index < pace_cfg.critical_near_deadline_pace_index
    ):
        severity = SEVERITY_CRITICAL
        trigger = "near_deadline_delay"
    elif pace_index < pace_cfg.warning_pace_index:
        severity = SEVERITY_WARNING
        trigger = "moderate_pace_delay"

    if severity is None:
        return [], 1, []

    course_name = str(progress_row["course_name"])
    badge = BADGE_REFERENCE_LINEAR if curve_model.uses_linear_fallback else BADGE_REFERENCE_CURVE
    reason_suffix = (
        f"（締切まで残{remaining_days}日）" if trigger == "near_deadline_delay" else f"（残{remaining_days}日）"
    )
    summary_text = (
        f"{course_name}（{term_id}）の目標進捗が参考カーブ基準を下回っています"
        f"{reason_suffix}（進捗指数 R={pace_index:.2f}｜実績 {ach_rate * 100:.1f}% vs 参考基準 {exp_rate * 100:.1f}%）"
    )

    detail: dict[str, Any] = {
        "trigger": trigger,
        "elapsed_days": elapsed_days,
        "elapsed_ratio": round(elapsed_ratio, 4),
        "remaining_days": remaining_days,
        "actual_applications": actual_apps,
        "target_applications": target_apps,
        "achievement_rate": round(ach_rate, 4),
        "expected_achievement_rate": round(exp_rate, 4),
        "pace_index": round(pace_index, 4),
        "required_daily_pace": (
            round(float(req_pace), 2) if (req_pace is not None and pd.notna(req_pace)) else None
        ),
        "recent_7d_avg": (
            round(float(rec_7d), 2) if (rec_7d is not None and pd.notna(rec_7d)) else None
        ),
        "curve_description": curve_model.description,
        "caution_note": (
            "過去実績カーブは確認優先度をつけるための【参考基準】です。"
            "広告投下時期・告知タイミング・季節要因と併せて総合判断してください。"
        ),
    }

    return (
        [
            AlertEvent(
                reference_date=reference_date,
                rule_id=RULE_PACE_DEVIATION,
                severity=severity,
                term_id=term_id,
                course_name=course_name,
                scope_key="pace",
                scope_label="講座全体（募集中）",
                metric_name="進捗ペース指数 R",
                metric_badge=badge,
                current_value=pace_index,
                baseline_value=1.0,
                summary_text=summary_text,
                detail=detail,
                recommended_page=TARGET_PAGE_PROGRESS,
                recommended_action=(
                    "目標進捗一覧で必要日次ペースと直近7日平均・予算消化率を確認し、"
                    "前回募集比較やファネル分析で集客量不足か CVR 低下かを切り分けてください。"
                ),
            )
        ],
        1,
        [],
    )


def detect_pace_alerts(
    progress_row: pd.Series,
    curve_model: ReferenceCurveModel,
    *,
    reference_date: str,
    pace_cfg: PaceAlertConfig,
) -> list[AlertEvent]:
    """目標進捗ペース指数 R の乖離（大幅遅れ・締切近接遅れ・要注意）を検知する。"""
    events, _, _ = detect_pace_alerts_with_coverage(
        progress_row, curve_model, reference_date=reference_date, pace_cfg=pace_cfg
    )
    return events
