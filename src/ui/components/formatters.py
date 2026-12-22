"""共通 UI 数値フォーマッタ・粒度サフィックス・時系列孤立点判定。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from src.analytics.constants import (
    GRANULARITY_ROLLING_7D,
    GRANULARITY_WEEKLY,
    PACE_DELAY_THRESHOLD,
)
from src.analytics.formatters import (
    fmt_float,
    fmt_int,
    fmt_jpy,
    fmt_pct,
    fmt_signed_int,
    fmt_signed_jpy,
    fmt_signed_pct,
    fmt_signed_pct_pt,
)
from src.ui.components.styles import STATUS_BADGE_MAP

if TYPE_CHECKING:
    from src.alerts.models import AlertRulesConfig


__all__ = [
    "fmt_float",
    "fmt_int",
    "fmt_jpy",
    "fmt_pct",
    "fmt_signed_int",
    "fmt_signed_jpy",
    "fmt_signed_pct",
    "fmt_signed_pct_pt",
    "fmt_status_badge",
    "format_pace_alert_threshold_note",
    "granularity_suffix",
    "has_isolated_valid_point",
]


def fmt_status_badge(status: str) -> str:
    return STATUS_BADGE_MAP.get(status, status)


def format_pace_alert_threshold_note(cfg: AlertRulesConfig) -> str:
    """目標進捗一覧とアラート画面で共有する、目標ペース緊急通知基準の補足文を生成する。"""
    p = cfg.pace
    return (
        f"目標ペース「緊急」の通知基準は R<{p.critical_pace_index:.2f}"
        f"（締切{p.critical_near_deadline_days}日以内 R<{p.critical_near_deadline_pace_index:.2f}）です"
        f"（目標進捗一覧の 🔴 遅れは R<{PACE_DELAY_THRESHOLD:.2f}／通知疲れ防止のため別設定）。"
    )


def granularity_suffix(granularity: str, is_sessions: bool = False) -> str:
    if granularity == GRANULARITY_ROLLING_7D:
        return "（7日ローリング1日平均）" if is_sessions else "（7日ローリング合算）"
    if granularity == GRANULARITY_WEEKLY:
        return "（週次合計）" if is_sessions else "（週次合算）"
    return "（日次）"


def has_isolated_valid_point(y_series: pd.Series) -> bool:
    """有効値が 1 点のみ、または前後に欠損が挟まれた孤立点がある場合に True を返す。"""
    valid = pd.to_numeric(y_series, errors="coerce").notna().tolist()
    n = len(valid)
    for idx, is_ok in enumerate(valid):
        if not is_ok:
            continue
        prev_ok = idx > 0 and valid[idx - 1]
        next_ok = idx + 1 < n and valid[idx + 1]
        if not prev_ok and not next_ok:
            return True
    return False
