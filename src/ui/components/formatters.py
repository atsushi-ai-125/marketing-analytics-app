"""共通 UI 数値フォーマッタ・粒度サフィックス・時系列孤立点判定。"""

from __future__ import annotations

import pandas as pd

from src.analytics.constants import GRANULARITY_ROLLING_7D, GRANULARITY_WEEKLY
from src.ui.components.styles import STATUS_BADGE_MAP


def fmt_int(value: object, missing: str = "—") -> str:
    if value is None or pd.isna(value):
        return missing
    return f"{int(round(float(value))):,}"


def fmt_signed_int(value: object, missing: str = "—") -> str:
    if value is None or pd.isna(value):
        return missing
    v = int(round(float(value)))
    sign = "+" if v > 0 else ""
    return f"{sign}{v:,}"


def fmt_jpy(value: object, missing: str = "—") -> str:
    if value is None or pd.isna(value):
        return missing
    return f"¥{int(round(float(value))):,}"


def fmt_pct(value: object, digits: int = 1, missing: str = "—") -> str:
    if value is None or pd.isna(value):
        return missing
    return f"{float(value) * 100:.{digits}f}%"


def fmt_signed_pct_pt(value: object, digits: int = 1, missing: str = "—") -> str:
    if value is None or pd.isna(value):
        return missing
    v = float(value) * 100.0
    sign = "+" if v > 0 else ""
    return f"{sign}{v:.{digits}f}pt"


def fmt_float(value: object, digits: int = 1, suffix: str = "", missing: str = "—") -> str:
    if value is None or pd.isna(value):
        return missing
    return f"{float(value):,.{digits}f}{suffix}"


def fmt_status_badge(status: str) -> str:
    return STATUS_BADGE_MAP.get(status, status)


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
