"""Streamlit 非依存の共通数値フォーマッタ。

UI 層（src/ui/components/formatters.py）とヘッドレス分析・要約層（src/insights/）で
丸め・単位換算・符号付き表記を 100% 共有するための単一ソース。
"""

from __future__ import annotations

import pandas as pd


def fmt_int(value: object, missing: str = "—") -> str:
    """整数を 3 桁カンマ区切りで整形する。"""
    if value is None or pd.isna(value):
        return missing
    return f"{int(round(float(value))):,}"


def fmt_signed_int(value: object, missing: str = "—") -> str:
    """符号付き整数を 3 桁カンマ区切りで整形する（正値のみ '+' 付与）。"""
    if value is None or pd.isna(value):
        return missing
    v = int(round(float(value)))
    sign = "+" if v > 0 else ""
    return f"{sign}{v:,}"


def fmt_jpy(value: object, missing: str = "—") -> str:
    """日本円を `¥1,234` 形式で整形する。"""
    if value is None or pd.isna(value):
        return missing
    return f"¥{int(round(float(value))):,}"


def fmt_signed_jpy(value: object, missing: str = "—") -> str:
    """符号付き日本円を `+¥450` / `-¥1,200` / `¥0` 形式で整形する。"""
    if value is None or pd.isna(value):
        return missing
    v = int(round(float(value)))
    if v > 0:
        return f"+¥{v:,}"
    if v < 0:
        return f"-¥{abs(v):,}"
    return "¥0"


def fmt_pct(value: object, digits: int = 1, missing: str = "—") -> str:
    """比率（0.123 → 12.3%）をパーセント表記で整形する。"""
    if value is None or pd.isna(value):
        return missing
    return f"{float(value) * 100:.{digits}f}%"


def fmt_signed_pct(value: object, digits: int = 1, missing: str = "—") -> str:
    """相対変化率（0.152 → +15.2%）を符号付きパーセント表記で整形する。"""
    if value is None or pd.isna(value):
        return missing
    v = float(value) * 100.0
    sign = "+" if v > 0 else ""
    return f"{sign}{v:.{digits}f}%"


def fmt_signed_pct_pt(value: object, digits: int = 1, missing: str = "—") -> str:
    """割合の差分（0.030 → +3.0pt）を符号付きポイント差で整形する。"""
    if value is None or pd.isna(value):
        return missing
    v = float(value) * 100.0
    sign = "+" if v > 0 else ""
    return f"{sign}{v:.{digits}f}pt"


def fmt_float(value: object, digits: int = 1, suffix: str = "", missing: str = "—") -> str:
    """浮動小数点数を指定桁数で整形する。"""
    if value is None or pd.isna(value):
        return missing
    return f"{float(value):,.{digits}f}{suffix}"
