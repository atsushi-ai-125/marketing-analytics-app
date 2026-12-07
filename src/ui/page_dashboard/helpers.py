"""画面 2（M-2）ダッシュボード共通の描画・整形ヘルパー。"""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import plotly.graph_objects as go

from src.ui.components import fmt_jpy

PAGE_ID_DASHBOARD = "dashboard"


def _format_cpa_cell(value: object, status: str) -> str:
    if value is None or pd.isna(value):
        return status
    return fmt_jpy(value)


def _add_missing_date_markers(fig: go.Figure, missing_dates: list[str]) -> None:
    """CPA 折れ線グラフ上に広告データ欠損日を灰色の縦帯＋ラベルで明示する（PDF 静止画対策）。"""
    for idx, d_str in enumerate(missing_dates):
        dt = datetime.strptime(d_str, "%Y-%m-%d")
        x0 = dt - timedelta(hours=12)
        x1 = dt + timedelta(hours=12)
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor="rgba(148, 163, 184, 0.28)",
            line_width=1,
            line_dash="dot",
            line_color="#64748b",
            annotation_text="欠損" if idx < 5 else None,
            annotation_position="top",
            annotation_font_size=11,
            annotation_font_color="#475569",
        )


def _split_contiguous_valid_segments(df: pd.DataFrame, value_col: str) -> list[pd.DataFrame]:
    """NaN（欠損日）を境目に連続した有効区間へ分割する（積み上げ面グラフの欠損跨ぎ防止用）。"""
    if df.empty:
        return []
    ordered = df.sort_values("date").reset_index(drop=True)
    valid = ordered[value_col].notna().tolist()
    segments: list[pd.DataFrame] = []
    seg_start: int | None = None
    for idx, is_ok in enumerate(valid):
        if is_ok and seg_start is None:
            seg_start = idx
        elif not is_ok and seg_start is not None:
            segments.append(ordered.iloc[seg_start:idx])
            seg_start = None
    if seg_start is not None:
        segments.append(ordered.iloc[seg_start:])
    return segments
