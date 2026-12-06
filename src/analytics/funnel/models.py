"""ファネル分析（R-1）の共通対象回特定ロジックとデータモデル。"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


def find_previous_term(master_df: pd.DataFrame, term_id: str) -> pd.Series | None:
    """同一講座（course_id）における直前の募集回を返す（R-1 / R-3 共通）。

    対象募集回より recruitment_start が早い同一 course_id のうち、最も新しい募集回を返す。
    存在しない場合は None を返す。
    """
    if master_df.empty or "term_id" not in master_df.columns:
        return None
    target_rows = master_df[master_df["term_id"] == term_id]
    if target_rows.empty:
        return None
    target = target_rows.iloc[0]
    course_id = str(target["course_id"])
    target_start = str(target["recruitment_start"])

    candidates = master_df[
        (master_df["course_id"] == course_id)
        & (master_df["term_id"] != term_id)
        & (master_df["recruitment_start"] < target_start)
    ]
    if candidates.empty:
        return None

    ordered = candidates.sort_values(
        by=["recruitment_start", "recruitment_end", "term_id"],
        ascending=[False, False, False],
    )
    return ordered.iloc[0]


def find_completed_terms(
    master_df: pd.DataFrame,
    reference_date: str,
    exclude_term_id: str | None = None,
) -> pd.DataFrame:
    """基準日時点で募集終了済み（recruitment_end <= reference_date）の募集回を返す。"""
    if master_df.empty:
        return master_df.copy()
    mask = master_df["recruitment_end"] <= str(reference_date)
    if exclude_term_id is not None:
        mask = mask & (master_df["term_id"] != str(exclude_term_id))
    return master_df[mask].sort_values(
        by=["recruitment_start", "term_id"],
        ascending=[True, True],
    ).reset_index(drop=True)


@dataclass(frozen=True)
class FunnelBenchmarkResult:
    """R-1 静的ベンチマーク（前回募集回 または 完了済み全講座平均【参考値】）。"""

    mode: str  # "previous_term" | "completed_all" | "none"
    label: str
    is_reference_cross_course: bool
    source_term_ids: tuple[str, ...]
    previous_term_id: str | None
    previous_term_name: str | None
    overall_sessions: int
    overall_form_start: int
    overall_submit: int
    overall_form_start_rate: float | None
    overall_submit_completion_rate: float | None
    overall_cvr: float | None
    channel_rates_df: pd.DataFrame


@dataclass(frozen=True)
class FunnelVolumeContext:
    """R-1 入口ボリューム（量の視点：D-2026A 対応）。"""

    term_id: str
    is_active_term: bool
    # 選択期間・全チャネル合計の日次セッション実績
    selected_period_avg_daily_sessions: float | None
    selected_period_active_days: int
    # 募集期間全体（基準日まで・全チャネル合計）ベースの直近 7 日平均と必要日次セッション数【推定値】
    recent_7d_daily_sessions: float | None
    recent_7d_days: int
    remaining_days: int | None
    required_daily_applications: float | None
    recent_7d_daily_applications: float | None
    term_overall_actual_cvr: float | None
    required_daily_sessions_estimate: float | None  # 【推定値】必要日次申込数 ÷ 全体実申込CVR
    daily_session_gap_estimate: float | None  # 直近7日平均 - 必要日次セッション【推定値】
    daily_session_sufficiency_ratio: float | None  # 直近7日平均 ÷ 必要日次セッション【推定値】
    # 完了済み他募集回の平均日次セッション数【参考値】
    completed_avg_daily_sessions: float | None
    completed_term_count: int
    recent_7d_window_end: str | None = None


@dataclass(frozen=True)
class WorstRollingWindowFact:
    """選択期間内で ②申込完了率が最も低かった 7 日間の事実メモ（案 A）。"""

    available: bool
    window_start: str | None = None
    window_end: str | None = None
    completion_rate: float | None = None
    period_avg_rate: float | None = None
    diff_pt: float | None = None
    form_start_sum: int = 0
    submit_sum: int = 0
    note: str = ""


@dataclass
class FunnelTimeseriesBundle:
    """上下 2 段連動グラフ用の時系列データ一式（分母・低母数フラグ・日次オーバーレイ付き）。"""

    channel_series_df: pd.DataFrame
    total_series_df: pd.DataFrame
    daily_total_overlay_df: pd.DataFrame
    period_avg: dict[str, float | None]
