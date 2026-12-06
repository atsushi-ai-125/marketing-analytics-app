"""流入チャネル別集計（M-2）で共有するデータモデルと基本ヘルパー。"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.analytics.constants import PAID_CHANNELS


def safe_div(numerator: float | int | None, denominator: float | int | None) -> float | None:
    """分母 0 または欠損時に None を返す安全除算。"""
    if numerator is None or denominator is None:
        return None
    if pd.isna(numerator) or pd.isna(denominator) or float(denominator) == 0.0:
        return None
    return float(numerator) / float(denominator)


def _filter_by_course_term(df: pd.DataFrame, course_id: str, term_id: str) -> pd.DataFrame:
    """(course_id, term_id) の組で厳密に絞り込む（course_id 不一致の混入を防止）。"""
    if df.empty:
        return df
    mask = df["term_id"] == term_id
    if "course_id" in df.columns:
        mask = mask & (df["course_id"] == course_id)
    return df[mask]


def _get_other_term_ranges_for_lp(
    term_row: pd.Series,
    master_df: pd.DataFrame | None,
) -> list[tuple[str, str]]:
    """同一 LP を共有する他募集回の募集期間リストを返す。"""
    if master_df is None or master_df.empty:
        return []
    term_id = str(term_row["term_id"])
    lp = str(term_row["landing_page"])
    others = master_df[
        (master_df["landing_page"] == lp) & (master_df["term_id"] != term_id)
    ]
    return [
        (str(r.recruitment_start), str(r.recruitment_end))
        for r in others.itertuples(index=False)
    ]


@dataclass
class MissingAdContext:
    """選択期間・募集回における広告データ欠損日情報。"""

    full_missing_dates: list[str] = field(default_factory=list)
    missing_by_channel: dict[str, list[str]] = field(default_factory=dict)
    missing_by_platform: dict[str, list[str]] = field(default_factory=dict)

    @property
    def all_affected_dates(self) -> list[str]:
        dates = set(self.full_missing_dates)
        for ch_dates in self.missing_by_channel.values():
            dates.update(ch_dates)
        for p_dates in self.missing_by_platform.values():
            dates.update(p_dates)
        return sorted(dates)

    def affected_dates_for_channels(self, selected_channels: list[str] | None) -> list[str]:
        """選択中のチャネルに関係する広告欠損日だけを返す。"""
        if selected_channels is None:
            return self.all_affected_dates
        sel_paid = [ch for ch in selected_channels if ch in PAID_CHANNELS]
        if not sel_paid:
            return []
        dates: set[str] = set()
        for ch in sel_paid:
            dates.update(self.missing_by_channel.get(ch, []))
        return sorted(dates)


@dataclass
class TermOverallSummary:
    """セクション A：講座全体サマリー（実測ベース）。"""

    term_id: str
    course_name: str
    start_date: str
    end_date: str
    actual_applications: int | None
    total_sessions: int
    total_ga4_form_start: int
    total_ga4_submit: int
    overall_actual_cvr: float | None
    total_ad_cost_jpy: int | None
    ga4_measurement_rate: float | None
    weekly_measurement_df: pd.DataFrame
    includes_out_of_period: bool
    ad_cost_missing_days: int = 0
    common_days: int = 0
    date_mismatch_days: int = 0
    excluded_other_term_ga4_days: int = 0
    overall_actual_per_form_start_rate: float | None = None
    common_ga4_submit_completion_rate: float | None = None
    has_ga4_data: bool = True
    has_apps_data: bool = True
    ga4_active_days: int = 0
    full_data_gap_dates: tuple[str, ...] = ()


@dataclass
class DashboardAnalysisResult:
    """画面 2（M-2）表示に必要な全集計結果のコンテナ。"""

    overall: TermOverallSummary
    missing_ads: MissingAdContext
    channel_daily_df: pd.DataFrame
    channel_summary_df: pd.DataFrame
    paid_cpa_daily_df: pd.DataFrame
    paid_cpa_summary_df: pd.DataFrame
    platform_daily_df: pd.DataFrame
    platform_summary_df: pd.DataFrame
    rolling_channel_daily_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    rolling_paid_cpa_daily_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    rolling_platform_daily_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    calendar_gap_dates: list[str] = field(default_factory=list)
    has_partial_rolling_head: bool = False


@dataclass(frozen=True)
class ChangeHighlightSummary:
    """選択期間内の直近 7 日 vs その前 7 日（短期時は後半 vs 前半）の主要変化サマリー。"""

    available: bool
    comparison_label: str
    recent_range: str
    prev_range: str
    # 1 日あたり平均セッション【GA4計測値】
    recent_daily_sessions: float | None = None
    prev_daily_sessions: float | None = None
    sessions_change_pct: float | None = None
    # ① フォーム遷移率【GA4計測値】
    recent_form_start_rate: float | None = None
    prev_form_start_rate: float | None = None
    form_start_rate_diff_pt: float | None = None
    # ② 申込完了率【GA4計測値】
    recent_submit_completion_rate: float | None = None
    prev_submit_completion_rate: float | None = None
    submit_completion_rate_diff_pt: float | None = None
    # 有料全体 主指標 CPA【実測広告費÷GA4計測】（欠損日両側除外）
    recent_paid_cpa: float | None = None
    prev_paid_cpa: float | None = None
    paid_cpa_diff_jpy: float | None = None
    paid_cpa_change_pct: float | None = None
    # 当たり付け用ワンポイント注目メモ（事実ベース）
    headline_note: str = ""
