"""前回募集比較（R-3）のデータモデルと候補回選定ロジック。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

import pandas as pd


def _to_date(val: str | date) -> date:
    if isinstance(val, date) and not isinstance(val, datetime):
        return val
    return datetime.strptime(str(val), "%Y-%m-%d").date()


def list_previous_terms(master_df: pd.DataFrame, term_id: str) -> pd.DataFrame:
    """同一講座（course_id）における対象回より前の募集回を新しい順で返す。"""
    if master_df.empty or "term_id" not in master_df.columns:
        return pd.DataFrame(columns=master_df.columns)
    target_rows = master_df[master_df["term_id"] == term_id]
    if target_rows.empty:
        return pd.DataFrame(columns=master_df.columns)
    target = target_rows.iloc[0]
    course_id = str(target["course_id"])
    target_start = str(target["recruitment_start"])

    candidates = master_df[
        (master_df["course_id"] == course_id)
        & (master_df["term_id"] != term_id)
        & (master_df["recruitment_start"] < target_start)
    ]
    if candidates.empty:
        return pd.DataFrame(columns=master_df.columns)
    return candidates.sort_values(
        by=["recruitment_start", "recruitment_end", "term_id"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def pick_default_comparison_term_id(master_df: pd.DataFrame) -> str | None:
    """初回表示時（他画面からの引き継ぎなし）に優先選択する募集回 ID を返す。

    同一講座の前回回が存在する募集回のうち recruitment_start が最新のものを優先し、
    該当が無い場合は master_df の先頭を返す。
    """
    if master_df.empty or "term_id" not in master_df.columns:
        return None
    ordered = master_df.sort_values(
        by=["recruitment_start", "term_id"],
        ascending=[False, True],
    ).reset_index(drop=True)
    for r in ordered.itertuples(index=False):
        tid = str(r.term_id)
        if not list_previous_terms(master_df, tid).empty:
            return tid
    return str(ordered.iloc[0]["term_id"])


@dataclass(frozen=True)
class TermElapsedSeries:
    """単一募集回の経過日次データと品質・メタ情報。"""

    term_id: str
    course_id: str
    course_name: str
    term_name: str
    landing_page: str
    recruitment_start: str
    recruitment_end: str
    term_state: str  # "募集前" | "募集中" | "終了"
    total_days: int
    elapsed_days: int
    remaining_days: int
    elapsed_ratio: float
    target_applications: int
    ad_budget_jpy: int
    apps_no_data: bool
    apps_missing_days: int
    ga4_no_data: bool
    ga4_missing_days: int
    excluded_overlap_days: int
    ad_cost_is_missing: bool
    ad_missing_days: int
    ad_missing_day_numbers: tuple[int, ...]
    daily_df: pd.DataFrame  # columns: day, date, elapsed_ratio, daily_apps, cum_apps, achievement_rate, daily_sessions, cum_sessions, daily_ad_cost, cum_ad_cost, ad_missing, has_apps, has_ga4


@dataclass(frozen=True)
class PointSnapshot:
    """単一時点（Day N または最終日）における 1 募集回の実績スナップショット。"""

    day: int
    date: str | None
    elapsed_ratio: float
    cum_apps: int | None
    achievement_rate: float | None
    cum_sessions: int | None
    overall_actual_cvr: float | None  # 申込×GA4 共通日ベース
    cvr_common_days: int
    cum_ad_cost: int | None
    budget_utilization: float | None
    apps_missing_days: int
    ga4_missing_days: int
    ad_missing_days: int
    ad_cost_is_missing: bool


@dataclass(frozen=True)
class ComparisonSnapshotPair:
    """同経過時点または最終時点の今期 vs 前回スナップショット差分。"""

    label: str
    cur: PointSnapshot
    prev: PointSnapshot
    diff_apps: int | None
    apps_change_rate: float | None
    diff_achievement_pt: float | None
    diff_sessions: int | None
    sessions_change_rate: float | None
    diff_cvr_pt: float | None
    diff_ad_cost: int | None
    ad_cost_change_rate: float | None
    diff_budget_util_pt: float | None


@dataclass(frozen=True)
class LargestSwingFact:
    """共通期間内で累積申込差（今期 − 前回）が最も大きく悪化／改善した連続区間の事実。"""

    available: bool
    start_day: int | None = None
    end_day: int | None = None
    start_date_cur: str | None = None
    end_date_cur: str | None = None
    delta_diff_apps: int | None = None  # 期間中の (今期−前回) 変化量（負なら差が開いた）
    diff_before: int | None = None
    diff_after: int | None = None
    window_days: int = 5


@dataclass(frozen=True)
class CrossCourseReferenceResult:
    """前回回なし講座向け：完了済み他講座の標準進捗カーブ S(p) 比較【参考値：他講座】。

    他講座の各募集回は「最終実申込数＝100%」として正規化した時間配分シェアの中央値・レンジを算出する
    （画面 1 の目標進捗一覧と同一基準であり、他講座の目標設定の甘辛さに左右されない）。
    """

    available: bool
    reference_term_ids: tuple[str, ...]
    excluded_self: bool
    cur_elapsed_ratio: float
    cur_achievement_rate: float | None
    ref_median_rate: float | None
    ref_min_rate: float | None
    ref_max_rate: float | None
    diff_from_median_pt: float | None
    early_day10_ach: float | None
    early_day10_ref: float | None
    cur_snapshot: PointSnapshot | None
    curve_df: pd.DataFrame  # ratio_pct, ref_median, ref_min, ref_max, cur_ach, diff_pt
    excluded_same_course_term_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class TermComparisonResult:
    """R-3 前回募集比較の統合分析結果。"""

    mode: str  # "previous_term" | "cross_course_reference" | "no_comparison"
    current: TermElapsedSeries
    previous: TermElapsedSeries | None
    available_previous_terms: pd.DataFrame
    common_day: int
    total_days_diff: int  # current.total_days - previous.total_days（前回なし時は 0）
    common_snapshot: ComparisonSnapshotPair | None
    final_snapshot: ComparisonSnapshotPair | None  # 両回終了かつ総募集日数が異なる場合に設定
    aligned_by_day_df: pd.DataFrame
    aligned_by_ratio_df: pd.DataFrame
    largest_drop: LargestSwingFact
    cross_course_ref: CrossCourseReferenceResult | None
    conclusion_level: str  # "danger" | "warning" | "ok" | "info"
    conclusion_headline: str
    conclusion_detail: str
