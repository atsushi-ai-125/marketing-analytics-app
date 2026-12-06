"""前回募集比較（R-3）の統合エントリーポイント。"""

from __future__ import annotations

from datetime import date

import pandas as pd

from src.analytics.progress import ReferenceCurveModel
from src.analytics.term_comparison.alignment import (
    _build_aligned_by_day,
    _build_aligned_by_ratio,
    find_largest_diff_drop_window,
)
from src.analytics.term_comparison.conclusion import (
    _evaluate_cross_course_conclusion,
    _evaluate_previous_term_conclusion,
)
from src.analytics.term_comparison.cross_course import build_cross_course_reference
from src.analytics.term_comparison.elapsed_series import build_term_elapsed_series
from src.analytics.term_comparison.models import (
    ComparisonSnapshotPair,
    LargestSwingFact,
    TermComparisonResult,
    TermElapsedSeries,
    list_previous_terms,
)
from src.analytics.term_comparison.snapshots import (
    _compute_point_snapshot,
    _pair_snapshots,
)


def _build_previous_term_result(
    cur_series: TermElapsedSeries,
    prev_row: pd.Series,
    prev_candidates: pd.DataFrame,
    master_df: pd.DataFrame,
    apps_df: pd.DataFrame,
    ga4_df: pd.DataFrame,
    ads_df: pd.DataFrame,
    reference_date: str | date,
) -> TermComparisonResult:
    """同一講座の前回回が存在する場合の比較結果一式を構築する。"""
    prev_series = build_term_elapsed_series(
        term_row=prev_row,
        apps_df=apps_df,
        ga4_df=ga4_df,
        ads_df=ads_df,
        reference_date=reference_date,
        master_df=master_df,
    )
    common_day = min(cur_series.elapsed_days, prev_series.elapsed_days)
    total_days_diff = cur_series.total_days - prev_series.total_days

    aligned_day = _build_aligned_by_day(cur_series, prev_series)
    aligned_ratio = _build_aligned_by_ratio(cur_series, prev_series)

    if common_day > 0:
        cur_common = _compute_point_snapshot(cur_series, common_day, raw_ads_df=ads_df)
        prev_common = _compute_point_snapshot(prev_series, common_day, raw_ads_df=ads_df)
        common_pair: ComparisonSnapshotPair | None = _pair_snapshots(
            label=f"同経過時点（Day {common_day}）",
            cur=cur_common,
            prev=prev_common,
        )
    else:
        common_pair = None

    final_pair: ComparisonSnapshotPair | None = None
    if (
        cur_series.term_state == "終了"
        and prev_series.term_state == "終了"
        and cur_series.total_days != prev_series.total_days
    ):
        cur_fin = _compute_point_snapshot(cur_series, cur_series.total_days, raw_ads_df=ads_df)
        prev_fin = _compute_point_snapshot(prev_series, prev_series.total_days, raw_ads_df=ads_df)
        final_pair = _pair_snapshots(
            label=f"最終実績（今期 Day {cur_series.total_days} vs 前回 Day {prev_series.total_days}）",
            cur=cur_fin,
            prev=prev_fin,
        )

    # 募集日数が異なる終了回では、終端の日数差ぶんを変化点検出から外して締切ラッシュの誤検出を防ぐ
    edge_excl = (
        abs(total_days_diff)
        if (cur_series.term_state == "終了" and prev_series.term_state == "終了")
        else 0
    )
    largest_drop = find_largest_diff_drop_window(
        aligned_day,
        window_days=5,
        exclude_last_days_if_length_diff=edge_excl,
    )

    if common_pair is None:
        level = "info"
        headline = f"⬜ {cur_series.course_name}（{cur_series.term_id}）：募集開始前のため比較対象日がまだありません"
        detail = f"募集開始予定日：{cur_series.recruitment_start}（前回 {prev_series.term_id} は {prev_series.total_days} 日間で {prev_series.target_applications:,} 件目標）。"
    else:
        level, headline, detail = _evaluate_previous_term_conclusion(
            cur=cur_series,
            prev=prev_series,
            common_snap=common_pair,
            final_snap=final_pair,
            largest_drop=largest_drop,
        )

    return TermComparisonResult(
        mode="previous_term",
        current=cur_series,
        previous=prev_series,
        available_previous_terms=prev_candidates,
        common_day=common_day,
        total_days_diff=total_days_diff,
        common_snapshot=common_pair,
        final_snapshot=final_pair,
        aligned_by_day_df=aligned_day,
        aligned_by_ratio_df=aligned_ratio,
        largest_drop=largest_drop,
        cross_course_ref=None,
        conclusion_level=level,
        conclusion_headline=headline,
        conclusion_detail=detail,
    )


def build_term_comparison(
    master_df: pd.DataFrame,
    term_id: str,
    apps_df: pd.DataFrame,
    ga4_df: pd.DataFrame,
    ads_df: pd.DataFrame,
    reference_date: str | date,
    curve_model: ReferenceCurveModel | None = None,
    compare_term_id: str | None = None,
) -> TermComparisonResult:
    """R-3 前回募集比較の分析結果一式を算出する。"""
    target_rows = master_df[master_df["term_id"] == term_id]
    if target_rows.empty:
        raise ValueError(f"募集回が見つかりません: {term_id}")
    cur_row = target_rows.iloc[0]

    prev_candidates = list_previous_terms(master_df, term_id)
    cur_series = build_term_elapsed_series(
        term_row=cur_row,
        apps_df=apps_df,
        ga4_df=ga4_df,
        ads_df=ads_df,
        reference_date=reference_date,
        master_df=master_df,
    )

    prev_row: pd.Series | None = None
    if not prev_candidates.empty:
        if compare_term_id is not None:
            matched = prev_candidates[prev_candidates["term_id"] == compare_term_id]
            prev_row = matched.iloc[0] if not matched.empty else prev_candidates.iloc[0]
        else:
            prev_row = prev_candidates.iloc[0]

    # Case 1: 同一講座の前回回あり
    if prev_row is not None:
        return _build_previous_term_result(
            cur_series=cur_series,
            prev_row=prev_row,
            prev_candidates=prev_candidates,
            master_df=master_df,
            apps_df=apps_df,
            ga4_df=ga4_df,
            ads_df=ads_df,
            reference_date=reference_date,
        )

    # Case 2: 同一講座の前回回なし → 他講座完了回の標準進捗カーブ S(p)【参考値：他講座】で経過割合揃え比較
    cross_ref = (
        build_cross_course_reference(
            cur_series, curve_model, raw_ads_df=ads_df, master_df=master_df
        )
        if curve_model is not None
        else None
    )

    if cross_ref is not None and cross_ref.available:
        level, headline, detail = _evaluate_cross_course_conclusion(cur_series, cross_ref)
        return TermComparisonResult(
            mode="cross_course_reference",
            current=cur_series,
            previous=None,
            available_previous_terms=prev_candidates,
            common_day=cur_series.elapsed_days,
            total_days_diff=0,
            common_snapshot=None,
            final_snapshot=None,
            aligned_by_day_df=pd.DataFrame(),
            aligned_by_ratio_df=pd.DataFrame(),
            largest_drop=LargestSwingFact(available=False),
            cross_course_ref=cross_ref,
            conclusion_level=level,
            conclusion_headline=headline,
            conclusion_detail=detail,
        )

    # Case 3: 前回回も完了済み他講座もなし（または募集前）
    return TermComparisonResult(
        mode="no_comparison",
        current=cur_series,
        previous=None,
        available_previous_terms=prev_candidates,
        common_day=0,
        total_days_diff=0,
        common_snapshot=None,
        final_snapshot=None,
        aligned_by_day_df=pd.DataFrame(),
        aligned_by_ratio_df=pd.DataFrame(),
        largest_drop=LargestSwingFact(available=False),
        cross_course_ref=cross_ref,
        conclusion_level="info",
        conclusion_headline=f"⬜ {cur_series.course_name}（{cur_series.term_id}）：比較できる過去募集データがありません",
        conclusion_detail=(
            "同一講座の前回募集回および完了済み他講座のデータがまだ登録されていないため、比較グラフは表示できません。"
            if cur_series.term_state != "募集前"
            else f"募集開始予定日（{cur_series.recruitment_start}）前のため比較データがありません。"
        ),
    )
