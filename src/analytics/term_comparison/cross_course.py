"""前回回なし講座向けの完了済み他講座標準進捗カーブ S(p) 比較【参考値：他講座】ロジック。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.analytics.progress import ReferenceCurveModel
from src.analytics.term_comparison.alignment import (
    _dedup_sorted_ratios,
    _interp_metric_on_ratios,
)
from src.analytics.term_comparison.models import (
    CrossCourseReferenceResult,
    TermElapsedSeries,
)
from src.analytics.term_comparison.snapshots import _compute_point_snapshot


def _build_cross_course_curve_df(
    current: TermElapsedSeries,
    other_curves: dict[str, tuple[np.ndarray, np.ndarray]],
    steps: int,
) -> pd.DataFrame:
    """完了済み他講座の中央値・最小〜最大レンジと今期達成率の経過割合揃え表を構築する。"""
    raw_grid = np.linspace(0.0, 1.0, steps + 1).tolist()
    if 0.0 < current.elapsed_ratio < 1.0:
        raw_grid.append(current.elapsed_ratio)
    ratios = _dedup_sorted_ratios(raw_grid)

    ref_meds = np.zeros(len(ratios), dtype=float)
    ref_mins = np.zeros(len(ratios), dtype=float)
    ref_maxs = np.zeros(len(ratios), dtype=float)

    for i, p in enumerate(ratios):
        vals = [float(np.interp(p, xs, ys)) for xs, ys in other_curves.values()]
        ref_meds[i] = float(np.median(vals))
        ref_mins[i] = float(np.min(vals))
        ref_maxs[i] = float(np.max(vals))

    cur_ach_series = _interp_metric_on_ratios(current, "achievement_rate", ratios)
    return pd.DataFrame(
        {
            "elapsed_ratio": ratios,
            "ratio_pct": ratios * 100.0,
            "ref_median": ref_meds,
            "ref_min": ref_mins,
            "ref_max": ref_maxs,
            "cur_ach": cur_ach_series,
            "diff_pt": cur_ach_series - ref_meds,
        }
    )


def build_cross_course_reference(
    current: TermElapsedSeries,
    curve_model: ReferenceCurveModel,
    raw_ads_df: pd.DataFrame | None = None,
    master_df: pd.DataFrame | None = None,
    steps: int = 50,
) -> CrossCourseReferenceResult:
    """完了済み他講座（同一 course_id の全回を除外）の標準進捗カーブ S(p)（最終100%正規化）と比較する。"""
    same_course_tids: set[str] = {current.term_id}
    if master_df is not None and not master_df.empty and "course_id" in master_df.columns:
        same_course_tids |= set(
            master_df.loc[master_df["course_id"] == current.course_id, "term_id"]
            .astype(str)
            .tolist()
        )

    other_curves = {
        tid: xy for tid, xy in curve_model.term_curves.items() if tid not in same_course_tids
    }
    excluded_same_course = tuple(
        sorted(tid for tid in curve_model.term_curves.keys() if tid in same_course_tids)
    )
    excluded_self = current.term_id in curve_model.term_curves
    empty_df = pd.DataFrame(
        columns=["elapsed_ratio", "ratio_pct", "ref_median", "ref_min", "ref_max", "cur_ach", "diff_pt"]
    )

    if not other_curves or current.term_state == "募集前":
        return CrossCourseReferenceResult(
            available=False,
            reference_term_ids=(),
            excluded_self=excluded_self,
            cur_elapsed_ratio=current.elapsed_ratio,
            cur_achievement_rate=None,
            ref_median_rate=None,
            ref_min_rate=None,
            ref_max_rate=None,
            diff_from_median_pt=None,
            early_day10_ach=None,
            early_day10_ref=None,
            cur_snapshot=None,
            curve_df=empty_df,
            excluded_same_course_term_ids=excluded_same_course,
        )

    curve_df = _build_cross_course_curve_df(current, other_curves, steps)

    # 最新時点（elapsed_days）の達成率 vs 標準進捗カーブ S(p)
    cur_snap = _compute_point_snapshot(current, current.elapsed_days, raw_ads_df=raw_ads_df)
    cur_ach = cur_snap.achievement_rate
    p_now = float(np.clip(current.elapsed_ratio, 0.0, 1.0))
    now_vals = [float(np.interp(p_now, xs, ys)) for xs, ys in other_curves.values()]
    ref_med_now = float(np.median(now_vals))
    ref_min_now = float(np.min(now_vals))
    ref_max_now = float(np.max(now_vals))
    diff_now = (cur_ach - ref_med_now) if cur_ach is not None else None

    # 初動確認（Day 10 時点）
    early_ach: float | None = None
    early_ref: float | None = None
    if current.elapsed_days >= 10:
        d10_snap = _compute_point_snapshot(current, 10, raw_ads_df=raw_ads_df)
        early_ach = d10_snap.achievement_rate
        p10 = 10.0 / current.total_days
        early_ref = float(
            np.median([float(np.interp(p10, xs, ys)) for xs, ys in other_curves.values()])
        )

    return CrossCourseReferenceResult(
        available=True,
        reference_term_ids=tuple(sorted(other_curves.keys())),
        excluded_self=excluded_self,
        cur_elapsed_ratio=current.elapsed_ratio,
        cur_achievement_rate=cur_ach,
        ref_median_rate=ref_med_now,
        ref_min_rate=ref_min_now,
        ref_max_rate=ref_max_now,
        diff_from_median_pt=diff_now,
        early_day10_ach=early_ach,
        early_day10_ref=early_ref,
        cur_snapshot=cur_snap,
        curve_df=curve_df,
        excluded_same_course_term_ids=excluded_same_course,
    )
