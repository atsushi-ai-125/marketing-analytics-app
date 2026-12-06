"""単一時点スナップショット算出および今期 vs 前回スナップショット差分ペア構築ロジック。"""

from __future__ import annotations

import pandas as pd

from src.analytics.channel_metrics import safe_div
from src.analytics.term_comparison.models import (
    ComparisonSnapshotPair,
    PointSnapshot,
    TermElapsedSeries,
)


def _empty_point_snapshot(ad_cost_is_missing: bool) -> PointSnapshot:
    """比較対象日がない場合（募集前等）の空スナップショットを返す。"""
    return PointSnapshot(
        day=0,
        date=None,
        elapsed_ratio=0.0,
        cum_apps=None,
        achievement_rate=None,
        cum_sessions=None,
        overall_actual_cvr=None,
        cvr_common_days=0,
        cum_ad_cost=None,
        budget_utilization=None,
        apps_missing_days=0,
        ga4_missing_days=0,
        ad_missing_days=0,
        ad_cost_is_missing=ad_cost_is_missing,
    )


def _compute_snapshot_ad_cost(
    series: TermElapsedSeries,
    sub: pd.DataFrame,
    last_date: str,
    ad_miss: int,
    raw_ads_df: pd.DataFrame | None,
) -> tuple[int | None, float | None, bool]:
    """指定範囲の広告費実測合計・予算消化率・欠損フラグを算出する。"""
    if series.ad_cost_is_missing:
        return None, None, True

    if raw_ads_df is not None and not raw_ads_df.empty:
        m = (
            (raw_ads_df["term_id"] == series.term_id)
            & (raw_ads_df["date"] >= series.recruitment_start)
            & (raw_ads_df["date"] <= last_date)
        )
        if "course_id" in raw_ads_df.columns:
            m = m & (raw_ads_df["course_id"] == series.course_id)
        sub_raw_ads = raw_ads_df[m]
        if sub_raw_ads.empty and ad_miss > 0:
            return None, None, True
        cum_ad = int(sub_raw_ads["cost_jpy"].sum())
        return cum_ad, safe_div(cum_ad, series.ad_budget_jpy), False

    valid_costs = sub["daily_ad_cost"].dropna()
    if valid_costs.empty and ad_miss > 0:
        return None, None, True
    cum_ad = int(round(float(valid_costs.sum())))
    return cum_ad, safe_div(cum_ad, series.ad_budget_jpy), False


def _compute_point_snapshot(
    series: TermElapsedSeries,
    up_to_day: int,
    raw_ads_df: pd.DataFrame | None = None,
) -> PointSnapshot:
    """Day 1..up_to_day までの実績スナップショットを算出する（欠損は 0 補完しない）。"""
    if up_to_day <= 0 or series.daily_df.empty:
        return _empty_point_snapshot(series.ad_cost_is_missing)

    sub = series.daily_df[series.daily_df["day"] <= up_to_day]
    if sub.empty:
        return _empty_point_snapshot(series.ad_cost_is_missing)

    last_row = sub.iloc[-1]
    actual_day = int(last_row["day"])
    last_date = str(last_row["date"])
    ratio = actual_day / series.total_days

    apps_sub = sub[sub["has_apps"]]
    apps_miss = int((~sub["has_apps"]).sum())
    if apps_sub.empty:
        cum_apps: int | None = None
        ach_rate: float | None = None
    else:
        cum_apps = int(round(float(apps_sub["daily_apps"].sum())))
        ach_rate = safe_div(cum_apps, series.target_applications)

    ga4_sub = sub[sub["has_ga4"]]
    ga4_miss = int((~sub["has_ga4"]).sum())
    cum_sess: int | None = (
        int(round(float(ga4_sub["daily_sessions"].sum()))) if not ga4_sub.empty else None
    )

    # 全体実申込 CVR：申込と GA4 の両方にデータが存在する共通日のみで算出（M-2 / R-1 と一致）
    both_sub = sub[sub["has_apps"] & sub["has_ga4"]]
    cvr_common_days = int(len(both_sub))
    if cvr_common_days > 0:
        c_apps_sum = float(both_sub["daily_apps"].sum())
        c_sess_sum = float(both_sub["daily_sessions"].sum())
        overall_cvr = safe_div(c_apps_sum, c_sess_sum)
    else:
        overall_cvr = None

    ad_miss = int(sub["ad_missing"].sum())
    cum_ad, budget_util, ad_is_miss_here = _compute_snapshot_ad_cost(
        series=series,
        sub=sub,
        last_date=last_date,
        ad_miss=ad_miss,
        raw_ads_df=raw_ads_df,
    )

    return PointSnapshot(
        day=actual_day,
        date=last_date,
        elapsed_ratio=ratio,
        cum_apps=cum_apps,
        achievement_rate=ach_rate,
        cum_sessions=cum_sess,
        overall_actual_cvr=overall_cvr,
        cvr_common_days=cvr_common_days,
        cum_ad_cost=cum_ad,
        budget_utilization=budget_util,
        apps_missing_days=apps_miss,
        ga4_missing_days=ga4_miss,
        ad_missing_days=ad_miss,
        ad_cost_is_missing=ad_is_miss_here,
    )


def _pair_snapshots(
    label: str,
    cur: PointSnapshot,
    prev: PointSnapshot,
) -> ComparisonSnapshotPair:
    """今期と前回のスナップショット差分・増減率ペアを構築する。"""
    diff_apps = (
        cur.cum_apps - prev.cum_apps
        if (cur.cum_apps is not None and prev.cum_apps is not None)
        else None
    )
    apps_chg = (
        safe_div(diff_apps, prev.cum_apps)
        if (diff_apps is not None and prev.cum_apps is not None and prev.cum_apps > 0)
        else None
    )
    diff_ach = (
        cur.achievement_rate - prev.achievement_rate
        if (cur.achievement_rate is not None and prev.achievement_rate is not None)
        else None
    )
    diff_sess = (
        cur.cum_sessions - prev.cum_sessions
        if (cur.cum_sessions is not None and prev.cum_sessions is not None)
        else None
    )
    sess_chg = (
        safe_div(diff_sess, prev.cum_sessions)
        if (diff_sess is not None and prev.cum_sessions is not None and prev.cum_sessions > 0)
        else None
    )
    diff_cvr = (
        cur.overall_actual_cvr - prev.overall_actual_cvr
        if (cur.overall_actual_cvr is not None and prev.overall_actual_cvr is not None)
        else None
    )
    diff_cost = (
        cur.cum_ad_cost - prev.cum_ad_cost
        if (cur.cum_ad_cost is not None and prev.cum_ad_cost is not None)
        else None
    )
    cost_chg = (
        safe_div(diff_cost, prev.cum_ad_cost)
        if (diff_cost is not None and prev.cum_ad_cost is not None and prev.cum_ad_cost > 0)
        else None
    )
    diff_b_util = (
        cur.budget_utilization - prev.budget_utilization
        if (cur.budget_utilization is not None and prev.budget_utilization is not None)
        else None
    )
    return ComparisonSnapshotPair(
        label=label,
        cur=cur,
        prev=prev,
        diff_apps=diff_apps,
        apps_change_rate=apps_chg,
        diff_achievement_pt=diff_ach,
        diff_sessions=diff_sess,
        sessions_change_rate=sess_chg,
        diff_cvr_pt=diff_cvr,
        diff_ad_cost=diff_cost,
        ad_cost_change_rate=cost_chg,
        diff_budget_util_pt=diff_b_util,
    )
