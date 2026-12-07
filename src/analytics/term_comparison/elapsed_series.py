"""単一募集回の連続経過日次データ（Day 1..elapsed_days）と欠損情報の構築ロジック。"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.analytics.constants import PAID_CHANNELS
from src.analytics.term_comparison.models import TermElapsedSeries, _to_date

_DAILY_SERIES_COLS = [
    "day",
    "date",
    "elapsed_ratio",
    "daily_apps",
    "cum_apps",
    "achievement_rate",
    "daily_sessions",
    "cum_sessions",
    "daily_ad_cost",
    "cum_ad_cost",
    "ad_missing",
    "has_apps",
    "has_ga4",
]


def _aggregate_term_apps_by_date(
    apps_df: pd.DataFrame,
    cid: str,
    tid: str,
    rec_start: str,
    eff_end_str: str,
) -> dict[str, int]:
    """(course_id, term_id) で厳密照合した日次申込実数マップを返す。"""
    if apps_df.empty:
        return {}
    mask = (
        (apps_df["term_id"] == tid)
        & (apps_df["date"] >= rec_start)
        & (apps_df["date"] <= eff_end_str)
    )
    if "course_id" in apps_df.columns:
        mask = mask & (apps_df["course_id"] == cid)
    sub_apps = apps_df[mask]
    if sub_apps.empty:
        return {}
    grouped = sub_apps.groupby("date")["applications"].sum()
    return {str(d): int(v) for d, v in grouped.items()}


def _aggregate_term_ga4_by_date(
    ga4_df: pd.DataFrame,
    master_df: pd.DataFrame | None,
    lp: str,
    tid: str,
    rec_start: str,
    eff_end_str: str,
) -> tuple[dict[str, int], set[str], int]:
    """LP 紐づき GA4 日次セッションマップ・有料流入日・他募集回重複除外日数を返す。"""
    if ga4_df.empty:
        return {}, set(), 0
    sub_ga4 = ga4_df[
        (ga4_df["landing_page"] == lp)
        & (ga4_df["date"] >= rec_start)
        & (ga4_df["date"] <= eff_end_str)
    ].copy()
    excluded_overlap_days = 0
    if not sub_ga4.empty and master_df is not None and not master_df.empty:
        other_lp = master_df[
            (master_df["landing_page"] == lp) & (master_df["term_id"] != tid)
        ]
        if not other_lp.empty:
            ov_mask = pd.Series(False, index=sub_ga4.index)
            for other in other_lp.itertuples(index=False):
                ov_mask = ov_mask | (
                    (sub_ga4["date"] >= str(other.recruitment_start))
                    & (sub_ga4["date"] <= str(other.recruitment_end))
                )
            excluded_overlap_days = int(sub_ga4.loc[ov_mask, "date"].nunique())
            if excluded_overlap_days > 0:
                sub_ga4 = sub_ga4[~ov_mask].copy()
    if sub_ga4.empty:
        return {}, set(), excluded_overlap_days
    grouped_s = sub_ga4.groupby("date")["sessions"].sum()
    ga4_by_date = {str(d): int(v) for d, v in grouped_s.items()}
    paid_sub = sub_ga4[
        sub_ga4["channel_group"].isin(PAID_CHANNELS) & (sub_ga4["sessions"] > 0)
    ]
    ga4_paid_dates = set(paid_sub["date"].astype(str).unique())
    return ga4_by_date, ga4_paid_dates, excluded_overlap_days


def _aggregate_term_ads_and_missing(
    ads_df: pd.DataFrame,
    cid: str,
    tid: str,
    rec_start: str,
    eff_end_str: str,
    active_dates: set[str],
    ga4_paid_dates: set[str],
) -> tuple[dict[str, int], set[str], bool]:
    """日次広告費マップ・広告欠損日集合（全欠損＋媒体中抜け）・広告全体欠損フラグを返す。"""
    sub_ads = pd.DataFrame()
    if not ads_df.empty:
        ad_mask = (
            (ads_df["term_id"] == tid)
            & (ads_df["date"] >= rec_start)
            & (ads_df["date"] <= eff_end_str)
        )
        if "course_id" in ads_df.columns:
            ad_mask = ad_mask & (ads_df["course_id"] == cid)
        sub_ads = ads_df[ad_mask]

    if sub_ads.empty:
        if ga4_paid_dates:
            return {}, set(ga4_paid_dates), True
        return {}, set(), False

    ad_dates = set(sub_ads["date"].astype(str).unique())
    ad_missing_date_set = set(active_dates - ad_dates)
    if "platform" in sub_ads.columns:
        plat_bounds: dict[str, tuple[str, str]] = {}
        for plat, grp in sub_ads.groupby("platform"):
            p_dates = grp["date"].astype(str)
            if len(p_dates) >= 2:
                plat_bounds[str(plat)] = (str(p_dates.min()), str(p_dates.max()))
        in_window_plat_dates: dict[str, set[str]] = {}
        for d_str, plat in zip(sub_ads["date"].astype(str), sub_ads["platform"].astype(str)):
            in_window_plat_dates.setdefault(plat, set()).add(d_str)
        common_ad_active = ad_dates & active_dates
        for plat, (first_d, last_d) in plat_bounds.items():
            p_set = in_window_plat_dates.get(plat, set())
            for d_str in common_ad_active:
                if first_d < d_str < last_d and d_str not in p_set:
                    ad_missing_date_set.add(d_str)

    grouped_cost = sub_ads.groupby("date")["cost_jpy"].sum()
    ad_by_date = {str(d): int(v) for d, v in grouped_cost.items()}
    return ad_by_date, ad_missing_date_set, False


def _build_elapsed_daily_rows(
    calendar_dates: list[str],
    total_days: int,
    target_apps: int,
    app_by_date: dict[str, int],
    ga4_by_date: dict[str, int],
    ad_by_date: dict[str, int],
    ad_missing_date_set: set[str],
    ad_cost_is_missing: bool,
) -> tuple[pd.DataFrame, int, int, tuple[int, ...]]:
    """連続経過日次フレームを構築し、欠損日数（申込・GA4）と広告欠損 Day 番号を返す。"""
    rows: list[dict[str, object]] = []
    cum_apps_acc = 0
    cum_sess_acc = 0
    cum_cost_acc = 0
    apps_missing_days = 0
    ga4_missing_days = 0
    ad_missing_day_nums: list[int] = []

    for idx, d_str in enumerate(calendar_dates, start=1):
        has_app = d_str in app_by_date
        has_ga4 = d_str in ga4_by_date
        is_ad_missing = d_str in ad_missing_date_set

        if has_app:
            d_apps = float(app_by_date[d_str])
            cum_apps_acc += app_by_date[d_str]
            c_apps = float(cum_apps_acc)
            ach = (c_apps / target_apps) if target_apps > 0 else np.nan
        else:
            apps_missing_days += 1
            d_apps = np.nan
            c_apps = np.nan
            ach = np.nan

        if has_ga4:
            d_sess = float(ga4_by_date[d_str])
            cum_sess_acc += ga4_by_date[d_str]
            c_sess = float(cum_sess_acc)
        else:
            ga4_missing_days += 1
            d_sess = np.nan
            c_sess = np.nan

        if is_ad_missing:
            ad_missing_day_nums.append(idx)
            # 媒体一部欠損日の場合も該当日は不完全データとして NaN 表示しつつ、
            # 既存行がある媒体一部欠損日のみ実測済み費を累計に含める（画面 1/2 の広告費合計と完全一致）
            if d_str in ad_by_date:
                cum_cost_acc += ad_by_date[d_str]
            d_cost = np.nan
            c_cost = np.nan
        elif ad_cost_is_missing:
            d_cost = np.nan
            c_cost = np.nan
        elif d_str in ad_by_date:
            d_cost = float(ad_by_date[d_str])
            cum_cost_acc += ad_by_date[d_str]
            c_cost = float(cum_cost_acc)
        else:
            d_cost = 0.0
            c_cost = float(cum_cost_acc)

        rows.append(
            {
                "day": idx,
                "date": d_str,
                "elapsed_ratio": idx / total_days,
                "daily_apps": d_apps,
                "cum_apps": c_apps,
                "achievement_rate": ach,
                "daily_sessions": d_sess,
                "cum_sessions": c_sess,
                "daily_ad_cost": d_cost,
                "cum_ad_cost": c_cost,
                "ad_missing": is_ad_missing,
                "has_apps": has_app,
                "has_ga4": has_ga4,
            }
        )

    return (
        pd.DataFrame(rows, columns=_DAILY_SERIES_COLS),
        apps_missing_days,
        ga4_missing_days,
        tuple(ad_missing_day_nums),
    )


def build_term_elapsed_series(
    term_row: pd.Series,
    apps_df: pd.DataFrame,
    ga4_df: pd.DataFrame,
    ads_df: pd.DataFrame,
    reference_date: str | date,
    master_df: pd.DataFrame | None = None,
) -> TermElapsedSeries:
    """1 募集回について Day 1..elapsed_days の連続経過日次データと欠損情報を厳密に構築する。"""
    tid = str(term_row["term_id"])
    cid = str(term_row["course_id"])
    cname = str(term_row["course_name"])
    tname = str(term_row["term_name"])
    lp = str(term_row["landing_page"])
    rec_start = str(term_row["recruitment_start"])
    rec_end = str(term_row["recruitment_end"])
    target_apps = int(term_row["target_applications"])
    ad_budget = int(term_row["ad_budget_jpy"])

    start_dt = _to_date(rec_start)
    end_dt = _to_date(rec_end)
    ref_dt = _to_date(reference_date)
    total_days = max((end_dt - start_dt).days + 1, 1)

    if ref_dt < start_dt:
        return TermElapsedSeries(
            term_id=tid,
            course_id=cid,
            course_name=cname,
            term_name=tname,
            landing_page=lp,
            recruitment_start=rec_start,
            recruitment_end=rec_end,
            term_state="募集前",
            total_days=total_days,
            elapsed_days=0,
            remaining_days=total_days,
            elapsed_ratio=0.0,
            target_applications=target_apps,
            ad_budget_jpy=ad_budget,
            apps_no_data=True,
            apps_missing_days=0,
            ga4_no_data=True,
            ga4_missing_days=0,
            excluded_overlap_days=0,
            ad_cost_is_missing=False,
            ad_missing_days=0,
            ad_missing_day_numbers=(),
            daily_df=pd.DataFrame(columns=_DAILY_SERIES_COLS),
        )

    if ref_dt < end_dt:
        term_state = "募集中"
        elapsed_days = (ref_dt - start_dt).days + 1
        remaining_days = max((end_dt - ref_dt).days, 0)
        eff_end_dt = ref_dt
    else:
        term_state = "終了"
        elapsed_days = total_days
        remaining_days = 0
        eff_end_dt = end_dt

    eff_end_str = eff_end_dt.strftime("%Y-%m-%d")
    elapsed_ratio = elapsed_days / total_days
    calendar_dates = [
        (start_dt + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(elapsed_days)
    ]

    app_by_date = _aggregate_term_apps_by_date(apps_df, cid, tid, rec_start, eff_end_str)
    ga4_by_date, ga4_paid_dates, excluded_overlap_days = _aggregate_term_ga4_by_date(
        ga4_df, master_df, lp, tid, rec_start, eff_end_str
    )
    active_dates = set(app_by_date.keys()) | set(ga4_by_date.keys())
    ad_by_date, ad_missing_date_set, ad_cost_is_missing = _aggregate_term_ads_and_missing(
        ads_df, cid, tid, rec_start, eff_end_str, active_dates, ga4_paid_dates
    )

    daily_df, apps_missing_days, ga4_missing_days, ad_missing_day_nums = _build_elapsed_daily_rows(
        calendar_dates=calendar_dates,
        total_days=total_days,
        target_apps=target_apps,
        app_by_date=app_by_date,
        ga4_by_date=ga4_by_date,
        ad_by_date=ad_by_date,
        ad_missing_date_set=ad_missing_date_set,
        ad_cost_is_missing=ad_cost_is_missing,
    )

    return TermElapsedSeries(
        term_id=tid,
        course_id=cid,
        course_name=cname,
        term_name=tname,
        landing_page=lp,
        recruitment_start=rec_start,
        recruitment_end=rec_end,
        term_state=term_state,
        total_days=total_days,
        elapsed_days=elapsed_days,
        remaining_days=remaining_days,
        elapsed_ratio=elapsed_ratio,
        target_applications=target_apps,
        ad_budget_jpy=ad_budget,
        apps_no_data=len(app_by_date) == 0,
        apps_missing_days=apps_missing_days,
        ga4_no_data=len(ga4_by_date) == 0,
        ga4_missing_days=ga4_missing_days,
        excluded_overlap_days=excluded_overlap_days,
        ad_cost_is_missing=ad_cost_is_missing,
        ad_missing_days=len(ad_missing_date_set),
        ad_missing_day_numbers=ad_missing_day_nums,
        daily_df=daily_df,
    )
