"""画面 2（M-2）ダッシュボード全体の集計オーケストレーション。"""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from src.analytics.channel_metrics.daily_frames import (
    _build_channel_daily_frame,
    _build_channel_summary_df,
    _compute_platform_cpa,
)
from src.analytics.channel_metrics.missing_ads import detect_term_missing_ad_days
from src.analytics.channel_metrics.models import (
    DashboardAnalysisResult,
    _filter_by_course_term,
    _get_other_term_ranges_for_lp,
)
from src.analytics.channel_metrics.overall_summary import _build_overall_summary
from src.analytics.constants import PAID_CHANNELS

_EMPTY_GA4_COLS = [
    "date",
    "landing_page",
    "channel_group",
    "sessions",
    "total_users",
    "new_users",
    "engaged_sessions",
    "form_start",
    "application_submit",
]

_EMPTY_ADS_COLS = [
    "date",
    "platform",
    "campaign_name",
    "course_id",
    "term_id",
    "impressions",
    "clicks",
    "cost_jpy",
    "platform_conversions",
]


def _slice_ga4_excluding_other_terms(
    term_row: pd.Series,
    ga4_full_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    master_df: pd.DataFrame | None,
) -> tuple[pd.DataFrame, set[str]]:
    """指定期間の LP 向け GA4 データを抽出し、同一 LP の他募集回期間に属する行を除外する。"""
    landing_page = str(term_row["landing_page"])
    ga4_win = (
        ga4_full_df[
            (ga4_full_df["landing_page"] == landing_page)
            & (ga4_full_df["date"] >= start_date)
            & (ga4_full_df["date"] <= end_date)
        ].copy()
        if not ga4_full_df.empty
        else pd.DataFrame(columns=_EMPTY_GA4_COLS)
    )
    excluded_overlap_dates: set[str] = set()
    if not ga4_win.empty and master_df is not None and not master_df.empty:
        other_ranges = _get_other_term_ranges_for_lp(term_row, master_df)
        if other_ranges:
            other_mask = pd.Series(False, index=ga4_win.index)
            for o_start, o_end in other_ranges:
                other_mask |= (ga4_win["date"] >= o_start) & (ga4_win["date"] <= o_end)
            if other_mask.any():
                excluded_overlap_dates = set(ga4_win.loc[other_mask, "date"].astype(str))
                ga4_win = ga4_win[~other_mask].copy()
    return ga4_win, excluded_overlap_dates


def _has_any_in_recruitment_period(
    term_row: pd.Series,
    ga4_full_df: pd.DataFrame,
    ads_full_df: pd.DataFrame,
    apps_full_df: pd.DataFrame,
    rec_start: str,
    rec_bound_end: str,
) -> bool:
    """募集期間内（基準日まで）に 3 ソースのいずれかに実績が存在するかを判定する。"""
    if rec_start > rec_bound_end:
        return False
    course_id = str(term_row["course_id"])
    term_id = str(term_row["term_id"])
    landing_page = str(term_row["landing_page"])

    if not apps_full_df.empty:
        t_apps = _filter_by_course_term(apps_full_df, course_id, term_id)
        if not t_apps.empty and ((t_apps["date"] >= rec_start) & (t_apps["date"] <= rec_bound_end)).any():
            return True
    if not ga4_full_df.empty:
        t_ga4 = ga4_full_df[
            (ga4_full_df["landing_page"] == landing_page)
            & (ga4_full_df["date"] >= rec_start)
            & (ga4_full_df["date"] <= rec_bound_end)
        ]
        if not t_ga4.empty:
            return True
    if not ads_full_df.empty:
        t_ads = _filter_by_course_term(ads_full_df, course_id, term_id)
        if not t_ads.empty and ((t_ads["date"] >= rec_start) & (t_ads["date"] <= rec_bound_end)).any():
            return True
    return False


def _detect_full_data_gap_dates(
    start_date: str,
    end_date: str,
    rec_start: str,
    rec_bound_end: str,
    overlaps_rec: bool,
    has_any_in_rec: bool,
    arrived_any_source_dates: set[str],
) -> list[str]:
    """募集回に実績があり選択範囲と募集期間が重なる範囲で、全ソース未着の日付一覧を返す。"""
    if not (overlaps_rec and has_any_in_rec):
        return []
    rec_eff_start = max(start_date, rec_start)
    rec_eff_end = min(end_date, rec_bound_end)
    if rec_eff_start > rec_eff_end:
        return []
    s_dt_gap = datetime.strptime(rec_eff_start, "%Y-%m-%d").date()
    e_dt_gap = datetime.strptime(rec_eff_end, "%Y-%m-%d").date()
    span_days = (e_dt_gap - s_dt_gap).days + 1
    return [
        d_str
        for offset in range(span_days)
        if (d_str := (s_dt_gap + timedelta(days=offset)).strftime("%Y-%m-%d"))
        not in arrived_any_source_dates
    ]


def _build_rolling_lookback_context(
    term_row: pd.Series,
    ga4_full_df: pd.DataFrame,
    ads_full_df: pd.DataFrame,
    apps_full_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    selected_channels: list[str] | None,
    reference_date: str,
    master_df: pd.DataFrame | None,
    ch_daily: pd.DataFrame,
    paid_daily: pd.DataFrame,
    platform_daily: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool]:
    """7 日ローリング合算の先頭 6 日間を正確に算出するための先行コンテキストを構築する。"""
    rec_start = str(term_row["recruitment_start"])
    course_id = str(term_row["course_id"])
    term_id = str(term_row["term_id"])

    start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
    minus_6d = (start_dt - timedelta(days=6)).strftime("%Y-%m-%d")
    lookback_start = max(rec_start, minus_6d) if start_date >= rec_start else minus_6d
    has_partial_rolling_head = lookback_start > minus_6d

    if lookback_start >= start_date:
        return ch_daily, paid_daily, platform_daily, has_partial_rolling_head

    ga4_lb_all, _ = _slice_ga4_excluding_other_terms(
        term_row=term_row,
        ga4_full_df=ga4_full_df,
        start_date=lookback_start,
        end_date=end_date,
        master_df=master_df,
    )
    ads_lb = (
        _filter_by_course_term(ads_full_df, course_id, term_id).copy()
        if not ads_full_df.empty
        else pd.DataFrame(columns=_EMPTY_ADS_COLS)
    )
    if not ads_lb.empty:
        ads_lb = ads_lb[(ads_lb["date"] >= lookback_start) & (ads_lb["date"] <= end_date)]

    missing_ads_lb = detect_term_missing_ad_days(
        term_row=term_row,
        ga4_full_df=ga4_full_df,
        ads_full_df=ads_full_df,
        apps_full_df=apps_full_df,
        start_date=lookback_start,
        end_date=end_date,
        reference_date=reference_date,
        master_df=master_df,
    )
    rolling_ch_daily, ads_lb_sel = _build_channel_daily_frame(
        ga4_win_all=ga4_lb_all,
        ads_win=ads_lb,
        selected_channels=selected_channels,
        missing_ads=missing_ads_lb,
    )
    rolling_paid_daily = (
        rolling_ch_daily[rolling_ch_daily["channel_group"].isin(PAID_CHANNELS)]
        .copy()
        .reset_index(drop=True)
    )
    rolling_platform_daily, _ = _compute_platform_cpa(
        ads_win=ads_lb_sel,
        missing_by_platform=missing_ads_lb.missing_by_platform,
        fallback_missing_dates=missing_ads_lb.affected_dates_for_channels(selected_channels),
    )
    prior_dates = {d for d in rolling_ch_daily["date"].unique() if d < start_date}
    if not prior_dates:
        has_partial_rolling_head = True
    return rolling_ch_daily, rolling_paid_daily, rolling_platform_daily, has_partial_rolling_head


def analyze_term_dashboard(
    term_row: pd.Series,
    ga4_full_df: pd.DataFrame,
    ads_full_df: pd.DataFrame,
    apps_full_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    selected_channels: list[str] | None,
    reference_date: str,
    master_df: pd.DataFrame | None = None,
    term_has_in_period_data: bool | None = None,
) -> DashboardAnalysisResult:
    """画面 2（M-2）の全セクション集計を一括実行する。"""
    term_id = str(term_row["term_id"])
    course_id = str(term_row["course_id"])
    rec_start = str(term_row["recruitment_start"])
    rec_end = str(term_row["recruitment_end"])
    includes_out_of_period = (start_date < rec_start) or (end_date > rec_end)

    ga4_win_all, excluded_overlap_ga4_dates = _slice_ga4_excluding_other_terms(
        term_row=term_row,
        ga4_full_df=ga4_full_df,
        start_date=start_date,
        end_date=end_date,
        master_df=master_df,
    )
    excluded_other_term_ga4_days = len(excluded_overlap_ga4_dates)

    apps_win = (
        _filter_by_course_term(apps_full_df, course_id, term_id).copy()
        if not apps_full_df.empty
        else pd.DataFrame(columns=["date", "course_id", "term_id", "applications"])
    )
    if not apps_win.empty:
        apps_win = apps_win[(apps_win["date"] >= start_date) & (apps_win["date"] <= end_date)]

    ads_win = (
        _filter_by_course_term(ads_full_df, course_id, term_id).copy()
        if not ads_full_df.empty
        else pd.DataFrame(columns=_EMPTY_ADS_COLS)
    )
    if not ads_win.empty:
        ads_win = ads_win[(ads_win["date"] >= start_date) & (ads_win["date"] <= end_date)]

    rec_bound_end = min(rec_end, reference_date)
    overlaps_rec = max(start_date, rec_start) <= min(end_date, rec_bound_end)
    if term_has_in_period_data is None:
        has_any_in_rec = _has_any_in_recruitment_period(
            term_row=term_row,
            ga4_full_df=ga4_full_df,
            ads_full_df=ads_full_df,
            apps_full_df=apps_full_df,
            rec_start=rec_start,
            rec_bound_end=rec_bound_end,
        )
    else:
        has_any_in_rec = bool(term_has_in_period_data)

    ga4_dates = set(ga4_win_all["date"]) if not ga4_win_all.empty else set()
    app_dates = set(apps_win["date"]) if not apps_win.empty else set()
    ad_dates_in_win = set(ads_win["date"]) if not ads_win.empty else set()
    arrived_any_source_dates = app_dates | ga4_dates | ad_dates_in_win | excluded_overlap_ga4_dates

    full_data_gap_dates = _detect_full_data_gap_dates(
        start_date=start_date,
        end_date=end_date,
        rec_start=rec_start,
        rec_bound_end=rec_bound_end,
        overlaps_rec=overlaps_rec,
        has_any_in_rec=has_any_in_rec,
        arrived_any_source_dates=arrived_any_source_dates,
    )

    missing_ads = detect_term_missing_ad_days(
        term_row=term_row,
        ga4_full_df=ga4_full_df,
        ads_full_df=ads_full_df,
        apps_full_df=apps_full_df,
        start_date=start_date,
        end_date=end_date,
        reference_date=reference_date,
        master_df=master_df,
        extra_full_gap_dates=full_data_gap_dates,
    )

    overall = _build_overall_summary(
        term_row=term_row,
        ga4_win_all=ga4_win_all,
        apps_win=apps_win,
        ads_win=ads_win,
        start_date=start_date,
        end_date=end_date,
        reference_date=reference_date,
        includes_out_of_period=includes_out_of_period,
        overlaps_rec=overlaps_rec,
        excluded_other_term_ga4_days=excluded_other_term_ga4_days,
        full_data_gap_dates=full_data_gap_dates,
        missing_ads=missing_ads,
    )

    ch_daily, ads_win_sel = _build_channel_daily_frame(
        ga4_win_all=ga4_win_all,
        ads_win=ads_win,
        selected_channels=selected_channels,
        missing_ads=missing_ads,
    )
    calendar_gap_dates = sorted((app_dates - ga4_dates - ad_dates_in_win) | set(full_data_gap_dates))
    channel_summary_df = _build_channel_summary_df(ch_daily, missing_ads)

    paid_daily = ch_daily[ch_daily["channel_group"].isin(PAID_CHANNELS)].copy().reset_index(drop=True)
    paid_summary = channel_summary_df[channel_summary_df["is_paid"]].copy().reset_index(drop=True)
    platform_daily, platform_summary = _compute_platform_cpa(
        ads_win=ads_win_sel,
        missing_by_platform=missing_ads.missing_by_platform,
        fallback_missing_dates=missing_ads.affected_dates_for_channels(selected_channels),
    )

    (
        rolling_ch_daily,
        rolling_paid_daily,
        rolling_platform_daily,
        has_partial_rolling_head,
    ) = _build_rolling_lookback_context(
        term_row=term_row,
        ga4_full_df=ga4_full_df,
        ads_full_df=ads_full_df,
        apps_full_df=apps_full_df,
        start_date=start_date,
        end_date=end_date,
        selected_channels=selected_channels,
        reference_date=reference_date,
        master_df=master_df,
        ch_daily=ch_daily,
        paid_daily=paid_daily,
        platform_daily=platform_daily,
    )

    return DashboardAnalysisResult(
        overall=overall,
        missing_ads=missing_ads,
        channel_daily_df=ch_daily,
        channel_summary_df=channel_summary_df,
        paid_cpa_daily_df=paid_daily,
        paid_cpa_summary_df=paid_summary,
        platform_daily_df=platform_daily,
        platform_summary_df=platform_summary,
        rolling_channel_daily_df=rolling_ch_daily,
        rolling_paid_cpa_daily_df=rolling_paid_daily,
        rolling_platform_daily_df=rolling_platform_daily,
        calendar_gap_dates=calendar_gap_dates,
        has_partial_rolling_head=has_partial_rolling_head,
    )
