"""ファネル分析（R-1）の時系列バンドル（分母・低母数フラグ・日次オーバーレイ）構築ロジック。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.analytics.channel_metrics import (
    _week_start_series,
    build_channel_series_by_granularity,
    safe_div,
)
from src.analytics.constants import (
    FUNNEL_MIN_DENOMINATOR_POINT,
    GRANULARITY_DAILY,
    GRANULARITY_ROLLING_7D,
    GRANULARITY_WEEKLY,
)
from src.analytics.funnel.models import FunnelTimeseriesBundle


def _compute_rolling_7d_sum(
    dates: pd.Series,
    vals: pd.Series,
    keep_mask: pd.Series,
) -> pd.Series:
    """暦日 7 日窓の合計値（分母件数確認・低母数判定用、欠損日は NaN 保持）。"""
    dt_idx = pd.to_datetime(dates)
    val_s = pd.Series(pd.to_numeric(vals, errors="coerce").to_numpy(dtype=float), index=dt_idx)
    rolled = val_s.rolling("7D", min_periods=1).sum().to_numpy(dtype=float)
    out = pd.Series(rolled, index=dates.index, dtype=float)
    return out.where(keep_mask.to_numpy(dtype=bool), np.nan)


def _build_daily_total_and_overlay(
    work: pd.DataFrame,
    merged_gap_list: list[str],
    display_start_date: str | None,
    min_denom_point: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """選択チャネル合計の日次集計と表示期間の日次生値オーバーレイを構築する。"""
    valid_ga4 = work[work["sessions"].notna()]
    all_dates = sorted(set(work["date"].unique()) | set(merged_gap_list))

    if not valid_ga4.empty:
        tot_daily = (
            valid_ga4.groupby("date", as_index=False)
            .agg(
                sessions=("sessions", "sum"),
                form_start=("form_start", "sum"),
                application_submit=("application_submit", "sum"),
            )
            .sort_values("date")
            .reset_index(drop=True)
        )
        tot_daily = pd.merge(pd.DataFrame({"date": all_dates}), tot_daily, on="date", how="left")
    else:
        tot_daily = pd.DataFrame(
            {
                "date": all_dates,
                "sessions": [np.nan] * len(all_dates),
                "form_start": [np.nan] * len(all_dates),
                "application_submit": [np.nan] * len(all_dates),
            }
        )

    overlay_src = (
        tot_daily[tot_daily["date"] >= display_start_date].copy()
        if display_start_date
        else tot_daily.copy()
    )
    overlay_df = pd.DataFrame(
        {
            "date": overlay_src["date"],
            "denom_sessions": overlay_src["sessions"],
            "denom_form_start": overlay_src["form_start"],
            "form_start_rate": [
                safe_div(f, s) if pd.notna(s) else np.nan
                for f, s in zip(overlay_src["form_start"], overlay_src["sessions"])
            ],
            "submit_completion_rate": [
                safe_div(a, f) if pd.notna(s) else np.nan
                for a, f, s in zip(
                    overlay_src["application_submit"],
                    overlay_src["form_start"],
                    overlay_src["sessions"],
                )
            ],
        }
    ).reset_index(drop=True)
    overlay_df["is_low_n_form"] = overlay_df["denom_sessions"].notna() & (
        overlay_df["denom_sessions"] < min_denom_point
    )
    overlay_df["is_low_n_submit"] = overlay_df["denom_form_start"].notna() & (
        overlay_df["denom_form_start"] < min_denom_point
    )
    return tot_daily, overlay_src, overlay_df


def _compute_weekly_denoms(
    work: pd.DataFrame,
    overlay_src: pd.DataFrame,
    display_start_date: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """週次粒度のチャネル別・合計分母件数フレームを算出する。"""
    scope = work[work["date"] >= display_start_date].copy() if display_start_date else work.copy()
    scope["week_start"] = _week_start_series(scope["date"])
    ch_denom_rows = []
    for (wk, ch), grp in scope.groupby(["week_start", "channel_group"], sort=True):
        g_ok = grp[grp["sessions"].notna()]
        ch_denom_rows.append(
            {
                "date": str(wk),
                "channel_group": str(ch),
                "denom_sessions": float(g_ok["sessions"].sum()) if not g_ok.empty else np.nan,
                "denom_form_start": float(g_ok["form_start"].sum()) if not g_ok.empty else np.nan,
            }
        )
    ch_denom_df = (
        pd.DataFrame(ch_denom_rows)
        if ch_denom_rows
        else pd.DataFrame(columns=["date", "channel_group", "denom_sessions", "denom_form_start"])
    )

    tot_scope = overlay_src.copy()
    tot_scope["week_start"] = _week_start_series(tot_scope["date"])
    tot_denom_rows = []
    for wk, grp in tot_scope.groupby("week_start", sort=True):
        g_ok = grp[grp["sessions"].notna()]
        tot_denom_rows.append(
            {
                "date": str(wk),
                "denom_sessions": float(g_ok["sessions"].sum()) if not g_ok.empty else np.nan,
                "denom_form_start": float(g_ok["form_start"].sum()) if not g_ok.empty else np.nan,
            }
        )
    tot_denom_df = (
        pd.DataFrame(tot_denom_rows)
        if tot_denom_rows
        else pd.DataFrame(columns=["date", "denom_sessions", "denom_form_start"])
    )
    return ch_denom_df, tot_denom_df


def _compute_rolling_7d_denoms(
    work: pd.DataFrame,
    tot_daily: pd.DataFrame,
    display_start_date: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """7 日ローリング粒度のチャネル別・合計分母件数フレームを算出する。"""
    ch_parts: list[pd.DataFrame] = []
    for ch, grp in work.sort_values(["channel_group", "date"]).groupby("channel_group", sort=False):
        keep = grp["sessions"].notna()
        part = pd.DataFrame(
            {
                "date": grp["date"],
                "channel_group": str(ch),
                "denom_sessions": _compute_rolling_7d_sum(grp["date"], grp["sessions"], keep),
                "denom_form_start": _compute_rolling_7d_sum(grp["date"], grp["form_start"], keep),
            }
        )
        if display_start_date:
            part = part[part["date"] >= display_start_date]
        ch_parts.append(part)
    ch_denom_df = (
        pd.concat(ch_parts, ignore_index=True)
        if ch_parts
        else pd.DataFrame(columns=["date", "channel_group", "denom_sessions", "denom_form_start"])
    )

    keep_tot = tot_daily["sessions"].notna()
    tot_denom_df = pd.DataFrame(
        {
            "date": tot_daily["date"],
            "denom_sessions": _compute_rolling_7d_sum(tot_daily["date"], tot_daily["sessions"], keep_tot),
            "denom_form_start": _compute_rolling_7d_sum(tot_daily["date"], tot_daily["form_start"], keep_tot),
        }
    )
    if display_start_date:
        tot_denom_df = tot_denom_df[tot_denom_df["date"] >= display_start_date].reset_index(drop=True)
    return ch_denom_df, tot_denom_df


def _expand_calendar_gaps(
    channel_daily_df: pd.DataFrame,
    display_start_date: str | None,
    display_end_date: str | None,
    gap_dates: list[str] | None,
) -> list[str]:
    """選択期間の連続暦日軸から全ソース欠損の中抜け日を gap_dates に補完して返す。"""
    merged_gaps: set[str] = set(gap_dates or [])
    if not channel_daily_df.empty:
        existing_dates = set(channel_daily_df["date"].astype(str).unique())
        span_start = display_start_date or min(existing_dates)
        span_end = display_end_date or max(existing_dates)
        if span_start <= span_end:
            for d in pd.date_range(span_start, span_end, freq="D"):
                d_str = d.strftime("%Y-%m-%d")
                if d_str not in existing_dates:
                    merged_gaps.add(d_str)
    return sorted(merged_gaps)


def _attach_denom_and_low_n_flags(
    series_df: pd.DataFrame,
    denom_df: pd.DataFrame,
    join_cols: str | list[str],
    min_denom_point: int,
) -> pd.DataFrame:
    """時系列フレームへ分母件数と低母数フラグ（< min_denom_point）を結合して返す。"""
    out = pd.merge(series_df, denom_df, on=join_cols, how="left")
    out["is_low_n_form"] = out["denom_sessions"].notna() & (
        out["denom_sessions"] < min_denom_point
    )
    out["is_low_n_submit"] = out["denom_form_start"].notna() & (
        out["denom_form_start"] < min_denom_point
    )
    return out


def build_funnel_timeseries_bundle(
    channel_daily_df: pd.DataFrame,
    granularity: str = GRANULARITY_ROLLING_7D,
    hide_unassigned: bool = True,
    display_start_date: str | None = None,
    display_end_date: str | None = None,
    gap_dates: list[str] | None = None,
    min_denom_point: int = FUNNEL_MIN_DENOMINATOR_POINT,
) -> FunnelTimeseriesBundle:
    """R-1 上下 2 段連動グラフ用の時系列バンドルを構築する。

    - 選択期間の連続暦日軸（[display_start_date, display_end_date]）で全ソース欠損の中抜け日も NaN 保持する。
    - 既存の build_channel_series_by_granularity を再利用し、M-2 との計算一致を保証する。
    - 各時点の分母件数（denom_sessions, denom_form_start）と低母数フラグ（< min_denom_point）を付与する。
    """
    merged_gap_list = _expand_calendar_gaps(
        channel_daily_df, display_start_date, display_end_date, gap_dates
    )
    ch_series, tot_series, period_avg = build_channel_series_by_granularity(
        channel_daily_df=channel_daily_df,
        granularity=granularity,
        hide_unassigned=hide_unassigned,
        display_start_date=display_start_date,
        gap_dates=merged_gap_list,
    )

    if channel_daily_df.empty:
        empty_overlay = pd.DataFrame(
            columns=[
                "date",
                "denom_sessions",
                "denom_form_start",
                "form_start_rate",
                "submit_completion_rate",
                "is_low_n_form",
                "is_low_n_submit",
            ]
        )
        for df_t in (ch_series, tot_series):
            df_t["denom_sessions"] = np.nan
            df_t["denom_form_start"] = np.nan
            df_t["is_low_n_form"] = False
            df_t["is_low_n_submit"] = False
        return FunnelTimeseriesBundle(
            channel_series_df=ch_series,
            total_series_df=tot_series,
            daily_total_overlay_df=empty_overlay,
            period_avg=period_avg,
        )

    work = channel_daily_df.copy()
    if hide_unassigned and "Unassigned" in work["channel_group"].unique():
        non_u = work[work["channel_group"] != "Unassigned"]
        if not non_u.empty:
            work = non_u.copy()

    tot_daily, overlay_src, overlay_df = _build_daily_total_and_overlay(
        work, merged_gap_list, display_start_date, min_denom_point
    )

    if granularity == GRANULARITY_WEEKLY:
        ch_denom_df, tot_denom_df = _compute_weekly_denoms(work, overlay_src, display_start_date)
    elif granularity == GRANULARITY_DAILY:
        scope = work[work["date"] >= display_start_date].copy() if display_start_date else work.copy()
        ch_denom_df = (
            scope[["date", "channel_group", "sessions", "form_start"]]
            .rename(columns={"sessions": "denom_sessions", "form_start": "denom_form_start"})
            .drop_duplicates(subset=["date", "channel_group"])
        )
        tot_denom_df = overlay_df[["date", "denom_sessions", "denom_form_start"]].copy()
    else:
        ch_denom_df, tot_denom_df = _compute_rolling_7d_denoms(work, tot_daily, display_start_date)

    ch_out = _attach_denom_and_low_n_flags(
        ch_series, ch_denom_df, ["date", "channel_group"], min_denom_point
    )
    tot_out = _attach_denom_and_low_n_flags(tot_series, tot_denom_df, "date", min_denom_point)

    return FunnelTimeseriesBundle(
        channel_series_df=ch_out,
        total_series_df=tot_out,
        daily_total_overlay_df=overlay_df,
        period_avg=period_avg,
    )
