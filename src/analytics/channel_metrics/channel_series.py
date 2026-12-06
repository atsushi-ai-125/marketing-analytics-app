"""チャネル別および全体セッション・3段階 CVR の粒度別（7日ローリング／週次／日次）時系列集計。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.analytics.channel_metrics.models import safe_div
from src.analytics.constants import (
    GRANULARITY_DAILY,
    GRANULARITY_ROLLING_7D,
    GRANULARITY_WEEKLY,
)

_CHANNEL_SERIES_COLS = [
    "date",
    "channel_group",
    "sessions",
    "form_start_rate",
    "submit_completion_rate",
    "channel_cvr",
]

_TOTAL_SERIES_COLS = [
    "date",
    "sessions",
    "form_start_rate",
    "submit_completion_rate",
    "channel_cvr",
]


def _week_start_series(date_series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(date_series)
    return (dt - pd.to_timedelta(dt.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d")


def _rolling_7d_ratio(
    dates: pd.Series,
    num: pd.Series,
    den: pd.Series,
    keep_mask: pd.Series,
) -> pd.Series:
    """暦日 7 日窓で `Σ分子 ÷ Σ分母` を算出する（単純平均禁止・欠損日空白保持）。"""
    dt_idx = pd.to_datetime(dates)
    num_s = pd.Series(pd.to_numeric(num, errors="coerce").to_numpy(dtype=float), index=dt_idx)
    den_s = pd.Series(pd.to_numeric(den, errors="coerce").to_numpy(dtype=float), index=dt_idx)
    # 分子または分母が NaN の行は両側除外して窓合計から外す
    both_valid = num_s.notna() & den_s.notna()
    num_clean = num_s.where(both_valid, np.nan)
    den_clean = den_s.where(both_valid, np.nan)

    roll_num = num_clean.rolling("7D", min_periods=1).sum().to_numpy(dtype=float)
    roll_den = den_clean.rolling("7D", min_periods=1).sum().to_numpy(dtype=float)

    valid_den = (roll_den > 0.0) & (~np.isnan(roll_num)) & (~np.isnan(roll_den))
    ratio = np.full(len(roll_num), np.nan, dtype=float)
    np.divide(roll_num, roll_den, out=ratio, where=valid_den)
    out = pd.Series(ratio, index=dates.index, dtype=float)
    return out.where(keep_mask.to_numpy(dtype=bool), np.nan)


def _rolling_7d_mean(
    dates: pd.Series,
    vals: pd.Series,
    keep_mask: pd.Series,
) -> pd.Series:
    """暦日 7 日窓で 1 日あたり平均を算出する（欠損日空白保持）。"""
    dt_idx = pd.to_datetime(dates)
    val_s = pd.Series(pd.to_numeric(vals, errors="coerce").to_numpy(dtype=float), index=dt_idx)
    rolled = val_s.rolling("7D", min_periods=1).mean()
    out = pd.Series(rolled.to_numpy(dtype=float), index=dates.index, dtype=float)
    return out.where(keep_mask.to_numpy(dtype=bool), np.nan)


def _build_weekly_channel_series(
    period_scope: pd.DataFrame,
    tot_daily: pd.DataFrame,
    display_start_date: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """週次（月曜始まり）のチャネル別・全体系列を構築する。"""
    empty_series = pd.DataFrame(columns=_CHANNEL_SERIES_COLS)
    empty_total = pd.DataFrame(columns=_TOTAL_SERIES_COLS)

    wk_work = period_scope.copy()
    wk_work["week_start"] = _week_start_series(wk_work["date"])
    ch_rows: list[dict[str, object]] = []
    for (wk, ch), grp in wk_work.groupby(["week_start", "channel_group"], sort=True):
        g_ok = grp[grp["sessions"].notna()]
        if g_ok.empty:
            ch_rows.append(
                {
                    "date": str(wk),
                    "channel_group": str(ch),
                    "sessions": np.nan,
                    "form_start_rate": np.nan,
                    "submit_completion_rate": np.nan,
                    "channel_cvr": np.nan,
                }
            )
        else:
            s_s = float(g_ok["sessions"].sum())
            s_f = float(g_ok["form_start"].sum())
            s_a = float(g_ok["application_submit"].sum())
            ch_rows.append(
                {
                    "date": str(wk),
                    "channel_group": str(ch),
                    "sessions": s_s,
                    "form_start_rate": safe_div(s_f, s_s),
                    "submit_completion_rate": safe_div(s_a, s_f),
                    "channel_cvr": safe_div(s_a, s_s),
                }
            )
    series_df = pd.DataFrame(ch_rows) if ch_rows else empty_series

    wk_tot = (
        tot_daily[tot_daily["date"] >= display_start_date].copy()
        if display_start_date
        else tot_daily.copy()
    )
    wk_tot["week_start"] = _week_start_series(wk_tot["date"])
    tot_rows: list[dict[str, object]] = []
    for wk, grp in wk_tot.groupby("week_start", sort=True):
        g_ok = grp[grp["sessions"].notna()]
        if g_ok.empty:
            tot_rows.append(
                {
                    "date": str(wk),
                    "sessions": np.nan,
                    "form_start_rate": np.nan,
                    "submit_completion_rate": np.nan,
                    "channel_cvr": np.nan,
                }
            )
        else:
            s_s = float(g_ok["sessions"].sum())
            s_f = float(g_ok["form_start"].sum())
            s_a = float(g_ok["application_submit"].sum())
            tot_rows.append(
                {
                    "date": str(wk),
                    "sessions": s_s,
                    "form_start_rate": safe_div(s_f, s_s),
                    "submit_completion_rate": safe_div(s_a, s_f),
                    "channel_cvr": safe_div(s_a, s_s),
                }
            )
    total_series_df = pd.DataFrame(tot_rows) if tot_rows else empty_total
    return series_df, total_series_df


def _build_daily_channel_series(
    period_scope: pd.DataFrame,
    tot_daily: pd.DataFrame,
    gap_set: set[str],
    display_start_date: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """日次のチャネル別・全体系列を構築する（欠損日・gap_dates は NaN 保持）。"""
    empty_series = pd.DataFrame(columns=_CHANNEL_SERIES_COLS)
    daily_src = period_scope.copy()
    daily_parts: list[pd.DataFrame] = []
    daily_dates = sorted(
        set(daily_src["date"].unique())
        | {d for d in gap_set if not display_start_date or d >= display_start_date}
    )
    for ch, grp in daily_src.groupby("channel_group", sort=True):
        g_base = pd.merge(
            pd.DataFrame({"date": daily_dates}),
            grp[_TOTAL_SERIES_COLS],
            on="date",
            how="left",
        )
        g_base["channel_group"] = str(ch)
        daily_parts.append(g_base[_CHANNEL_SERIES_COLS])
    series_df = (
        pd.concat(daily_parts, ignore_index=True)
        .sort_values(["date", "channel_group"])
        .reset_index(drop=True)
        if daily_parts
        else empty_series
    )

    tot_disp = (
        tot_daily[tot_daily["date"] >= display_start_date].copy()
        if display_start_date
        else tot_daily.copy()
    )
    tot_disp["form_start_rate"] = [
        safe_div(f, s) if pd.notna(s) else np.nan
        for f, s in zip(tot_disp["form_start"], tot_disp["sessions"])
    ]
    tot_disp["submit_completion_rate"] = [
        safe_div(a, f) if pd.notna(s) else np.nan
        for a, f, s in zip(
            tot_disp["application_submit"], tot_disp["form_start"], tot_disp["sessions"]
        )
    ]
    tot_disp["channel_cvr"] = [
        safe_div(a, s) if pd.notna(s) else np.nan
        for a, s in zip(tot_disp["application_submit"], tot_disp["sessions"])
    ]
    total_series_df = tot_disp[_TOTAL_SERIES_COLS].reset_index(drop=True)
    return series_df, total_series_df


def _build_rolling_7d_channel_series(
    work: pd.DataFrame,
    valid_ga4: pd.DataFrame,
    tot_daily: pd.DataFrame,
    all_dates: list[str],
    display_start_date: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """7 日ローリング合算のチャネル別・全体系列を構築する。"""
    empty_series = pd.DataFrame(columns=_CHANNEL_SERIES_COLS)
    active_ga4_dates = sorted(valid_ga4["date"].unique())
    active_ga4_set = set(active_ga4_dates)
    active_dt_idx = pd.to_datetime(active_ga4_dates)
    if len(active_dt_idx) > 0:
        denom_days_by_date: dict[str, float] = dict(
            zip(
                active_ga4_dates,
                pd.Series(1.0, index=active_dt_idx)
                .rolling("7D", min_periods=1)
                .sum()
                .to_numpy(dtype=float),
            )
        )
    else:
        denom_days_by_date = {}

    parts: list[pd.DataFrame] = []
    for ch, grp in work.sort_values(["channel_group", "date"]).groupby("channel_group", sort=False):
        ch_str = str(ch)
        ch_sess_map: dict[str, float] = {}
        if len(active_dt_idx) > 0:
            ch_valid_sess = (
                grp[grp["sessions"].notna()]
                .groupby("date")["sessions"]
                .sum()
            )
            ch_on_active = pd.Series(
                [float(ch_valid_sess.get(d, 0.0)) for d in active_ga4_dates],
                index=active_dt_idx,
                dtype=float,
            )
            ch_roll_sum = ch_on_active.rolling("7D", min_periods=1).sum().to_numpy(dtype=float)
            for d, rsum in zip(active_ga4_dates, ch_roll_sum):
                denom = denom_days_by_date[d]
                ch_sess_map[d] = rsum / denom if denom > 0 else np.nan

        g_cvr = grp.copy()
        keep = grp["sessions"].notna()
        g_cvr["form_start_rate"] = _rolling_7d_ratio(
            grp["date"], grp["form_start"], grp["sessions"], keep
        )
        g_cvr["submit_completion_rate"] = _rolling_7d_ratio(
            grp["date"], grp["application_submit"], grp["form_start"], keep
        )
        g_cvr["channel_cvr"] = _rolling_7d_ratio(
            grp["date"], grp["application_submit"], grp["sessions"], keep
        )
        cvr_merged = pd.merge(
            pd.DataFrame({"date": all_dates}),
            g_cvr[["date", "form_start_rate", "submit_completion_rate", "channel_cvr"]],
            on="date",
            how="left",
        )
        cvr_merged["channel_group"] = ch_str
        cvr_merged["sessions"] = [
            ch_sess_map[d] if d in active_ga4_set else np.nan for d in cvr_merged["date"]
        ]
        parts.append(cvr_merged[_CHANNEL_SERIES_COLS])

    series_df = (
        pd.concat(parts, ignore_index=True)
        .sort_values(["date", "channel_group"])
        .reset_index(drop=True)
        if parts
        else empty_series
    )

    keep_tot = tot_daily["sessions"].notna()
    tot_out = pd.DataFrame(
        {
            "date": tot_daily["date"],
            "sessions": _rolling_7d_mean(tot_daily["date"], tot_daily["sessions"], keep_tot),
            "form_start_rate": _rolling_7d_ratio(
                tot_daily["date"], tot_daily["form_start"], tot_daily["sessions"], keep_tot
            ),
            "submit_completion_rate": _rolling_7d_ratio(
                tot_daily["date"],
                tot_daily["application_submit"],
                tot_daily["form_start"],
                keep_tot,
            ),
            "channel_cvr": _rolling_7d_ratio(
                tot_daily["date"],
                tot_daily["application_submit"],
                tot_daily["sessions"],
                keep_tot,
            ),
        }
    )

    if display_start_date:
        series_df = series_df[series_df["date"] >= display_start_date].reset_index(drop=True)
        tot_out = tot_out[tot_out["date"] >= display_start_date].reset_index(drop=True)
    return series_df, tot_out


def build_channel_series_by_granularity(
    channel_daily_df: pd.DataFrame,
    granularity: str = GRANULARITY_ROLLING_7D,
    hide_unassigned: bool = False,
    display_start_date: str | None = None,
    gap_dates: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float | None]]:
    """チャネル別および選択チャネル合計のセッション・3段階 CVR 系列を指定粒度で構築する。

    - 7 日ローリング合算のセッション数は、全チャネル共通の GA4 稼働日集合を分母として
      各チャネルの 7 日合計を割ることで「積み上げ上端 == 全体 7 日平均」を数学的に一致させる。
    - GA4 全欠損日および gap_dates（GA4・広告とも欠損し申込のみ存在する日）は暦日軸に NaN 行として保持し、
      折れ線・積み上げ面が欠損日をまたいで補間されないようにする。
    - display_start_date を指定すると、先行 6 日コンテキストでローリング計算後に表示期間のみ切り出す
      （期間平均 period_avg は常に表示期間内のみで算出）。
    """
    empty_series = pd.DataFrame(columns=_CHANNEL_SERIES_COLS)
    empty_total = pd.DataFrame(columns=_TOTAL_SERIES_COLS)
    empty_avg: dict[str, float | None] = {
        "form_start_rate": None,
        "submit_completion_rate": None,
        "channel_cvr": None,
    }
    if channel_daily_df.empty:
        return empty_series, empty_total, empty_avg

    work = channel_daily_df.copy()
    if hide_unassigned and "Unassigned" in work["channel_group"].unique():
        non_unassigned = work[work["channel_group"] != "Unassigned"]
        if not non_unassigned.empty:
            work = non_unassigned.copy()

    # 期間平均（水平点線用）は必ず表示期間内（display_start_date 以降）のみで算出する
    period_scope = work[work["date"] >= display_start_date] if display_start_date else work
    valid_period = period_scope[period_scope["sessions"].notna()]
    tot_sess = float(valid_period["sessions"].sum()) if not valid_period.empty else 0.0
    tot_form = float(valid_period["form_start"].sum()) if not valid_period.empty else 0.0
    tot_sub = float(valid_period["application_submit"].sum()) if not valid_period.empty else 0.0
    period_avg = {
        "form_start_rate": safe_div(tot_form, tot_sess),
        "submit_completion_rate": safe_div(tot_sub, tot_form),
        "channel_cvr": safe_div(tot_sub, tot_sess),
    }

    valid_ga4 = work[work["sessions"].notna()]
    gap_set = set(gap_dates or [])
    all_dates = sorted(set(work["date"].unique()) | gap_set)

    # 選択チャネル合計の日次合算ベース（GA4 欠損日・gap_dates は sessions=NaN のまま保持）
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
        tot_daily = pd.merge(
            pd.DataFrame({"date": all_dates}),
            tot_daily,
            on="date",
            how="left",
        )
    else:
        tot_daily = pd.DataFrame(
            {
                "date": all_dates,
                "sessions": [np.nan] * len(all_dates),
                "form_start": [np.nan] * len(all_dates),
                "application_submit": [np.nan] * len(all_dates),
            }
        )

    if granularity == GRANULARITY_WEEKLY:
        series_df, total_series_df = _build_weekly_channel_series(
            period_scope, tot_daily, display_start_date
        )
        return series_df, total_series_df, period_avg

    if granularity == GRANULARITY_DAILY:
        series_df, total_series_df = _build_daily_channel_series(
            period_scope, tot_daily, gap_set, display_start_date
        )
        return series_df, total_series_df, period_avg

    series_df, total_series_df = _build_rolling_7d_channel_series(
        work, valid_ga4, tot_daily, all_dates, display_start_date
    )
    return series_df, total_series_df, period_avg
