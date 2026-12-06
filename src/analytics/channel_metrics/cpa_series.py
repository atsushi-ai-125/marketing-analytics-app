"""主指標 CPA（有料チャネル別）および補助指標 CPA（媒体別）の粒度別時系列集計。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.analytics.channel_metrics.channel_series import (
    _rolling_7d_ratio,
    _week_start_series,
)
from src.analytics.channel_metrics.models import safe_div
from src.analytics.constants import (
    GRANULARITY_DAILY,
    GRANULARITY_ROLLING_7D,
    GRANULARITY_WEEKLY,
)


def _merge_cpa_group_with_gaps(
    grp: pd.DataFrame,
    group_col: str,
    group_val: str,
    value_col: str,
    flag_cols: list[str],
    gap_dates: set[str],
) -> pd.DataFrame:
    """欠損日（gap_dates）を暦日軸に結合し、NaN 行の欠損フラグを True で埋める。"""
    dates = sorted(set(grp["date"].unique()) | gap_dates)
    merged = pd.merge(
        pd.DataFrame({"date": dates}),
        grp[["date", value_col, *flag_cols]],
        on="date",
        how="left",
    )
    merged[group_col] = group_val
    for col in flag_cols:
        merged[col] = [True if pd.isna(v) else bool(v) for v in merged[col]]
    return merged[["date", group_col, value_col, *flag_cols]]


def build_paid_cpa_series_by_granularity(
    paid_cpa_daily_df: pd.DataFrame,
    granularity: str = GRANULARITY_ROLLING_7D,
    display_start_date: str | None = None,
    gap_dates: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, float | None], float | None]:
    """主指標 CPA（Paid Search / Paid Social）を指定粒度で算出する（欠損日両側除外・欠損日空白保持）。"""
    empty_df = pd.DataFrame(
        columns=["date", "channel_group", "cpa_ga4", "is_ad_missing", "is_ga4_missing"]
    )
    if paid_cpa_daily_df.empty:
        return empty_df, {}, None

    work = paid_cpa_daily_df.sort_values(["channel_group", "date"]).copy()
    period_scope = work[work["date"] >= display_start_date] if display_start_date else work
    valid_period_mask = (
        (~period_scope["is_ad_missing"])
        & (~period_scope["is_ga4_missing"])
        & period_scope["cost_jpy"].notna()
    )

    period_avg_by_channel: dict[str, float | None] = {}
    for ch, grp in period_scope.groupby("channel_group", sort=True):
        v = grp[(~grp["is_ad_missing"]) & (~grp["is_ga4_missing"]) & grp["cost_jpy"].notna()]
        period_avg_by_channel[str(ch)] = (
            safe_div(
                float(v["cost_jpy"].sum()),
                float(v["application_submit"].fillna(0).sum()),
            )
            if not v.empty
            else None
        )
    valid_all = period_scope[valid_period_mask]
    period_avg_all = (
        safe_div(
            float(valid_all["cost_jpy"].sum()),
            float(valid_all["application_submit"].fillna(0).sum()),
        )
        if not valid_all.empty
        else None
    )

    gap_set = set(gap_dates or [])
    flag_cols = ["is_ad_missing", "is_ga4_missing"]

    if granularity == GRANULARITY_DAILY:
        disp_gaps = {d for d in gap_set if not display_start_date or d >= display_start_date}
        parts_d = [
            _merge_cpa_group_with_gaps(grp, "channel_group", str(ch), "cpa_ga4", flag_cols, disp_gaps)
            for ch, grp in period_scope.groupby("channel_group", sort=True)
        ]
        out = (
            pd.concat(parts_d, ignore_index=True)
            .sort_values(["date", "channel_group"])
            .reset_index(drop=True)
            if parts_d
            else empty_df
        )
        return out, period_avg_by_channel, period_avg_all

    if granularity == GRANULARITY_WEEKLY:
        wk_work = period_scope.copy()
        wk_work["week_start"] = _week_start_series(wk_work["date"])
        rows: list[dict[str, object]] = []
        for (wk, ch), grp in wk_work.groupby(["week_start", "channel_group"], sort=True):
            v = grp[(~grp["is_ad_missing"]) & (~grp["is_ga4_missing"]) & grp["cost_jpy"].notna()]
            has_missing = bool(grp["is_ad_missing"].any() or grp["is_ga4_missing"].any())
            cpa_val = (
                safe_div(float(v["cost_jpy"].sum()), float(v["application_submit"].fillna(0).sum()))
                if not v.empty
                else None
            )
            rows.append(
                {
                    "date": str(wk),
                    "channel_group": str(ch),
                    "cpa_ga4": cpa_val if cpa_val is not None else np.nan,
                    "is_ad_missing": bool(grp["is_ad_missing"].any()),
                    "is_ga4_missing": bool(grp["is_ga4_missing"].any()) and has_missing,
                }
            )
        return (pd.DataFrame(rows) if rows else empty_df), period_avg_by_channel, period_avg_all

    # GRANULARITY_ROLLING_7D: 欠損日は分子・分母の両方から完全除外し、当日欠損・gap_dates は NaN（空白保持）
    parts: list[pd.DataFrame] = []
    for ch, grp in work.groupby("channel_group", sort=False):
        g = grp.copy()
        v_mask = (~g["is_ad_missing"]) & (~g["is_ga4_missing"]) & g["cost_jpy"].notna()
        v_cost = pd.to_numeric(g["cost_jpy"], errors="coerce").where(v_mask, np.nan)
        v_sub = pd.to_numeric(g["application_submit"], errors="coerce").fillna(0.0).where(v_mask, np.nan)
        g["cpa_ga4"] = _rolling_7d_ratio(g["date"], v_cost, v_sub, v_mask)
        parts.append(
            _merge_cpa_group_with_gaps(g, "channel_group", str(ch), "cpa_ga4", flag_cols, gap_set)
        )
    out = (
        pd.concat(parts, ignore_index=True)
        .sort_values(["date", "channel_group"])
        .reset_index(drop=True)
        if parts
        else empty_df
    )
    if display_start_date:
        out = out[out["date"] >= display_start_date].reset_index(drop=True)
    return out, period_avg_by_channel, period_avg_all


def build_platform_cpa_series_by_granularity(
    platform_daily_df: pd.DataFrame,
    granularity: str = GRANULARITY_ROLLING_7D,
    display_start_date: str | None = None,
    gap_dates: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, float | None], float | None]:
    """補助指標 CPA（Google / Meta / X）を指定粒度で算出する（欠損日両側除外・欠損日空白保持）。"""
    empty_df = pd.DataFrame(columns=["date", "platform", "cpa_platform", "is_ad_missing"])
    if platform_daily_df.empty:
        return empty_df, {}, None

    work = platform_daily_df.sort_values(["platform", "date"]).copy()
    period_scope = work[work["date"] >= display_start_date] if display_start_date else work
    valid_period_mask = (~period_scope["is_ad_missing"]) & period_scope["cost_jpy"].notna()

    period_avg_by_platform: dict[str, float | None] = {}
    for p, grp in period_scope.groupby("platform", sort=True):
        v = grp[(~grp["is_ad_missing"]) & grp["cost_jpy"].notna()]
        period_avg_by_platform[str(p)] = (
            safe_div(float(v["cost_jpy"].sum()), float(v["platform_conversions"].sum()))
            if not v.empty
            else None
        )
    valid_all = period_scope[valid_period_mask]
    period_avg_all = (
        safe_div(
            float(valid_all["cost_jpy"].sum()),
            float(valid_all["platform_conversions"].sum()),
        )
        if not valid_all.empty
        else None
    )

    gap_set = set(gap_dates or [])
    flag_cols = ["is_ad_missing"]

    if granularity == GRANULARITY_DAILY:
        disp_gaps = {d for d in gap_set if not display_start_date or d >= display_start_date}
        parts_d = [
            _merge_cpa_group_with_gaps(grp, "platform", str(p), "cpa_platform", flag_cols, disp_gaps)
            for p, grp in period_scope.groupby("platform", sort=True)
        ]
        out = (
            pd.concat(parts_d, ignore_index=True)
            .sort_values(["date", "platform"])
            .reset_index(drop=True)
            if parts_d
            else empty_df
        )
        return out, period_avg_by_platform, period_avg_all

    if granularity == GRANULARITY_WEEKLY:
        wk_work = period_scope.copy()
        wk_work["week_start"] = _week_start_series(wk_work["date"])
        rows: list[dict[str, object]] = []
        for (wk, p), grp in wk_work.groupby(["week_start", "platform"], sort=True):
            v = grp[(~grp["is_ad_missing"]) & grp["cost_jpy"].notna()]
            cpa_val = (
                safe_div(float(v["cost_jpy"].sum()), float(v["platform_conversions"].sum()))
                if not v.empty
                else None
            )
            rows.append(
                {
                    "date": str(wk),
                    "platform": str(p),
                    "cpa_platform": cpa_val if cpa_val is not None else np.nan,
                    "is_ad_missing": bool(grp["is_ad_missing"].any()),
                }
            )
        return (pd.DataFrame(rows) if rows else empty_df), period_avg_by_platform, period_avg_all

    # GRANULARITY_ROLLING_7D
    parts: list[pd.DataFrame] = []
    for p, grp in work.groupby("platform", sort=False):
        g = grp.copy()
        v_mask = (~g["is_ad_missing"]) & g["cost_jpy"].notna()
        v_cost = pd.to_numeric(g["cost_jpy"], errors="coerce").where(v_mask, np.nan)
        v_cv = pd.to_numeric(g["platform_conversions"], errors="coerce").where(v_mask, np.nan)
        g["cpa_platform"] = _rolling_7d_ratio(g["date"], v_cost, v_cv, v_mask)
        parts.append(
            _merge_cpa_group_with_gaps(g, "platform", str(p), "cpa_platform", flag_cols, gap_set)
        )
    out = (
        pd.concat(parts, ignore_index=True)
        .sort_values(["date", "platform"])
        .reset_index(drop=True)
        if parts
        else empty_df
    )
    if display_start_date:
        out = out[out["date"] >= display_start_date].reset_index(drop=True)
    return out, period_avg_by_platform, period_avg_all
