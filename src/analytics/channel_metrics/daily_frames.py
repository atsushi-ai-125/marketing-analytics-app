"""チャネル別日次・期間集計フレームおよび広告媒体別補助 CPA 集計ロジック。"""

from __future__ import annotations

import pandas as pd

from src.analytics.channel_metrics.models import MissingAdContext, safe_div
from src.analytics.constants import (
    LABEL_MISSING,
    LABEL_NOT_APPLICABLE,
    LABEL_NOT_CALCULABLE,
    NON_PAID_CHANNELS,
    PAID_CHANNELS,
    PLATFORM_TO_CHANNEL,
)

_ADS_CH_DAILY_COLS = [
    "date",
    "channel_group",
    "cost_jpy",
    "platform_conversions",
    "ad_clicks",
    "ad_impressions",
]

_GA4_DAILY_COLS = [
    "date",
    "channel_group",
    "sessions",
    "total_users",
    "engaged_sessions",
    "form_start",
    "application_submit",
]

_CHANNEL_SUMMARY_COLS = [
    "channel_group",
    "is_paid",
    "has_ga4_data",
    "sessions",
    "form_start",
    "application_submit",
    "form_start_rate",
    "submit_completion_rate",
    "channel_cvr",
    "cost_jpy",
    "cpa_denominator_ga4_submit",
    "cpa_ga4",
    "cpa_status",
    "excluded_missing_days",
    "excluded_ga4_missing_days",
]


def _aggregate_ads_by_channel_daily(
    ads_win: pd.DataFrame,
    selected_channels: list[str] | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """選択チャネルで絞り込んだ広告データとチャネル日次集計を返す。"""
    if ads_win.empty:
        return ads_win.copy(), pd.DataFrame(columns=_ADS_CH_DAILY_COLS)

    ads_work = ads_win.copy()
    ads_work["channel_group"] = ads_work["platform"].map(PLATFORM_TO_CHANNEL)
    if selected_channels is not None:
        ads_win_sel = ads_work[ads_work["channel_group"].isin(selected_channels)].copy()
    else:
        ads_win_sel = ads_work.copy()

    if ads_win_sel.empty:
        return ads_win_sel, pd.DataFrame(columns=_ADS_CH_DAILY_COLS)

    ads_ch_daily = (
        ads_win_sel.dropna(subset=["channel_group"])
        .groupby(["date", "channel_group"], as_index=False)
        .agg(
            cost_jpy=("cost_jpy", "sum"),
            platform_conversions=("platform_conversions", "sum"),
            ad_clicks=("clicks", "sum"),
            ad_impressions=("impressions", "sum"),
        )
    )
    return ads_win_sel, ads_ch_daily


def _build_channel_daily_frame(
    ga4_win_all: pd.DataFrame,
    ads_win: pd.DataFrame,
    selected_channels: list[str] | None,
    missing_ads: MissingAdContext,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """指定ウィンドウのチャネル別日次フレームと選択済み広告フレームを構築する（共通ロジック）。"""
    if selected_channels is not None:
        ga4_sel = ga4_win_all[ga4_win_all["channel_group"].isin(selected_channels)].copy()
    else:
        ga4_sel = ga4_win_all.copy()

    ads_win_sel, ads_ch_daily = _aggregate_ads_by_channel_daily(ads_win, selected_channels)

    if not ga4_sel.empty or not ads_ch_daily.empty:
        left_df = ga4_sel[_GA4_DAILY_COLS] if not ga4_sel.empty else pd.DataFrame(columns=_GA4_DAILY_COLS)
        right_df = (
            ads_ch_daily[["date", "channel_group", "cost_jpy"]]
            if not ads_ch_daily.empty
            else pd.DataFrame(columns=["date", "channel_group", "cost_jpy"])
        )
        ch_daily = (
            pd.merge(left_df, right_df, on=["date", "channel_group"], how="outer")
            .sort_values(["date", "channel_group"])
            .reset_index(drop=True)
        )
    else:
        ch_daily = pd.DataFrame(columns=_GA4_DAILY_COLS + ["cost_jpy"])

    form_rates: list[float | None] = []
    comp_rates: list[float | None] = []
    ch_cvrs: list[float | None] = []
    cpa_vals: list[float | None] = []
    cpa_statuses: list[str] = []
    is_ad_missing_list: list[bool] = []
    is_ga4_missing_list: list[bool] = []

    all_ga4_dates_in_win = set(ga4_win_all["date"]) if not ga4_win_all.empty else set()
    missing_sets_by_ch = {
        ch: set(missing_ads.missing_by_channel.get(ch, [])) for ch in PAID_CHANNELS
    }

    for r in ch_daily.itertuples(index=False):
        ch = str(r.channel_group)
        d = str(r.date)
        ga4_row_missing = pd.isna(r.sessions)
        # 当日の GA4 全欠損、または「広告実績がある有料チャネルの GA4 行自体が欠落」している場合は GA4 欠損扱い
        # ※ GA4 行が存在し application_submit == 0 の日（記録上の 0 件）は ga4_row_missing=False で明確に区別する
        ga4_day_missing = ga4_row_missing and (d not in all_ga4_dates_in_win)
        ga4_paid_row_missing = (
            (ch in PAID_CHANNELS) and ga4_row_missing and (not pd.isna(r.cost_jpy))
        )
        is_ga4_miss = ga4_day_missing or ga4_paid_row_missing
        is_ga4_missing_list.append(is_ga4_miss)

        if ga4_row_missing:
            form_rates.append(None)
            comp_rates.append(None)
            ch_cvrs.append(None)
        else:
            form_rates.append(safe_div(r.form_start, r.sessions))
            comp_rates.append(safe_div(r.application_submit, r.form_start))
            ch_cvrs.append(safe_div(r.application_submit, r.sessions))

        if ch in NON_PAID_CHANNELS or ch not in PAID_CHANNELS:
            cpa_vals.append(None)
            cpa_statuses.append(LABEL_NOT_APPLICABLE)
            is_ad_missing_list.append(False)
        elif d in missing_sets_by_ch.get(ch, set()):
            cpa_vals.append(None)
            cpa_statuses.append(LABEL_MISSING)
            is_ad_missing_list.append(True)
        elif is_ga4_miss:
            # 広告費はあるが当日の GA4（または当該有料チャネルの GA4 行）が欠損 → CPA は欠損扱い（両側除外対象）
            cpa_vals.append(None)
            cpa_statuses.append(LABEL_MISSING)
            is_ad_missing_list.append(False)
        elif pd.isna(r.cost_jpy):
            cpa_vals.append(None)
            cpa_statuses.append(LABEL_NOT_APPLICABLE)
            is_ad_missing_list.append(False)
        else:
            cpa = safe_div(float(r.cost_jpy), r.application_submit)
            cpa_vals.append(cpa)
            cpa_statuses.append("算出済" if cpa is not None else LABEL_NOT_CALCULABLE)
            is_ad_missing_list.append(False)

    ch_daily["form_start_rate"] = form_rates
    ch_daily["submit_completion_rate"] = comp_rates
    ch_daily["channel_cvr"] = ch_cvrs
    ch_daily["cpa_ga4"] = cpa_vals
    ch_daily["cpa_status"] = cpa_statuses
    ch_daily["is_ad_missing"] = is_ad_missing_list
    ch_daily["is_ga4_missing"] = is_ga4_missing_list
    return ch_daily, ads_win_sel


def _build_channel_summary_df(
    ch_daily: pd.DataFrame,
    missing_ads: MissingAdContext,
) -> pd.DataFrame:
    """チャネル別期間集計を構築する（必ず期間合計同士で算出、欠損日は CPA 分子・分母の両方から除外）。"""
    summary_rows: list[dict[str, object]] = []
    if not ch_daily.empty:
        for ch, grp in ch_daily.groupby("channel_group", sort=True):
            ch_str = str(ch)
            ga4_present = grp[grp["sessions"].notna()]
            has_ch_ga4 = not ga4_present.empty
            s_sessions = int(ga4_present["sessions"].sum()) if has_ch_ga4 else 0
            s_form = int(ga4_present["form_start"].sum()) if has_ch_ga4 else 0
            s_submit = int(ga4_present["application_submit"].sum()) if has_ch_ga4 else 0

            if ch_str in PAID_CHANNELS:
                ad_missing_dates = set(missing_ads.missing_by_channel.get(ch_str, []))
                ga4_missing_dates = set(grp.loc[grp["is_ga4_missing"], "date"])
                excluded_dates = ad_missing_dates | ga4_missing_dates

                valid_cpa_rows = grp[
                    (~grp["is_ad_missing"]) & (~grp["is_ga4_missing"]) & (grp["cost_jpy"].notna())
                ]
                ad_cost_sum = (
                    int(valid_cpa_rows["cost_jpy"].sum()) if not valid_cpa_rows.empty else None
                )
                valid_ga4_submit: int | None = (
                    int(valid_cpa_rows["application_submit"].fillna(0).sum())
                    if not valid_cpa_rows.empty
                    else 0
                )
                cpa_period = (
                    safe_div(ad_cost_sum, valid_ga4_submit) if ad_cost_sum is not None else None
                )
                if ad_cost_sum is None:
                    status_str = LABEL_NOT_APPLICABLE if not excluded_dates else LABEL_MISSING
                elif cpa_period is None:
                    status_str = LABEL_NOT_CALCULABLE
                else:
                    status_str = "算出済"
                excluded_cnt = len(excluded_dates)
                excluded_ga4_cnt = len(ga4_missing_dates)
            else:
                ad_cost_sum = None
                valid_ga4_submit = None
                cpa_period = None
                status_str = LABEL_NOT_APPLICABLE
                excluded_cnt = 0
                excluded_ga4_cnt = 0

            summary_rows.append(
                {
                    "channel_group": ch_str,
                    "is_paid": ch_str in PAID_CHANNELS,
                    "has_ga4_data": has_ch_ga4,
                    "sessions": s_sessions,
                    "form_start": s_form,
                    "application_submit": s_submit,
                    "form_start_rate": safe_div(s_form, s_sessions),
                    "submit_completion_rate": safe_div(s_submit, s_form),
                    "channel_cvr": safe_div(s_submit, s_sessions),
                    "cost_jpy": ad_cost_sum,
                    "cpa_denominator_ga4_submit": valid_ga4_submit,
                    "cpa_ga4": cpa_period,
                    "cpa_status": status_str,
                    "excluded_missing_days": excluded_cnt,
                    "excluded_ga4_missing_days": excluded_ga4_cnt,
                }
            )

    if not summary_rows:
        return pd.DataFrame(columns=_CHANNEL_SUMMARY_COLS)
    return (
        pd.DataFrame(summary_rows)
        .sort_values("sessions", ascending=False)
        .reset_index(drop=True)
    )


def _append_platform_missing_rows(
    daily: pd.DataFrame,
    missing_by_platform: dict[str, list[str]],
    fallback_missing_dates: list[str],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """媒体ごとの欠損日（全欠損＋中抜け）を欠損マーク行として追加し、媒体別除外日数を返す。"""
    platforms = sorted(daily["platform"].unique())
    missing_rows: list[dict[str, object]] = []
    plat_missing_counts: dict[str, int] = {}
    for p in platforms:
        p_dates = missing_by_platform.get(p, fallback_missing_dates)
        existing_p_dates = set(daily.loc[daily["platform"] == p, "date"])
        effective_missing = sorted(d for d in p_dates if d not in existing_p_dates)
        plat_missing_counts[p] = len(effective_missing)
        for d in effective_missing:
            missing_rows.append(
                {
                    "date": d,
                    "platform": p,
                    "impressions": float("nan"),
                    "clicks": float("nan"),
                    "cost_jpy": float("nan"),
                    "platform_conversions": float("nan"),
                    "ctr": float("nan"),
                    "cpc": float("nan"),
                    "cpa_platform": float("nan"),
                    "cpa_status": LABEL_MISSING,
                    "is_ad_missing": True,
                }
            )

    if not missing_rows:
        return daily, plat_missing_counts

    numeric_cols = [
        "impressions",
        "clicks",
        "cost_jpy",
        "platform_conversions",
        "ctr",
        "cpc",
        "cpa_platform",
    ]
    for col in numeric_cols:
        daily[col] = pd.to_numeric(daily[col], errors="coerce").astype("float64")
    missing_df = pd.DataFrame(missing_rows)
    merged_daily = (
        pd.concat([daily, missing_df], ignore_index=True)
        .sort_values(["date", "platform"])
        .reset_index(drop=True)
    )
    return merged_daily, plat_missing_counts


def _compute_platform_cpa(
    ads_win: pd.DataFrame,
    missing_by_platform: dict[str, list[str]],
    fallback_missing_dates: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """補助指標：広告媒体別（Google / Meta / X）の媒体申告 CV ベース CPA を算出する。"""
    if ads_win.empty:
        empty_daily = pd.DataFrame(
            columns=[
                "date",
                "platform",
                "impressions",
                "clicks",
                "cost_jpy",
                "platform_conversions",
                "ctr",
                "cpc",
                "cpa_platform",
                "cpa_status",
                "is_ad_missing",
            ]
        )
        empty_summary = pd.DataFrame(
            columns=[
                "platform",
                "mapped_channel",
                "recorded_days",
                "impressions",
                "clicks",
                "cost_jpy",
                "platform_conversions",
                "ctr",
                "cpc",
                "cpa_platform",
                "cpa_status",
                "excluded_missing_days",
            ]
        )
        return empty_daily, empty_summary

    daily = (
        ads_win.groupby(["date", "platform"], as_index=False)
        .agg(
            impressions=("impressions", "sum"),
            clicks=("clicks", "sum"),
            cost_jpy=("cost_jpy", "sum"),
            platform_conversions=("platform_conversions", "sum"),
        )
        .sort_values(["date", "platform"])
        .reset_index(drop=True)
    )
    daily["ctr"] = [safe_div(c, i) for c, i in zip(daily["clicks"], daily["impressions"])]
    daily["cpc"] = [safe_div(cost, c) for cost, c in zip(daily["cost_jpy"], daily["clicks"])]
    daily["cpa_platform"] = [
        safe_div(cost, cv) for cost, cv in zip(daily["cost_jpy"], daily["platform_conversions"])
    ]
    daily["cpa_status"] = [
        "算出済" if pd.notna(v) else LABEL_NOT_CALCULABLE for v in daily["cpa_platform"]
    ]
    daily["is_ad_missing"] = False

    daily, plat_missing_counts = _append_platform_missing_rows(
        daily=daily,
        missing_by_platform=missing_by_platform,
        fallback_missing_dates=fallback_missing_dates,
    )

    summary = (
        ads_win.groupby("platform", as_index=False)
        .agg(
            recorded_days=("date", "nunique"),
            impressions=("impressions", "sum"),
            clicks=("clicks", "sum"),
            cost_jpy=("cost_jpy", "sum"),
            platform_conversions=("platform_conversions", "sum"),
        )
        .sort_values("cost_jpy", ascending=False)
        .reset_index(drop=True)
    )
    summary["mapped_channel"] = summary["platform"].map(PLATFORM_TO_CHANNEL).fillna("未分類")
    summary["ctr"] = [safe_div(c, i) for c, i in zip(summary["clicks"], summary["impressions"])]
    summary["cpc"] = [safe_div(cost, c) for cost, c in zip(summary["cost_jpy"], summary["clicks"])]
    summary["cpa_platform"] = [
        safe_div(cost, cv) for cost, cv in zip(summary["cost_jpy"], summary["platform_conversions"])
    ]
    summary["cpa_status"] = [
        "算出済" if pd.notna(v) else LABEL_NOT_CALCULABLE for v in summary["cpa_platform"]
    ]
    summary["excluded_missing_days"] = summary["platform"].map(
        lambda p: plat_missing_counts.get(str(p), 0)
    )

    return daily, summary
