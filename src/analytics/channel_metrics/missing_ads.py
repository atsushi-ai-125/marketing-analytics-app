"""募集回・選択期間における広告データ欠損日（全欠損・未登録・媒体中抜け）の検知ロジック。"""

from __future__ import annotations

from typing import Iterable

import pandas as pd

from src.analytics.channel_metrics.models import (
    MissingAdContext,
    _filter_by_course_term,
    _get_other_term_ranges_for_lp,
)
from src.analytics.constants import PAID_CHANNELS, PLATFORM_TO_CHANNEL


def _detect_missing_when_no_term_ads(win_ga4: pd.DataFrame) -> MissingAdContext:
    """募集回全体で広告行が 0 件の場合に、GA4 有料流入がある日のみ欠損として検知する。"""
    missing_by_channel: dict[str, list[str]] = {ch: [] for ch in PAID_CHANNELS}
    all_paid_ga4_dates: set[str] = set()
    if not win_ga4.empty:
        for ch in PAID_CHANNELS:
            ch_paid_dates = sorted(
                set(
                    win_ga4.loc[
                        (win_ga4["channel_group"] == ch) & (win_ga4["sessions"] > 0),
                        "date",
                    ]
                )
            )
            missing_by_channel[ch] = ch_paid_dates
            all_paid_ga4_dates.update(ch_paid_dates)
    return MissingAdContext(
        full_missing_dates=sorted(all_paid_ga4_dates),
        missing_by_channel=missing_by_channel,
        missing_by_platform={},
    )


def _collect_platform_mid_gaps(
    term_ads_all: pd.DataFrame,
    win_ads: pd.DataFrame,
    active_dates: set[str],
    ad_dates: set[str],
    full_missing_set: set[str],
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """稼働実績がある媒体ごとに中抜け日（最初〜最後の出稿日の間の欠落）を検知する。"""
    missing_by_platform: dict[str, list[str]] = {}
    channel_missing_sets: dict[str, set[str]] = {ch: set() for ch in PAID_CHANNELS}
    active_paid_channels = set(term_ads_all["channel_group"].dropna().unique())
    for ch in active_paid_channels:
        if ch in channel_missing_sets:
            channel_missing_sets[ch].update(full_missing_set)

    for plat, p_all in term_ads_all.groupby("platform"):
        plat_str = str(plat)
        all_p_dates = sorted(set(p_all["date"]))
        p_missing = set(full_missing_set)

        # 末尾の配信停止を誤検知しないため、first_d < d < last_d に限定する
        if len(all_p_dates) >= 2:
            first_d, last_d = all_p_dates[0], all_p_dates[-1]
            win_p_dates = (
                set(win_ads.loc[win_ads["platform"] == plat_str, "date"])
                if not win_ads.empty
                else set()
            )
            for d in active_dates & ad_dates:
                if first_d < d < last_d and d not in win_p_dates:
                    p_missing.add(d)

        missing_by_platform[plat_str] = sorted(p_missing)
        mapped_ch = PLATFORM_TO_CHANNEL.get(plat_str)
        if mapped_ch in channel_missing_sets:
            channel_missing_sets[mapped_ch].update(p_missing)

    missing_by_channel = {
        ch: sorted(channel_missing_sets[ch]) if ch in active_paid_channels else []
        for ch in PAID_CHANNELS
    }
    return missing_by_channel, missing_by_platform


def detect_term_missing_ad_days(
    term_row: pd.Series,
    ga4_full_df: pd.DataFrame,
    ads_full_df: pd.DataFrame,
    apps_full_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    reference_date: str,
    master_df: pd.DataFrame | None = None,
    extra_full_gap_dates: Iterable[str] | None = None,
) -> MissingAdContext:
    """選択期間と募集期間の重なり範囲内で、広告データ欠損日（全欠損・未登録・媒体中抜け）を検知する。"""
    term_id = str(term_row["term_id"])
    course_id = str(term_row["course_id"])
    landing_page = str(term_row["landing_page"])
    rec_start = str(term_row["recruitment_start"])
    rec_end = min(str(term_row["recruitment_end"]), reference_date)

    eff_start = max(start_date, rec_start)
    eff_end = min(end_date, rec_end)
    if eff_start > eff_end:
        return MissingAdContext(
            full_missing_dates=[],
            missing_by_channel={ch: [] for ch in PAID_CHANNELS},
            missing_by_platform={},
        )

    win_apps = (
        _filter_by_course_term(apps_full_df, course_id, term_id)
        if not apps_full_df.empty
        else pd.DataFrame()
    )
    if not win_apps.empty:
        win_apps = win_apps[
            (win_apps["date"] >= eff_start) & (win_apps["date"] <= eff_end)
        ]

    win_ga4 = (
        ga4_full_df[
            (ga4_full_df["landing_page"] == landing_page)
            & (ga4_full_df["date"] >= eff_start)
            & (ga4_full_df["date"] <= eff_end)
        ]
        if not ga4_full_df.empty
        else pd.DataFrame()
    )
    if not win_ga4.empty and master_df is not None and not master_df.empty:
        other_ranges = _get_other_term_ranges_for_lp(term_row, master_df)
        if other_ranges:
            other_mask = pd.Series(False, index=win_ga4.index)
            for o_start, o_end in other_ranges:
                other_mask |= (win_ga4["date"] >= o_start) & (win_ga4["date"] <= o_end)
            if other_mask.any():
                win_ga4 = win_ga4[~other_mask]

    term_ads_all = (
        _filter_by_course_term(ads_full_df, course_id, term_id).copy()
        if not ads_full_df.empty
        else pd.DataFrame()
    )
    if not term_ads_all.empty:
        term_ads_all = term_ads_all[
            (term_ads_all["date"] >= rec_start) & (term_ads_all["date"] <= rec_end)
        ]

    # 募集回全体で広告レコードが 0 行の場合:
    # GA4 に有料チャネル流入がある日のみ広告未登録（欠損）と検知し、広告未開始／無料講座は誤検知しない
    if term_ads_all.empty:
        return _detect_missing_when_no_term_ads(win_ga4)

    term_ads_all["channel_group"] = term_ads_all["platform"].map(PLATFORM_TO_CHANNEL)
    win_ads = term_ads_all[
        (term_ads_all["date"] >= eff_start) & (term_ads_all["date"] <= eff_end)
    ]

    active_dates = set(win_apps["date"]) if not win_apps.empty else set()
    if not win_ga4.empty:
        active_dates.update(set(win_ga4["date"]))
    # 募集回全体に実績・広告が存在し、選択範囲内に全ソース欠落日（未着日）が含まれる場合は
    # 広告費も 0 円ではなく欠損として扱うため、全広告媒体欠損日に含める
    if extra_full_gap_dates:
        active_dates.update(
            d for d in extra_full_gap_dates if eff_start <= d <= eff_end
        )

    ad_dates = set(win_ads["date"]) if not win_ads.empty else set()
    full_missing = sorted(active_dates - ad_dates)
    full_missing_set = set(full_missing)

    missing_by_channel, missing_by_platform = _collect_platform_mid_gaps(
        term_ads_all=term_ads_all,
        win_ads=win_ads,
        active_dates=active_dates,
        ad_dates=ad_dates,
        full_missing_set=full_missing_set,
    )

    return MissingAdContext(
        full_missing_dates=full_missing,
        missing_by_channel=missing_by_channel,
        missing_by_platform=missing_by_platform,
    )
