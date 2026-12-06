"""流入チャネル別 CVR（2系統分離）・CPA（主／補助分離）・欠損日両側除外集計ロジック（M-2）。

docs/metrics_and_policy.md の合意仕様を厳密実装:
- 全体サマリー CVR = 申込システム実数 ÷ GA4合計セッション【実測×GA4複合】（共通日ベースで照合）
- チャネル別 CVR = GA4 3段階（フォーム遷移率・申込完了率・チャネル全体CVR）【GA4計測値】
- 主指標 CPA（Paid Search / Paid Social）= 広告費 ÷ GA4本申込数【実測広告費÷GA4計測】
  - 非広告チャネルは対象外（—）
  - 広告欠損日（全媒体欠損・広告未登録・媒体中抜け）および GA4 欠損日は日次「欠損（—）」、
    期間 CPA は分子・分母の両方から除外
  - 分母 0 の日は日次「算出不可（—）」、期間集計は必ず合計同士で除算
- 補助指標 CPA（Google広告 / Meta広告 / X広告）= 広告費 ÷ platform_conversions【実測広告費÷媒体計測】
- GA4 計測率（GA4本申込 ÷ 実申込数）は日次100%超の誤読防止のため期間累計および週次（共通日ベース）で算出
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Iterable

import numpy as np
import pandas as pd

from src.analytics.constants import (
    GRANULARITY_DAILY,
    GRANULARITY_ROLLING_7D,
    GRANULARITY_WEEKLY,
    LABEL_MISSING,
    LABEL_NOT_APPLICABLE,
    LABEL_NOT_CALCULABLE,
    NON_PAID_CHANNELS,
    PAID_CHANNELS,
    PLATFORM_TO_CHANNEL,
)


def safe_div(numerator: float | int | None, denominator: float | int | None) -> float | None:
    """分母 0 または欠損時に None を返す安全除算。"""
    if numerator is None or denominator is None:
        return None
    if pd.isna(numerator) or pd.isna(denominator) or float(denominator) == 0.0:
        return None
    return float(numerator) / float(denominator)


def _filter_by_course_term(df: pd.DataFrame, course_id: str, term_id: str) -> pd.DataFrame:
    """(course_id, term_id) の組で厳密に絞り込む（course_id 不一致の混入を防止）。"""
    if df.empty:
        return df
    mask = df["term_id"] == term_id
    if "course_id" in df.columns:
        mask = mask & (df["course_id"] == course_id)
    return df[mask]


@dataclass
class MissingAdContext:
    """選択期間・募集回における広告データ欠損日情報。"""

    full_missing_dates: list[str] = field(default_factory=list)
    missing_by_channel: dict[str, list[str]] = field(default_factory=dict)
    missing_by_platform: dict[str, list[str]] = field(default_factory=dict)

    @property
    def all_affected_dates(self) -> list[str]:
        dates = set(self.full_missing_dates)
        for ch_dates in self.missing_by_channel.values():
            dates.update(ch_dates)
        for p_dates in self.missing_by_platform.values():
            dates.update(p_dates)
        return sorted(dates)

    def affected_dates_for_channels(self, selected_channels: list[str] | None) -> list[str]:
        """選択中のチャネルに関係する広告欠損日だけを返す。"""
        if selected_channels is None:
            return self.all_affected_dates
        sel_paid = [ch for ch in selected_channels if ch in PAID_CHANNELS]
        if not sel_paid:
            return []
        dates: set[str] = set()
        for ch in sel_paid:
            dates.update(self.missing_by_channel.get(ch, []))
        return sorted(dates)


@dataclass
class TermOverallSummary:
    """セクション A：講座全体サマリー（実測ベース）。"""

    term_id: str
    course_name: str
    start_date: str
    end_date: str
    actual_applications: int | None
    total_sessions: int
    total_ga4_form_start: int
    total_ga4_submit: int
    overall_actual_cvr: float | None
    total_ad_cost_jpy: int | None
    ga4_measurement_rate: float | None
    weekly_measurement_df: pd.DataFrame
    includes_out_of_period: bool
    ad_cost_missing_days: int = 0
    common_days: int = 0
    date_mismatch_days: int = 0
    excluded_other_term_ga4_days: int = 0
    overall_actual_per_form_start_rate: float | None = None
    common_ga4_submit_completion_rate: float | None = None
    has_ga4_data: bool = True
    has_apps_data: bool = True
    ga4_active_days: int = 0
    full_data_gap_dates: tuple[str, ...] = ()


@dataclass
class DashboardAnalysisResult:
    """画面 2（M-2）表示に必要な全集計結果のコンテナ。"""

    overall: TermOverallSummary
    missing_ads: MissingAdContext
    channel_daily_df: pd.DataFrame
    channel_summary_df: pd.DataFrame
    paid_cpa_daily_df: pd.DataFrame
    paid_cpa_summary_df: pd.DataFrame
    platform_daily_df: pd.DataFrame
    platform_summary_df: pd.DataFrame
    rolling_channel_daily_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    rolling_paid_cpa_daily_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    rolling_platform_daily_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    calendar_gap_dates: list[str] = field(default_factory=list)
    has_partial_rolling_head: bool = False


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

    # 稼働実績がある媒体ごとに「中抜け日」（最初〜最後の出稿日の間で途中の日だけ欠落）を検知
    # ※末尾の配信停止を誤検知しないため、first_d < d < last_d に限定する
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

        if len(all_p_dates) >= 2:
            first_d, last_d = all_p_dates[0], all_p_dates[-1]
            win_p_dates = (
                set(win_ads.loc[win_ads["platform"] == plat_str, "date"])
                if not win_ads.empty
                else set()
            )
            for d in (active_dates & ad_dates):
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

    return MissingAdContext(
        full_missing_dates=full_missing,
        missing_by_channel=missing_by_channel,
        missing_by_platform=missing_by_platform,
    )


def _compute_weekly_measurement(
    ga4_window_all_ch: pd.DataFrame,
    apps_window: pd.DataFrame,
) -> pd.DataFrame:
    """両データが存在する共通日のみで週次計測率（GA4本申込 ÷ 実申込数）および実申込/フォーム遷移率を算出する（0 補完しない）。"""
    empty_cols = [
        "week_start",
        "common_days",
        "mismatch_days",
        "actual_applications",
        "ga4_submit",
        "form_start",
        "measurement_rate",
        "ga4_submit_completion_rate",
        "actual_per_form_start_rate",
    ]
    if apps_window.empty and ga4_window_all_ch.empty:
        return pd.DataFrame(columns=empty_cols)

    app_daily = (
        apps_window.groupby("date", as_index=False)["applications"].sum()
        if not apps_window.empty
        else pd.DataFrame(columns=["date", "applications"])
    )
    ga4_daily = (
        ga4_window_all_ch.groupby("date", as_index=False).agg(
            application_submit=("application_submit", "sum"),
            form_start=("form_start", "sum"),
        )
        if not ga4_window_all_ch.empty
        else pd.DataFrame(columns=["date", "application_submit", "form_start"])
    )
    merged = pd.merge(app_daily, ga4_daily, on="date", how="outer")
    merged["both_present"] = merged["applications"].notna() & merged["application_submit"].notna()
    merged["dt"] = pd.to_datetime(merged["date"])
    merged["week_start"] = (
        merged["dt"] - pd.to_timedelta(merged["dt"].dt.weekday, unit="D")
    ).dt.strftime("%Y-%m-%d")

    rows: list[dict[str, object]] = []
    for wk_start, grp in merged.groupby("week_start", sort=True):
        common = grp[grp["both_present"]]
        common_days = int(len(common))
        mismatch_days = int(len(grp) - common_days)
        if common_days > 0:
            act_sum: int | None = int(common["applications"].sum())
            ga4_sum: int | None = int(common["application_submit"].sum())
            form_sum: int | None = int(common["form_start"].sum())
            rate = safe_div(ga4_sum, act_sum)
            ga4_comp_rate = safe_div(ga4_sum, form_sum)
            act_per_form_rate = safe_div(act_sum, form_sum)
        else:
            act_sum = None
            ga4_sum = None
            form_sum = None
            rate = None
            ga4_comp_rate = None
            act_per_form_rate = None
        rows.append(
            {
                "week_start": str(wk_start),
                "common_days": common_days,
                "mismatch_days": mismatch_days,
                "actual_applications": act_sum,
                "ga4_submit": ga4_sum,
                "form_start": form_sum,
                "measurement_rate": rate,
                "ga4_submit_completion_rate": ga4_comp_rate,
                "actual_per_form_start_rate": act_per_form_rate,
            }
        )
    return pd.DataFrame(rows, columns=empty_cols)


def _get_other_term_ranges_for_lp(
    term_row: pd.Series,
    master_df: pd.DataFrame | None,
) -> list[tuple[str, str]]:
    """同一 LP を共有する他募集回の募集期間リストを返す。"""
    if master_df is None or master_df.empty:
        return []
    term_id = str(term_row["term_id"])
    lp = str(term_row["landing_page"])
    others = master_df[
        (master_df["landing_page"] == lp) & (master_df["term_id"] != term_id)
    ]
    return [
        (str(r.recruitment_start), str(r.recruitment_end))
        for r in others.itertuples(index=False)
    ]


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

    if not ads_win.empty:
        ads_work = ads_win.copy()
        ads_work["channel_group"] = ads_work["platform"].map(PLATFORM_TO_CHANNEL)
        if selected_channels is not None:
            ads_win_sel = ads_work[ads_work["channel_group"].isin(selected_channels)].copy()
        else:
            ads_win_sel = ads_work.copy()

        if not ads_win_sel.empty:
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
        else:
            ads_ch_daily = pd.DataFrame(
                columns=[
                    "date",
                    "channel_group",
                    "cost_jpy",
                    "platform_conversions",
                    "ad_clicks",
                    "ad_impressions",
                ]
            )
    else:
        ads_win_sel = ads_win.copy()
        ads_ch_daily = pd.DataFrame(
            columns=[
                "date",
                "channel_group",
                "cost_jpy",
                "platform_conversions",
                "ad_clicks",
                "ad_impressions",
            ]
        )

    ga4_cols = [
        "date",
        "channel_group",
        "sessions",
        "total_users",
        "engaged_sessions",
        "form_start",
        "application_submit",
    ]
    if not ga4_sel.empty or not ads_ch_daily.empty:
        left_df = ga4_sel[ga4_cols] if not ga4_sel.empty else pd.DataFrame(columns=ga4_cols)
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
        ch_daily = pd.DataFrame(columns=ga4_cols + ["cost_jpy"])

    form_rates: list[float | None] = []
    comp_rates: list[float | None] = []
    ch_cvrs: list[float | None] = []
    cpa_vals: list[float | None] = []
    cpa_statuses: list[str] = []
    is_ad_missing_list: list[bool] = []
    is_ga4_missing_list: list[bool] = []

    all_ga4_dates_in_win = set(ga4_win_all["date"]) if not ga4_win_all.empty else set()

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
        else:
            missing_set = set(missing_ads.missing_by_channel.get(ch, []))
            if d in missing_set:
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
    course_name = str(term_row["course_name"])
    landing_page = str(term_row["landing_page"])
    rec_start = str(term_row["recruitment_start"])
    rec_end = str(term_row["recruitment_end"])

    includes_out_of_period = (start_date < rec_start) or (end_date > rec_end)

    # 全チャネル対象の期間絞り込み（セクション A：講座全体サマリー用）
    ga4_win_all = (
        ga4_full_df[
            (ga4_full_df["landing_page"] == landing_page)
            & (ga4_full_df["date"] >= start_date)
            & (ga4_full_df["date"] <= end_date)
        ].copy()
        if not ga4_full_df.empty
        else pd.DataFrame(
            columns=[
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
        )
    )

    # 同一 LP を使う別募集回の期間に属する GA4 行は、期間外表示時でも絶対に混ぜない
    # （ただし「到着していたが LP 重複で除外した日」は「全データ未着（欠落）」とは明確に区別する）
    excluded_other_term_ga4_days = 0
    excluded_overlap_ga4_dates: set[str] = set()
    if not ga4_win_all.empty and master_df is not None and not master_df.empty:
        other_ranges = _get_other_term_ranges_for_lp(term_row, master_df)
        if other_ranges:
            other_mask = pd.Series(False, index=ga4_win_all.index)
            for o_start, o_end in other_ranges:
                other_mask |= (ga4_win_all["date"] >= o_start) & (ga4_win_all["date"] <= o_end)
            if other_mask.any():
                excluded_overlap_ga4_dates = set(ga4_win_all.loc[other_mask, "date"].astype(str))
                excluded_other_term_ga4_days = len(excluded_overlap_ga4_dates)
                ga4_win_all = ga4_win_all[~other_mask].copy()

    apps_win = (
        _filter_by_course_term(apps_full_df, course_id, term_id).copy()
        if not apps_full_df.empty
        else pd.DataFrame(columns=["date", "course_id", "term_id", "applications"])
    )
    if not apps_win.empty:
        apps_win = apps_win[
            (apps_win["date"] >= start_date) & (apps_win["date"] <= end_date)
        ]

    ads_win = (
        _filter_by_course_term(ads_full_df, course_id, term_id).copy()
        if not ads_full_df.empty
        else pd.DataFrame(
            columns=[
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
        )
    )
    if not ads_win.empty:
        ads_win = ads_win[
            (ads_win["date"] >= start_date) & (ads_win["date"] <= end_date)
        ]

    # 募集回単位で期間内実績の有無を判定し、選択範囲を全ソース欠落日のみに絞っても欠損検知が消えないようにする
    overlaps_rec = max(start_date, rec_start) <= min(end_date, min(rec_end, reference_date))
    rec_bound_end = min(rec_end, reference_date)
    if term_has_in_period_data is None:
        has_any_in_rec = False
        if rec_start <= rec_bound_end:
            if not apps_full_df.empty:
                t_apps = _filter_by_course_term(apps_full_df, course_id, term_id)
                if not t_apps.empty and ((t_apps["date"] >= rec_start) & (t_apps["date"] <= rec_bound_end)).any():
                    has_any_in_rec = True
            if not has_any_in_rec and not ga4_full_df.empty:
                t_ga4 = ga4_full_df[
                    (ga4_full_df["landing_page"] == landing_page)
                    & (ga4_full_df["date"] >= rec_start)
                    & (ga4_full_df["date"] <= rec_bound_end)
                ]
                if not t_ga4.empty:
                    has_any_in_rec = True
            if not has_any_in_rec and not ads_full_df.empty:
                t_ads = _filter_by_course_term(ads_full_df, course_id, term_id)
                if not t_ads.empty and ((t_ads["date"] >= rec_start) & (t_ads["date"] <= rec_bound_end)).any():
                    has_any_in_rec = True
    else:
        has_any_in_rec = bool(term_has_in_period_data)

    ga4_dates = set(ga4_win_all["date"]) if not ga4_win_all.empty else set()
    app_dates = set(apps_win["date"]) if not apps_win.empty else set()
    ad_dates_in_win = set(ads_win["date"]) if not ads_win.empty else set()
    # 全ソース欠落（未着）の判定には重複除外前の GA4 到着日も含め、LP 重複による除外とデータ未着を区別する
    arrived_any_source_dates = app_dates | ga4_dates | ad_dates_in_win | excluded_overlap_ga4_dates

    full_data_gap_dates: list[str] = []
    if overlaps_rec and has_any_in_rec:
        rec_eff_start = max(start_date, rec_start)
        rec_eff_end = min(end_date, rec_bound_end)
        if rec_eff_start <= rec_eff_end:
            s_dt_gap = datetime.strptime(rec_eff_start, "%Y-%m-%d").date()
            e_dt_gap = datetime.strptime(rec_eff_end, "%Y-%m-%d").date()
            span_days = (e_dt_gap - s_dt_gap).days + 1
            for offset in range(span_days):
                d_str = (s_dt_gap + timedelta(days=offset)).strftime("%Y-%m-%d")
                if d_str not in arrived_any_source_dates:
                    full_data_gap_dates.append(d_str)

    # 広告欠損日コンテキスト（全体サマリーの広告費欠損判定にも使用するため先に算出）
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

    # セクション A：講座全体サマリー（両ソースの対象日を照合してから比率を算出）
    has_ga4_data = not ga4_win_all.empty
    has_apps_data = not apps_win.empty
    total_sessions = int(ga4_win_all["sessions"].sum()) if has_ga4_data else 0
    total_form_start = int(ga4_win_all["form_start"].sum()) if has_ga4_data else 0
    total_ga4_submit = int(ga4_win_all["application_submit"].sum()) if has_ga4_data else 0

    common_dates = ga4_dates & app_dates
    # 募集期間内の GA4 と申込の対象日ズレをカウント（期間外のみの日は申込 0 件前提のため区別）
    ga4_in_rec_dates = {d for d in ga4_dates if rec_start <= d <= min(rec_end, reference_date)}
    mismatch_dates = (ga4_in_rec_dates ^ app_dates) if overlaps_rec else set()

    # 募集期間と重なる選択期間で申込行が 0 件なら、全ソース未取得日であっても 0 補完せず未取得（None）とする
    if not has_apps_data and overlaps_rec:
        actual_apps: int | None = None
    else:
        actual_apps = int(apps_win["applications"].sum()) if has_apps_data else 0

    # 全体実申込 CVR・GA4 計測率・共通日ベース GA4 ② / 実申込÷フォーム遷移率の算出:
    # - 期間外を含まない通常時: 両データが存在する共通日のみで算出（片側欠損による歪みを防止）
    # - 期間外を含む場合: 全体実申込 CVR のみ期間外日は申込 0 件前提で期間外セッションも分母に含む
    #   （募集期間内で申込側が欠けている日は分母から除外）。GA4 計測率・共通日②・実申込/フォームは共通日ベース。
    if actual_apps is None or not common_dates:
        overall_actual_cvr = None
        ga4_measurement_rate = None
        overall_actual_per_form_start_rate = None
        common_ga4_submit_completion_rate = None
    elif not includes_out_of_period:
        common_apps_sum = int(
            apps_win.loc[apps_win["date"].isin(common_dates), "applications"].sum()
        )
        common_ga4_df = ga4_win_all[ga4_win_all["date"].isin(common_dates)]
        common_sessions_sum = int(common_ga4_df["sessions"].sum())
        common_form_start_sum = int(common_ga4_df["form_start"].sum())
        common_submit_sum = int(common_ga4_df["application_submit"].sum())
        overall_actual_cvr = safe_div(common_apps_sum, common_sessions_sum)
        ga4_measurement_rate = safe_div(common_submit_sum, common_apps_sum)
        overall_actual_per_form_start_rate = safe_div(common_apps_sum, common_form_start_sum)
        common_ga4_submit_completion_rate = safe_div(common_submit_sum, common_form_start_sum)
    else:
        # 期間外を含む場合も、募集期間内で片側欠損の日を除いた整合集合で計算
        valid_cvr_ga4 = ga4_win_all[~ga4_win_all["date"].isin(mismatch_dates)]
        valid_apps_sum = int(
            apps_win.loc[apps_win["date"].isin(common_dates), "applications"].sum()
        )
        overall_actual_cvr = safe_div(valid_apps_sum, int(valid_cvr_ga4["sessions"].sum()))
        common_ga4_df = ga4_win_all[ga4_win_all["date"].isin(common_dates)]
        common_submit_sum = int(common_ga4_df["application_submit"].sum())
        common_form_start_sum = int(common_ga4_df["form_start"].sum())
        ga4_measurement_rate = safe_div(common_submit_sum, valid_apps_sum)
        overall_actual_per_form_start_rate = safe_div(valid_apps_sum, common_form_start_sum)
        common_ga4_submit_completion_rate = safe_div(common_submit_sum, common_form_start_sum)

    ad_cost_missing_days = len(missing_ads.all_affected_dates)
    if ads_win.empty and (ad_cost_missing_days > 0 or bool(full_data_gap_dates)):
        total_ad_cost: int | None = None
    else:
        total_ad_cost = int(ads_win["cost_jpy"].sum()) if not ads_win.empty else 0

    overall = TermOverallSummary(
        term_id=term_id,
        course_name=course_name,
        start_date=start_date,
        end_date=end_date,
        actual_applications=actual_apps,
        total_sessions=total_sessions,
        total_ga4_form_start=total_form_start,
        total_ga4_submit=total_ga4_submit,
        overall_actual_cvr=overall_actual_cvr,
        total_ad_cost_jpy=total_ad_cost,
        ga4_measurement_rate=ga4_measurement_rate,
        weekly_measurement_df=_compute_weekly_measurement(ga4_win_all, apps_win),
        includes_out_of_period=includes_out_of_period,
        ad_cost_missing_days=ad_cost_missing_days,
        common_days=len(common_dates),
        date_mismatch_days=len(mismatch_dates),
        excluded_other_term_ga4_days=excluded_other_term_ga4_days,
        overall_actual_per_form_start_rate=overall_actual_per_form_start_rate,
        common_ga4_submit_completion_rate=common_ga4_submit_completion_rate,
        has_ga4_data=has_ga4_data,
        has_apps_data=has_apps_data,
        ga4_active_days=len(ga4_dates),
        full_data_gap_dates=tuple(full_data_gap_dates),
    )

    # 選択チャネルフィルタ・日次フレーム生成（共通ヘルパーで選択期間を集計）
    ch_daily, ads_win_sel = _build_channel_daily_frame(
        ga4_win_all=ga4_win_all,
        ads_win=ads_win,
        selected_channels=selected_channels,
        missing_ads=missing_ads,
    )

    # 選択期間内で GA4・広告ともに欠損している稼働日、および 3 種すべてが抜けた全ソース欠落日（折れ線・積み上げの切断用）
    calendar_gap_dates = sorted((app_dates - ga4_dates - ad_dates_in_win) | set(full_data_gap_dates))

    # チャネル別期間集計（必ず期間合計同士で算出、広告欠損日・GA4欠損日は CPA 分子・分母の両方から除外）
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
                valid_ga4_submit = (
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

    channel_summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values("sessions", ascending=False)
        .reset_index(drop=True)
        if summary_rows
        else pd.DataFrame(
            columns=[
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
        )
    )

    # セクション C タブ 1：有料チャネル別 CPA ビュー
    paid_daily = ch_daily[ch_daily["channel_group"].isin(PAID_CHANNELS)].copy().reset_index(drop=True)
    paid_summary = channel_summary_df[channel_summary_df["is_paid"]].copy().reset_index(drop=True)

    # セクション C タブ 2：広告媒体別（Google広告 / Meta広告 / X広告）補助指標 CPA ビュー（チャネル絞込連動）
    platform_daily, platform_summary = _compute_platform_cpa(
        ads_win=ads_win_sel,
        missing_by_platform=missing_ads.missing_by_platform,
        fallback_missing_dates=missing_ads.affected_dates_for_channels(selected_channels),
    )

    # 7 日ローリング合算の先頭 6 日間を正確に算出するための先行コンテキスト構築（募集開始日境界を厳守）
    start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
    minus_6d = (start_dt - timedelta(days=6)).strftime("%Y-%m-%d")
    lookback_start = max(rec_start, minus_6d) if start_date >= rec_start else minus_6d
    has_partial_rolling_head = lookback_start > minus_6d

    if lookback_start < start_date:
        ga4_lb_all = (
            ga4_full_df[
                (ga4_full_df["landing_page"] == landing_page)
                & (ga4_full_df["date"] >= lookback_start)
                & (ga4_full_df["date"] <= end_date)
            ].copy()
            if not ga4_full_df.empty
            else ga4_win_all.iloc[0:0].copy()
        )
        if not ga4_lb_all.empty and master_df is not None and not master_df.empty:
            other_ranges = _get_other_term_ranges_for_lp(term_row, master_df)
            if other_ranges:
                other_mask = pd.Series(False, index=ga4_lb_all.index)
                for o_start, o_end in other_ranges:
                    other_mask |= (ga4_lb_all["date"] >= o_start) & (ga4_lb_all["date"] <= o_end)
                if other_mask.any():
                    ga4_lb_all = ga4_lb_all[~other_mask].copy()

        ads_lb = (
            _filter_by_course_term(ads_full_df, course_id, term_id).copy()
            if not ads_full_df.empty
            else ads_win.iloc[0:0].copy()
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
        # 実際に先行日のデータが揃っていなければ部分窓フラグを立てる
        prior_dates = {d for d in rolling_ch_daily["date"].unique() if d < start_date}
        if not prior_dates:
            has_partial_rolling_head = True
    else:
        rolling_ch_daily = ch_daily
        rolling_paid_daily = paid_daily
        rolling_platform_daily = platform_daily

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

    # 媒体ごとの欠損日（全欠損＋中抜け）を欠損マーク行として追加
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

    if missing_rows:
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
        daily = (
            pd.concat([daily, missing_df], ignore_index=True)
            .sort_values(["date", "platform"])
            .reset_index(drop=True)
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


# =============================================================================
# M-2 可視化再設計用：7 日ローリング合算・週次集計・全体系列・変化ハイライト
# =============================================================================


@dataclass(frozen=True)
class ChangeHighlightSummary:
    """選択期間内の直近 7 日 vs その前 7 日（短期時は後半 vs 前半）の主要変化サマリー。"""

    available: bool
    comparison_label: str
    recent_range: str
    prev_range: str
    # 1 日あたり平均セッション【GA4計測値】
    recent_daily_sessions: float | None = None
    prev_daily_sessions: float | None = None
    sessions_change_pct: float | None = None
    # ① フォーム遷移率【GA4計測値】
    recent_form_start_rate: float | None = None
    prev_form_start_rate: float | None = None
    form_start_rate_diff_pt: float | None = None
    # ② 申込完了率【GA4計測値】
    recent_submit_completion_rate: float | None = None
    prev_submit_completion_rate: float | None = None
    submit_completion_rate_diff_pt: float | None = None
    # 有料全体 主指標 CPA【実測広告費÷GA4計測】（欠損日両側除外）
    recent_paid_cpa: float | None = None
    prev_paid_cpa: float | None = None
    paid_cpa_diff_jpy: float | None = None
    paid_cpa_change_pct: float | None = None
    # 当たり付け用ワンポイント注目メモ（事実ベース）
    headline_note: str = ""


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
    empty_series = pd.DataFrame(
        columns=[
            "date",
            "channel_group",
            "sessions",
            "form_start_rate",
            "submit_completion_rate",
            "channel_cvr",
        ]
    )
    empty_total = pd.DataFrame(
        columns=[
            "date",
            "sessions",
            "form_start_rate",
            "submit_completion_rate",
            "channel_cvr",
        ]
    )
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

        wk_tot = tot_daily[tot_daily["date"] >= display_start_date].copy() if display_start_date else tot_daily.copy()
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
        return series_df, total_series_df, period_avg

    if granularity == GRANULARITY_DAILY:
        daily_src = period_scope.copy()
        daily_parts: list[pd.DataFrame] = []
        daily_dates = sorted(set(daily_src["date"].unique()) | {d for d in gap_set if not display_start_date or d >= display_start_date})
        for ch, grp in daily_src.groupby("channel_group", sort=True):
            g_base = pd.merge(
                pd.DataFrame({"date": daily_dates}),
                grp[
                    [
                        "date",
                        "sessions",
                        "form_start_rate",
                        "submit_completion_rate",
                        "channel_cvr",
                    ]
                ],
                on="date",
                how="left",
            )
            g_base["channel_group"] = str(ch)
            daily_parts.append(
                g_base[
                    [
                        "date",
                        "channel_group",
                        "sessions",
                        "form_start_rate",
                        "submit_completion_rate",
                        "channel_cvr",
                    ]
                ]
            )
        series_df = (
            pd.concat(daily_parts, ignore_index=True)
            .sort_values(["date", "channel_group"])
            .reset_index(drop=True)
            if daily_parts
            else empty_series
        )

        tot_disp = tot_daily[tot_daily["date"] >= display_start_date].copy() if display_start_date else tot_daily.copy()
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
        total_series_df = tot_disp[
            ["date", "sessions", "form_start_rate", "submit_completion_rate", "channel_cvr"]
        ].reset_index(drop=True)
        return series_df, total_series_df, period_avg

    # GRANULARITY_ROLLING_7D:
    # - セッション数: 全チャネル共通の GA4 稼働日集合の 7 日窓稼働日数を分母に各チャネル寄与を算出
    #   （積み上げ上端 == 全体 7 日平均を恒等一致させ、GA4 全欠損日・gap_dates は NaN で切断）
    # - CVR: 各チャネルおよび全体の 7 日窓合計分子 ÷ 7 日窓合計分母（欠損日空白保持）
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
        # 1) セッション寄与（共通稼働日軸上で 7 日合計 ÷ 共通 7 日稼働日数、GA4 全欠損日は NaN）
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

        # 2) CVR（各チャネル自身の暦日 7 日合算率、欠損日は空白保持）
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
        parts.append(
            cvr_merged[
                [
                    "date",
                    "channel_group",
                    "sessions",
                    "form_start_rate",
                    "submit_completion_rate",
                    "channel_cvr",
                ]
            ]
        )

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

    return series_df, tot_out, period_avg


def build_paid_cpa_series_by_granularity(
    paid_cpa_daily_df: pd.DataFrame,
    granularity: str = GRANULARITY_ROLLING_7D,
    display_start_date: str | None = None,
    gap_dates: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, float | None], float | None]:
    """主指標 CPA（Paid Search / Paid Social）を指定粒度で算出する（欠損日両側除外・欠損日空白保持）。"""
    empty_df = pd.DataFrame(columns=["date", "channel_group", "cpa_ga4", "is_ad_missing", "is_ga4_missing"])
    if paid_cpa_daily_df.empty:
        return empty_df, {}, None

    work = paid_cpa_daily_df.sort_values(["channel_group", "date"]).copy()
    period_scope = work[work["date"] >= display_start_date] if display_start_date else work
    valid_period_mask = (
        (~period_scope["is_ad_missing"])
        & (~period_scope["is_ga4_missing"])
        & period_scope["cost_jpy"].notna()
    )

    # 期間平均（チャネル別および有料合計：表示期間内のみで両側除外・合計同士除算）
    period_avg_by_channel: dict[str, float | None] = {}
    for ch, grp in period_scope.groupby("channel_group", sort=True):
        v = grp[(~grp["is_ad_missing"]) & (~grp["is_ga4_missing"]) & grp["cost_jpy"].notna()]
        if v.empty:
            period_avg_by_channel[str(ch)] = None
        else:
            period_avg_by_channel[str(ch)] = safe_div(
                float(v["cost_jpy"].sum()),
                float(v["application_submit"].fillna(0).sum()),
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

    if granularity == GRANULARITY_DAILY:
        disp_gaps = sorted(d for d in gap_set if not display_start_date or d >= display_start_date)
        parts_d: list[pd.DataFrame] = []
        for ch, grp in period_scope.groupby("channel_group", sort=True):
            ch_dates = sorted(set(grp["date"].unique()) | set(disp_gaps))
            merged = pd.merge(
                pd.DataFrame({"date": ch_dates}),
                grp[["date", "cpa_ga4", "is_ad_missing", "is_ga4_missing"]],
                on="date",
                how="left",
            )
            merged["channel_group"] = str(ch)
            merged["is_ad_missing"] = [True if pd.isna(v) else bool(v) for v in merged["is_ad_missing"]]
            merged["is_ga4_missing"] = [True if pd.isna(v) else bool(v) for v in merged["is_ga4_missing"]]
            parts_d.append(
                merged[["date", "channel_group", "cpa_ga4", "is_ad_missing", "is_ga4_missing"]]
            )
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
        ch_dates = sorted(set(g["date"].unique()) | gap_set)
        merged = pd.merge(
            pd.DataFrame({"date": ch_dates}),
            g[["date", "cpa_ga4", "is_ad_missing", "is_ga4_missing"]],
            on="date",
            how="left",
        )
        merged["channel_group"] = str(ch)
        merged["is_ad_missing"] = [True if pd.isna(v) else bool(v) for v in merged["is_ad_missing"]]
        merged["is_ga4_missing"] = [True if pd.isna(v) else bool(v) for v in merged["is_ga4_missing"]]
        parts.append(merged[["date", "channel_group", "cpa_ga4", "is_ad_missing", "is_ga4_missing"]])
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

    if granularity == GRANULARITY_DAILY:
        disp_gaps = sorted(d for d in gap_set if not display_start_date or d >= display_start_date)
        parts_d: list[pd.DataFrame] = []
        for p, grp in period_scope.groupby("platform", sort=True):
            p_dates = sorted(set(grp["date"].unique()) | set(disp_gaps))
            merged = pd.merge(
                pd.DataFrame({"date": p_dates}),
                grp[["date", "cpa_platform", "is_ad_missing"]],
                on="date",
                how="left",
            )
            merged["platform"] = str(p)
            merged["is_ad_missing"] = [True if pd.isna(v) else bool(v) for v in merged["is_ad_missing"]]
            parts_d.append(merged[["date", "platform", "cpa_platform", "is_ad_missing"]])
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
        p_dates = sorted(set(g["date"].unique()) | gap_set)
        merged = pd.merge(
            pd.DataFrame({"date": p_dates}),
            g[["date", "cpa_platform", "is_ad_missing"]],
            on="date",
            how="left",
        )
        merged["platform"] = str(p)
        merged["is_ad_missing"] = [True if pd.isna(v) else bool(v) for v in merged["is_ad_missing"]]
        parts.append(merged[["date", "platform", "cpa_platform", "is_ad_missing"]])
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


def compute_change_highlights(
    channel_daily_df: pd.DataFrame,
    paid_cpa_daily_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    selected_channels: list[str] | None = None,
) -> ChangeHighlightSummary:
    """選択期間内の直近 7 日 vs その前 7 日（14日未満なら後半 vs 前半）の変化ハイライトを算出する。"""
    if selected_channels is not None and len(selected_channels) == 0:
        return ChangeHighlightSummary(
            available=False,
            comparison_label="流入チャネル未選択",
            recent_range=f"{start_date}〜{end_date}",
            prev_range="—",
            headline_note="流入チャネルが選択されていません。上の「③ 流入チャネルで絞り込み」から 1 つ以上選択してください。",
        )

    s_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
    e_dt = datetime.strptime(end_date, "%Y-%m-%d").date()
    total_days = (e_dt - s_dt).days + 1
    if total_days < 2:
        return ChangeHighlightSummary(
            available=False,
            comparison_label="比較対象日数不足（2日以上必要）",
            recent_range=f"{start_date}〜{end_date}",
            prev_range="—",
            headline_note="比較するには 2 日以上の期間を選択してください。",
        )

    if total_days >= 14:
        rec_start = (e_dt - timedelta(days=6)).strftime("%Y-%m-%d")
        rec_end = e_dt.strftime("%Y-%m-%d")
        prev_start = (e_dt - timedelta(days=13)).strftime("%Y-%m-%d")
        prev_end = (e_dt - timedelta(days=7)).strftime("%Y-%m-%d")
        comp_label = "直近 7 日 vs その前 7 日"
    else:
        half = total_days // 2
        rec_start_dt = e_dt - timedelta(days=half - 1)
        prev_end_dt = rec_start_dt - timedelta(days=1)
        rec_start = rec_start_dt.strftime("%Y-%m-%d")
        rec_end = e_dt.strftime("%Y-%m-%d")
        prev_start = s_dt.strftime("%Y-%m-%d")
        prev_end = prev_end_dt.strftime("%Y-%m-%d")
        prev_days = (prev_end_dt - s_dt).days + 1
        comp_label = f"後半 {half} 日 vs 前半 {prev_days} 日"

    if channel_daily_df.empty and paid_cpa_daily_df.empty:
        return ChangeHighlightSummary(
            available=False,
            comparison_label=f"{comp_label}（比較データ不足）",
            recent_range=f"{rec_start}〜{rec_end}",
            prev_range=f"{prev_start}〜{prev_end}",
            headline_note="選択条件に該当する有効データがないため、変化を比較できません。",
        )

    def _agg_ga4_window(df: pd.DataFrame, w_start: str, w_end: str):
        if df.empty:
            return None, None, None
        sub = df[(df["date"] >= w_start) & (df["date"] <= w_end) & df["sessions"].notna()]
        if sub.empty:
            return None, None, None
        n_days = int(sub["date"].nunique())
        s_sess = float(sub["sessions"].sum())
        s_form = float(sub["form_start"].sum())
        s_sub = float(sub["application_submit"].sum())
        return (
            safe_div(s_sess, n_days),
            safe_div(s_form, s_sess),
            safe_div(s_sub, s_form),
        )

    def _agg_cpa_window(df: pd.DataFrame, w_start: str, w_end: str) -> float | None:
        if df.empty:
            return None
        sub = df[
            (df["date"] >= w_start)
            & (df["date"] <= w_end)
            & (~df["is_ad_missing"])
            & (~df["is_ga4_missing"])
            & df["cost_jpy"].notna()
        ]
        if sub.empty:
            return None
        return safe_div(
            float(sub["cost_jpy"].sum()),
            float(sub["application_submit"].fillna(0).sum()),
        )

    rec_sess, rec_form_r, rec_comp_r = _agg_ga4_window(channel_daily_df, rec_start, rec_end)
    prev_sess, prev_form_r, prev_comp_r = _agg_ga4_window(channel_daily_df, prev_start, prev_end)
    rec_cpa = _agg_cpa_window(paid_cpa_daily_df, rec_start, rec_end)
    prev_cpa = _agg_cpa_window(paid_cpa_daily_df, prev_start, prev_end)

    sess_chg = (
        safe_div(rec_sess - prev_sess, prev_sess)
        if rec_sess is not None and prev_sess is not None
        else None
    )
    form_diff = (
        (rec_form_r - prev_form_r)
        if rec_form_r is not None and prev_form_r is not None
        else None
    )
    comp_diff = (
        (rec_comp_r - prev_comp_r)
        if rec_comp_r is not None and prev_comp_r is not None
        else None
    )
    cpa_diff = (
        (rec_cpa - prev_cpa)
        if rec_cpa is not None and prev_cpa is not None
        else None
    )
    cpa_chg = (
        safe_div(rec_cpa - prev_cpa, prev_cpa)
        if rec_cpa is not None and prev_cpa is not None
        else None
    )

    # 比較可能な指標が 1 つも無い場合は「悪化サインなし」ではなく「比較データ不足」と明示する
    comparable_deltas = [sess_chg, form_diff, comp_diff, cpa_chg]
    if all(v is None for v in comparable_deltas):
        return ChangeHighlightSummary(
            available=False,
            comparison_label=f"{comp_label}（比較データ不足）",
            recent_range=f"{rec_start}〜{rec_end}",
            prev_range=f"{prev_start}〜{prev_end}",
            recent_daily_sessions=rec_sess,
            prev_daily_sessions=prev_sess,
            recent_form_start_rate=rec_form_r,
            prev_form_start_rate=prev_form_r,
            recent_submit_completion_rate=rec_comp_r,
            prev_submit_completion_rate=prev_comp_r,
            recent_paid_cpa=rec_cpa,
            prev_paid_cpa=prev_cpa,
            headline_note="比較対象の前後期間のいずれかに有効データがないため、変化を比較できません（比較データ不足）。",
        )

    # 事実ベースの注目メモを優先順位付きで生成
    alerts: list[str] = []
    if comp_diff is not None and comp_diff <= -0.03:
        alerts.append(f"②申込完了率が {comp_diff * 100:+.1f}pt 低下（フォーム離脱・障害を要確認）")
    if form_diff is not None and form_diff <= -0.02:
        alerts.append(f"①フォーム遷移率が {form_diff * 100:+.1f}pt 低下（LP訴求・流入質を要確認）")
    if cpa_chg is not None and cpa_chg >= 0.20 and cpa_diff is not None:
        alerts.append(f"有料 CPA が {cpa_chg * 100:+.1f}%（{cpa_diff:+,.0f}円）悪化（広告効率を要確認）")
    if sess_chg is not None and sess_chg <= -0.15:
        alerts.append(f"1日あたりセッション数が {sess_chg * 100:+.1f}% 減少（流入減を要確認）")

    if alerts:
        headline = "注目ポイント：" + " ／ ".join(alerts)
    else:
        headline = f"{comp_label}で大きな悪化サインは検知されていません（中期の推移や特定期間イベントは下の 7 日ローリング合算グラフで確認できます）。"

    return ChangeHighlightSummary(
        available=True,
        comparison_label=comp_label,
        recent_range=f"{rec_start}〜{rec_end}",
        prev_range=f"{prev_start}〜{prev_end}",
        recent_daily_sessions=rec_sess,
        prev_daily_sessions=prev_sess,
        sessions_change_pct=sess_chg,
        recent_form_start_rate=rec_form_r,
        prev_form_start_rate=prev_form_r,
        form_start_rate_diff_pt=form_diff,
        recent_submit_completion_rate=rec_comp_r,
        prev_submit_completion_rate=prev_comp_r,
        submit_completion_rate_diff_pt=comp_diff,
        recent_paid_cpa=rec_cpa,
        prev_paid_cpa=prev_cpa,
        paid_cpa_diff_jpy=cpa_diff,
        paid_cpa_change_pct=cpa_chg,
        headline_note=headline,
    )
