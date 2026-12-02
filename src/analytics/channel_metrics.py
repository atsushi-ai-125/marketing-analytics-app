"""流入チャネル別 CVR（2系統分離）・CPA（主／補助分離）・欠損日両側除外集計ロジック（M-2）。

docs/metrics_and_policy.md の合意仕様を厳密実装:
- 全体サマリー CVR = 申込システム実数 ÷ GA4合計セッション【実測×GA4複合】
- チャネル別 CVR = GA4 3段階（フォーム遷移率・申込完了率・チャネル全体CVR）【GA4計測値】
- 主指標 CPA（Paid Search / Paid Social）= 広告費 ÷ GA4本申込数【実測広告費÷GA4計測】
  - 非広告チャネルは対象外（—）
  - 広告欠損日（例: 2026-08-25）は日次「欠損（—）」、期間CPAは分子・分母の両方から除外
  - 分母 0 の日は日次「算出不可（—）」、期間集計は必ず合計同士で除算
- 補助指標 CPA（Google広告 / Meta広告 / X広告）= 広告費 ÷ platform_conversions【実測広告費÷媒体計測】
- GA4 計測率（GA4本申込 ÷ 実申込数）は日次100%超の誤読防止のため期間累計および週次で算出
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.analytics.constants import (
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


@dataclass
class MissingAdContext:
    """選択期間・募集回における広告データ欠損日情報。"""

    full_missing_dates: list[str] = field(default_factory=list)
    missing_by_channel: dict[str, list[str]] = field(default_factory=dict)

    @property
    def all_affected_dates(self) -> list[str]:
        dates = set(self.full_missing_dates)
        for ch_dates in self.missing_by_channel.values():
            dates.update(ch_dates)
        return sorted(dates)


@dataclass
class TermOverallSummary:
    """セクション A：講座全体サマリー（実測ベース）。"""

    term_id: str
    course_name: str
    start_date: str
    end_date: str
    actual_applications: int
    total_sessions: int
    total_ga4_form_start: int
    total_ga4_submit: int
    overall_actual_cvr: float | None
    total_ad_cost_jpy: int | None
    ga4_measurement_rate: float | None
    weekly_measurement_df: pd.DataFrame
    includes_out_of_period: bool
    ad_cost_missing_days: int = 0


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


def detect_term_missing_ad_days(
    term_row: pd.Series,
    ga4_full_df: pd.DataFrame,
    ads_full_df: pd.DataFrame,
    apps_full_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    reference_date: str,
) -> MissingAdContext:
    """選択期間と募集期間の重なり範囲内で、他データがあるのに広告データが欠落している日を検知する。"""
    term_id = str(term_row["term_id"])
    landing_page = str(term_row["landing_page"])
    rec_start = str(term_row["recruitment_start"])
    rec_end = min(str(term_row["recruitment_end"]), reference_date)

    eff_start = max(start_date, rec_start)
    eff_end = min(end_date, rec_end)
    if eff_start > eff_end:
        return MissingAdContext(
            full_missing_dates=[],
            missing_by_channel={ch: [] for ch in PAID_CHANNELS},
        )

    term_ads_all = (
        ads_full_df[
            (ads_full_df["term_id"] == term_id)
            & (ads_full_df["date"] >= rec_start)
            & (ads_full_df["date"] <= rec_end)
        ].copy()
        if not ads_full_df.empty
        else pd.DataFrame()
    )
    if term_ads_all.empty:
        return MissingAdContext(
            full_missing_dates=[],
            missing_by_channel={ch: [] for ch in PAID_CHANNELS},
        )

    term_ads_all["channel_group"] = term_ads_all["platform"].map(PLATFORM_TO_CHANNEL)

    win_apps = (
        apps_full_df[
            (apps_full_df["term_id"] == term_id)
            & (apps_full_df["date"] >= eff_start)
            & (apps_full_df["date"] <= eff_end)
        ]
        if not apps_full_df.empty
        else pd.DataFrame()
    )
    win_ga4 = (
        ga4_full_df[
            (ga4_full_df["landing_page"] == landing_page)
            & (ga4_full_df["date"] >= eff_start)
            & (ga4_full_df["date"] <= eff_end)
        ]
        if not ga4_full_df.empty
        else pd.DataFrame()
    )
    win_ads = term_ads_all[
        (term_ads_all["date"] >= eff_start) & (term_ads_all["date"] <= eff_end)
    ]

    active_dates = set(win_apps["date"]) if not win_apps.empty else set()
    if not win_ga4.empty:
        active_dates.update(set(win_ga4["date"]))

    ad_dates = set(win_ads["date"]) if not win_ads.empty else set()
    full_missing = sorted(active_dates - ad_dates)

    # 募集回全体で出稿実績がある有料チャネルごとに欠損日を特定
    active_paid_channels = set(term_ads_all["channel_group"].dropna().unique())
    missing_by_channel: dict[str, list[str]] = {}
    for ch in PAID_CHANNELS:
        if ch not in active_paid_channels:
            missing_by_channel[ch] = []
            continue
        ch_dates = set(win_ads.loc[win_ads["channel_group"] == ch, "date"]) if not win_ads.empty else set()
        missing_by_channel[ch] = sorted(active_dates - ch_dates)

    return MissingAdContext(
        full_missing_dates=full_missing,
        missing_by_channel=missing_by_channel,
    )


def _compute_weekly_measurement(
    ga4_window_all_ch: pd.DataFrame,
    apps_window: pd.DataFrame,
) -> pd.DataFrame:
    """日次の GA4 > 実数 のぶれを抑え、週次単位の計測率（GA4本申込 ÷ 実申込数）を算出する。"""
    if apps_window.empty and ga4_window_all_ch.empty:
        return pd.DataFrame(
            columns=["week_start", "actual_applications", "ga4_submit", "measurement_rate"]
        )

    app_daily = (
        apps_window.groupby("date", as_index=False)["applications"].sum()
        if not apps_window.empty
        else pd.DataFrame(columns=["date", "applications"])
    )
    ga4_daily = (
        ga4_window_all_ch.groupby("date", as_index=False)["application_submit"].sum()
        if not ga4_window_all_ch.empty
        else pd.DataFrame(columns=["date", "application_submit"])
    )
    merged = pd.merge(app_daily, ga4_daily, on="date", how="outer").fillna(0)
    merged["dt"] = pd.to_datetime(merged["date"])
    # 月曜始まりの週次集計
    merged["week_start"] = (
        merged["dt"] - pd.to_timedelta(merged["dt"].dt.weekday, unit="D")
    ).dt.strftime("%Y-%m-%d")

    weekly = (
        merged.groupby("week_start", as_index=False)
        .agg(
            actual_applications=("applications", "sum"),
            ga4_submit=("application_submit", "sum"),
        )
        .sort_values("week_start")
        .reset_index(drop=True)
    )
    weekly["actual_applications"] = weekly["actual_applications"].astype(int)
    weekly["ga4_submit"] = weekly["ga4_submit"].astype(int)
    weekly["measurement_rate"] = [
        safe_div(g, a)
        for g, a in zip(weekly["ga4_submit"], weekly["actual_applications"])
    ]
    return weekly


def analyze_term_dashboard(
    term_row: pd.Series,
    ga4_full_df: pd.DataFrame,
    ads_full_df: pd.DataFrame,
    apps_full_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    selected_channels: list[str] | None,
    reference_date: str,
) -> DashboardAnalysisResult:
    """画面 2（M-2）の全セクション集計を一括実行する。"""
    term_id = str(term_row["term_id"])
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
    apps_win = (
        apps_full_df[
            (apps_full_df["term_id"] == term_id)
            & (apps_full_df["date"] >= start_date)
            & (apps_full_df["date"] <= end_date)
        ].copy()
        if not apps_full_df.empty
        else pd.DataFrame(columns=["date", "course_id", "term_id", "applications"])
    )
    ads_win = (
        ads_full_df[
            (ads_full_df["term_id"] == term_id)
            & (ads_full_df["date"] >= start_date)
            & (ads_full_df["date"] <= end_date)
        ].copy()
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

    # 広告欠損日コンテキスト（全体サマリーの広告費欠損判定にも使用するため先に算出）
    missing_ads = detect_term_missing_ad_days(
        term_row=term_row,
        ga4_full_df=ga4_full_df,
        ads_full_df=ads_full_df,
        apps_full_df=apps_full_df,
        start_date=start_date,
        end_date=end_date,
        reference_date=reference_date,
    )

    # セクション A：講座全体サマリー（申込システム実数ベース）
    actual_apps = int(apps_win["applications"].sum()) if not apps_win.empty else 0
    total_sessions = int(ga4_win_all["sessions"].sum()) if not ga4_win_all.empty else 0
    total_form_start = int(ga4_win_all["form_start"].sum()) if not ga4_win_all.empty else 0
    total_ga4_submit = int(ga4_win_all["application_submit"].sum()) if not ga4_win_all.empty else 0
    ad_cost_missing_days = len(missing_ads.all_affected_dates)
    if ads_win.empty and ad_cost_missing_days > 0:
        # 選択期間の全稼働日が広告欠損日の場合は 0 補完せず欠損（None）とする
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
        overall_actual_cvr=safe_div(actual_apps, total_sessions),
        total_ad_cost_jpy=total_ad_cost,
        ga4_measurement_rate=safe_div(total_ga4_submit, actual_apps),
        weekly_measurement_df=_compute_weekly_measurement(ga4_win_all, apps_win),
        includes_out_of_period=includes_out_of_period,
        ad_cost_missing_days=ad_cost_missing_days,
    )

    # 選択チャネルフィルタ（セクション B・C 用）
    if selected_channels is not None:
        ga4_sel = ga4_win_all[ga4_win_all["channel_group"].isin(selected_channels)].copy()
    else:
        ga4_sel = ga4_win_all.copy()

    # 広告データを GA4 有料チャネル粒度 (date, channel_group) へ集約
    if not ads_win.empty:
        ads_win["channel_group"] = ads_win["platform"].map(PLATFORM_TO_CHANNEL)
        ads_ch_daily = (
            ads_win.dropna(subset=["channel_group"])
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
            columns=["date", "channel_group", "cost_jpy", "platform_conversions", "ad_clicks", "ad_impressions"]
        )

    # セクション B：チャネル別日次推移（GA4 3段階 CVR + 主指標 CPA）
    if not ga4_sel.empty:
        ch_daily = pd.merge(
            ga4_sel[
                [
                    "date",
                    "channel_group",
                    "sessions",
                    "total_users",
                    "engaged_sessions",
                    "form_start",
                    "application_submit",
                ]
            ],
            ads_ch_daily[["date", "channel_group", "cost_jpy"]],
            on=["date", "channel_group"],
            how="left",
        ).sort_values(["date", "channel_group"]).reset_index(drop=True)
    else:
        ch_daily = pd.DataFrame(
            columns=[
                "date",
                "channel_group",
                "sessions",
                "total_users",
                "engaged_sessions",
                "form_start",
                "application_submit",
                "cost_jpy",
            ]
        )

    form_rates: list[float | None] = []
    comp_rates: list[float | None] = []
    ch_cvrs: list[float | None] = []
    cpa_vals: list[float | None] = []
    cpa_statuses: list[str] = []
    is_ad_missing_list: list[bool] = []

    for r in ch_daily.itertuples(index=False):
        form_rates.append(safe_div(r.form_start, r.sessions))
        comp_rates.append(safe_div(r.application_submit, r.form_start))
        ch_cvrs.append(safe_div(r.application_submit, r.sessions))

        ch = str(r.channel_group)
        d = str(r.date)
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
            elif pd.isna(r.cost_jpy):
                # 募集期間外など広告出稿対象外の日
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

    # チャネル別期間集計（必ず期間合計同士で算出、広告欠損日は CPA 分子・分母の両方から除外）
    summary_rows: list[dict[str, object]] = []
    if not ch_daily.empty:
        for ch, grp in ch_daily.groupby("channel_group", sort=True):
            ch_str = str(ch)
            s_sessions = int(grp["sessions"].sum())
            s_form = int(grp["form_start"].sum())
            s_submit = int(grp["application_submit"].sum())

            if ch_str in PAID_CHANNELS:
                missing_dates = missing_ads.missing_by_channel.get(ch_str, [])
                # 欠損日および広告レコードの無い期間外日を分子・分母の両方から除外
                valid_cpa_rows = grp[(~grp["is_ad_missing"]) & (grp["cost_jpy"].notna())]
                ad_cost_sum = int(valid_cpa_rows["cost_jpy"].sum()) if not valid_cpa_rows.empty else None
                valid_ga4_submit = int(valid_cpa_rows["application_submit"].sum()) if not valid_cpa_rows.empty else 0
                cpa_period = safe_div(ad_cost_sum, valid_ga4_submit) if ad_cost_sum is not None else None
                if ad_cost_sum is None:
                    status_str = LABEL_NOT_APPLICABLE if not missing_dates else LABEL_MISSING
                elif cpa_period is None:
                    status_str = LABEL_NOT_CALCULABLE
                else:
                    status_str = "算出済"
                excluded_cnt = len(missing_dates)
            else:
                ad_cost_sum = None
                valid_ga4_submit = None
                cpa_period = None
                status_str = LABEL_NOT_APPLICABLE
                excluded_cnt = 0

            summary_rows.append(
                {
                    "channel_group": ch_str,
                    "is_paid": ch_str in PAID_CHANNELS,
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
            ]
        )
    )

    # セクション C タブ 1：有料チャネル別 CPA ビュー
    paid_daily = ch_daily[ch_daily["channel_group"].isin(PAID_CHANNELS)].copy().reset_index(drop=True)
    paid_summary = channel_summary_df[channel_summary_df["is_paid"]].copy().reset_index(drop=True)

    # セクション C タブ 2：広告媒体別（Google広告 / Meta広告 / X広告）補助指標 CPA ビュー
    platform_daily, platform_summary = _compute_platform_cpa(
        ads_win=ads_win,
        missing_dates=missing_ads.full_missing_dates,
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
    )


def _compute_platform_cpa(
    ads_win: pd.DataFrame,
    missing_dates: list[str],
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

    # 欠損日がある場合は欠損マーク行を追加（グラフ上で不自然に線を繋がない・表で欠損明示）
    if missing_dates:
        platforms = sorted(daily["platform"].unique())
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
        missing_df = pd.DataFrame(
            {
                "date": [d for d in missing_dates for _ in platforms],
                "platform": [p for _ in missing_dates for p in platforms],
                "impressions": pd.Series([float("nan")] * (len(missing_dates) * len(platforms)), dtype="float64"),
                "clicks": pd.Series([float("nan")] * (len(missing_dates) * len(platforms)), dtype="float64"),
                "cost_jpy": pd.Series([float("nan")] * (len(missing_dates) * len(platforms)), dtype="float64"),
                "platform_conversions": pd.Series([float("nan")] * (len(missing_dates) * len(platforms)), dtype="float64"),
                "ctr": pd.Series([float("nan")] * (len(missing_dates) * len(platforms)), dtype="float64"),
                "cpc": pd.Series([float("nan")] * (len(missing_dates) * len(platforms)), dtype="float64"),
                "cpa_platform": pd.Series([float("nan")] * (len(missing_dates) * len(platforms)), dtype="float64"),
                "cpa_status": [LABEL_MISSING] * (len(missing_dates) * len(platforms)),
                "is_ad_missing": [True] * (len(missing_dates) * len(platforms)),
            }
        )
        daily = (
            pd.concat([daily, missing_df], ignore_index=True)
            .sort_values(["date", "platform"])
            .reset_index(drop=True)
        )

    summary = (
        ads_win.groupby("platform", as_index=False)
        .agg(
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
    summary["excluded_missing_days"] = len(missing_dates)

    return daily, summary
