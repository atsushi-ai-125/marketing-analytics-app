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
    """両データが存在する共通日のみで週次計測率（GA4本申込 ÷ 実申込数）を算出する（0 補完しない）。"""
    empty_cols = [
        "week_start",
        "common_days",
        "mismatch_days",
        "actual_applications",
        "ga4_submit",
        "measurement_rate",
    ]
    if apps_window.empty and ga4_window_all_ch.empty:
        return pd.DataFrame(columns=empty_cols)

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
            rate = safe_div(ga4_sum, act_sum)
        else:
            act_sum = None
            ga4_sum = None
            rate = None
        rows.append(
            {
                "week_start": str(wk_start),
                "common_days": common_days,
                "mismatch_days": mismatch_days,
                "actual_applications": act_sum,
                "ga4_submit": ga4_sum,
                "measurement_rate": rate,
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
    excluded_other_term_ga4_days = 0
    if not ga4_win_all.empty and master_df is not None and not master_df.empty:
        other_ranges = _get_other_term_ranges_for_lp(term_row, master_df)
        if other_ranges:
            other_mask = pd.Series(False, index=ga4_win_all.index)
            for o_start, o_end in other_ranges:
                other_mask |= (ga4_win_all["date"] >= o_start) & (ga4_win_all["date"] <= o_end)
            if other_mask.any():
                excluded_other_term_ga4_days = int(ga4_win_all.loc[other_mask, "date"].nunique())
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

    # セクション A：講座全体サマリー（両ソースの対象日を照合してから比率を算出）
    overlaps_rec = max(start_date, rec_start) <= min(end_date, min(rec_end, reference_date))
    total_sessions = int(ga4_win_all["sessions"].sum()) if not ga4_win_all.empty else 0
    total_form_start = int(ga4_win_all["form_start"].sum()) if not ga4_win_all.empty else 0
    total_ga4_submit = int(ga4_win_all["application_submit"].sum()) if not ga4_win_all.empty else 0

    ga4_dates = set(ga4_win_all["date"]) if not ga4_win_all.empty else set()
    app_dates = set(apps_win["date"]) if not apps_win.empty else set()
    common_dates = ga4_dates & app_dates
    # 募集期間内の GA4 と申込の対象日ズレをカウント（期間外のみの日は申込 0 件前提のため区別）
    ga4_in_rec_dates = {d for d in ga4_dates if rec_start <= d <= min(rec_end, reference_date)}
    mismatch_dates = (ga4_in_rec_dates ^ app_dates) if overlaps_rec else set()

    if apps_win.empty and overlaps_rec and (not ga4_in_rec_dates == set() or not ads_win.empty):
        actual_apps: int | None = None
    else:
        actual_apps = int(apps_win["applications"].sum()) if not apps_win.empty else 0

    # 全体実申込 CVR・GA4 計測率の算出:
    # - 期間外を含まない通常時: 両データが存在する共通日のみで算出（片側欠損による歪みを防止）
    # - 期間外を含む場合: 期間外日は申込 0 件（フォーム閉鎖中）の前提で全セッションを分母にするが、
    #   募集期間内で申込側が欠けている日は分母から除外する
    if actual_apps is None or not common_dates:
        overall_actual_cvr = None
        ga4_measurement_rate = None
    elif not includes_out_of_period:
        common_apps_sum = int(
            apps_win.loc[apps_win["date"].isin(common_dates), "applications"].sum()
        )
        common_ga4_df = ga4_win_all[ga4_win_all["date"].isin(common_dates)]
        common_sessions_sum = int(common_ga4_df["sessions"].sum())
        common_submit_sum = int(common_ga4_df["application_submit"].sum())
        overall_actual_cvr = safe_div(common_apps_sum, common_sessions_sum)
        ga4_measurement_rate = safe_div(common_submit_sum, common_apps_sum)
    else:
        # 期間外を含む場合も、募集期間内で片側欠損の日を除いた整合集合で計算
        valid_cvr_ga4 = ga4_win_all[~ga4_win_all["date"].isin(mismatch_dates)]
        valid_apps_sum = int(
            apps_win.loc[apps_win["date"].isin(common_dates), "applications"].sum()
        )
        overall_actual_cvr = safe_div(valid_apps_sum, int(valid_cvr_ga4["sessions"].sum()))
        common_submit_sum = int(
            ga4_win_all.loc[ga4_win_all["date"].isin(common_dates), "application_submit"].sum()
        )
        ga4_measurement_rate = safe_div(common_submit_sum, valid_apps_sum)

    ad_cost_missing_days = len(missing_ads.all_affected_dates)
    if ads_win.empty and ad_cost_missing_days > 0:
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
    )

    # 選択チャネルフィルタ（セクション B・C 両方に連動）
    if selected_channels is not None:
        ga4_sel = ga4_win_all[ga4_win_all["channel_group"].isin(selected_channels)].copy()
    else:
        ga4_sel = ga4_win_all.copy()

    # 広告データを GA4 有料チャネル粒度 (date, channel_group) へ集約（選択チャネルに連動）
    if not ads_win.empty:
        ads_win["channel_group"] = ads_win["platform"].map(PLATFORM_TO_CHANNEL)
        if selected_channels is not None:
            ads_win_sel = ads_win[ads_win["channel_group"].isin(selected_channels)].copy()
        else:
            ads_win_sel = ads_win.copy()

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

    # セクション B：チャネル別日次推移（GA4 行が欠けた日の広告費も落とさないよう outer 結合）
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
        # 当日の GA4 テーブル自体に他チャネル行も無いなら「GA4 データ欠損」、他チャネルがあれば「このチャネルのセッション 0」
        ga4_day_missing = ga4_row_missing and (d not in all_ga4_dates_in_win)
        is_ga4_missing_list.append(ga4_day_missing)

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
            elif ga4_day_missing:
                # 広告費はあるが当日の GA4 データ自体が欠損 → CPA は欠損扱い（両側除外対象）
                cpa_vals.append(None)
                cpa_statuses.append(LABEL_MISSING)
                is_ad_missing_list.append(False)
            elif pd.isna(r.cost_jpy):
                cpa_vals.append(None)
                cpa_statuses.append(LABEL_NOT_APPLICABLE)
                is_ad_missing_list.append(False)
            else:
                submit_val = 0 if ga4_row_missing else r.application_submit
                cpa = safe_div(float(r.cost_jpy), submit_val)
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

    # チャネル別期間集計（必ず期間合計同士で算出、広告欠損日・GA4欠損日は CPA 分子・分母の両方から除外）
    summary_rows: list[dict[str, object]] = []
    if not ch_daily.empty:
        for ch, grp in ch_daily.groupby("channel_group", sort=True):
            ch_str = str(ch)
            ga4_present = grp[grp["sessions"].notna()]
            s_sessions = int(ga4_present["sessions"].sum()) if not ga4_present.empty else 0
            s_form = int(ga4_present["form_start"].sum()) if not ga4_present.empty else 0
            s_submit = int(ga4_present["application_submit"].sum()) if not ga4_present.empty else 0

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
