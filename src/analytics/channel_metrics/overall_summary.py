"""セクション A：講座全体サマリー（共通日照合・全体実測CVR・GA4計測率・週次計測率）の算出ロジック。"""

from __future__ import annotations

import pandas as pd

from src.analytics.channel_metrics.models import (
    MissingAdContext,
    TermOverallSummary,
    safe_div,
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


def _compute_overall_rates(
    ga4_win_all: pd.DataFrame,
    apps_win: pd.DataFrame,
    common_dates: set[str],
    mismatch_dates: set[str],
    actual_apps: int | None,
    includes_out_of_period: bool,
) -> tuple[float | None, float | None, float | None, float | None]:
    """全体実申込 CVR・GA4 計測率・実申込/フォーム遷移率・共通日 GA4 完了率を算出する。"""
    if actual_apps is None or not common_dates:
        return None, None, None, None

    common_ga4_df = ga4_win_all[ga4_win_all["date"].isin(common_dates)]
    common_form_start_sum = int(common_ga4_df["form_start"].sum())
    common_submit_sum = int(common_ga4_df["application_submit"].sum())
    common_apps_sum = int(
        apps_win.loc[apps_win["date"].isin(common_dates), "applications"].sum()
    )

    if not includes_out_of_period:
        cvr_sessions_sum = int(common_ga4_df["sessions"].sum())
    else:
        # 期間外を含む場合も、募集期間内で片側欠損の日を除いた整合集合で計算
        valid_cvr_ga4 = ga4_win_all[~ga4_win_all["date"].isin(mismatch_dates)]
        cvr_sessions_sum = int(valid_cvr_ga4["sessions"].sum())

    return (
        safe_div(common_apps_sum, cvr_sessions_sum),
        safe_div(common_submit_sum, common_apps_sum),
        safe_div(common_apps_sum, common_form_start_sum),
        safe_div(common_submit_sum, common_form_start_sum),
    )


def _build_overall_summary(
    term_row: pd.Series,
    ga4_win_all: pd.DataFrame,
    apps_win: pd.DataFrame,
    ads_win: pd.DataFrame,
    start_date: str,
    end_date: str,
    reference_date: str,
    includes_out_of_period: bool,
    overlaps_rec: bool,
    excluded_other_term_ga4_days: int,
    full_data_gap_dates: list[str],
    missing_ads: MissingAdContext,
) -> TermOverallSummary:
    """セクション A：講座全体サマリー（両ソース共通日照合・欠損非補完）を算出する。"""
    term_id = str(term_row["term_id"])
    course_name = str(term_row["course_name"])
    rec_start = str(term_row["recruitment_start"])
    rec_end = str(term_row["recruitment_end"])

    has_ga4_data = not ga4_win_all.empty
    has_apps_data = not apps_win.empty
    total_sessions = int(ga4_win_all["sessions"].sum()) if has_ga4_data else 0
    total_form_start = int(ga4_win_all["form_start"].sum()) if has_ga4_data else 0
    total_ga4_submit = int(ga4_win_all["application_submit"].sum()) if has_ga4_data else 0

    ga4_dates = set(ga4_win_all["date"]) if has_ga4_data else set()
    app_dates = set(apps_win["date"]) if has_apps_data else set()
    common_dates = ga4_dates & app_dates
    ga4_in_rec_dates = {d for d in ga4_dates if rec_start <= d <= min(rec_end, reference_date)}
    mismatch_dates = (ga4_in_rec_dates ^ app_dates) if overlaps_rec else set()

    # 募集期間と重なる選択期間で申込行が 0 件なら、全ソース未取得日であっても 0 補完せず未取得（None）とする
    if not has_apps_data and overlaps_rec:
        actual_apps: int | None = None
    else:
        actual_apps = int(apps_win["applications"].sum()) if has_apps_data else 0

    (
        overall_actual_cvr,
        ga4_measurement_rate,
        overall_actual_per_form_start_rate,
        common_ga4_submit_completion_rate,
    ) = _compute_overall_rates(
        ga4_win_all=ga4_win_all,
        apps_win=apps_win,
        common_dates=common_dates,
        mismatch_dates=mismatch_dates,
        actual_apps=actual_apps,
        includes_out_of_period=includes_out_of_period,
    )

    ad_cost_missing_days = len(missing_ads.all_affected_dates)
    if ads_win.empty and (ad_cost_missing_days > 0 or bool(full_data_gap_dates)):
        total_ad_cost: int | None = None
    else:
        total_ad_cost = int(ads_win["cost_jpy"].sum()) if not ads_win.empty else 0

    return TermOverallSummary(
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
