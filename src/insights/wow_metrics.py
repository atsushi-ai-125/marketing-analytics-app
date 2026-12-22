"""O-2 前週比（講座別 wow_7d・全体同一募集回集合 overall_wow_7d）の集計エンジン。"""

from __future__ import annotations

from datetime import timedelta

import pandas as pd

from src.analytics.channel_metrics.models import DashboardAnalysisResult, safe_div
from src.analytics.constants import PAID_CHANNELS
from src.insights.models import FACT_STATUS_OK, FACT_STATUS_SUSPENDED, SOURCE_LABELS
from src.insights.wow_models import (
    AdsOverallWoW,
    ChannelWoWMetric,
    ExcludedTermInfo,
    Ga4OverallWoW,
    OverallWoWGroup,
    OverallWoWResult,
    PlatformWoWMetric,
    RateWoWMetric,
    ScalarWoWMetric,
    TermWoWResult,
    WoWWindow,
    date_range_set,
    parse_ymd,
    resolve_wow_window,
)


def _suspended_scalar(reason: str | None, *, days: int = 0, comparable_raw: bool = False) -> ScalarWoWMetric:
    return ScalarWoWMetric(
        status=FACT_STATUS_SUSPENDED,
        comparable_raw=comparable_raw,
        days_available=days,
        suspended_reason=reason,
    )


def _check_source_freshness(
    source_key: str,
    source_max_dates: dict[str, str | None],
    expected_end: str,
) -> str | None:
    """対象ソースの最新日が期待終了日に到達していない場合に保留理由を返す。"""
    src_max = source_max_dates.get(source_key)
    label = SOURCE_LABELS.get(source_key, source_key)
    if not src_max:
        return f"{label}が未取得のため比較保留"
    if str(src_max) < str(expected_end):
        return f"{label}の最新日（{src_max}）が基準日（{expected_end}）より古いため比較保留"
    return None


def _build_scalar_wow(
    recent_val: float,
    prev_val: float,
    days_available: int,
    *,
    comparable_raw: bool = True,
    zero_den_reason: str = "直前7日合計が0のため変化率算出不可",
) -> ScalarWoWMetric:
    diff = recent_val - prev_val
    pct = safe_div(diff, prev_val)
    if pct is None:
        return ScalarWoWMetric(
            status=FACT_STATUS_SUSPENDED,
            comparable_raw=comparable_raw,
            recent_value=recent_val,
            prev_value=prev_val,
            diff=diff,
            change_pct=None,
            days_available=days_available,
            suspended_reason=zero_den_reason,
        )
    return ScalarWoWMetric(
        status=FACT_STATUS_OK,
        comparable_raw=comparable_raw,
        recent_value=recent_val,
        prev_value=prev_val,
        diff=diff,
        change_pct=pct,
        days_available=days_available,
    )


def _build_rate_wow(
    rec_num: int,
    rec_den: int,
    prev_num: int,
    prev_den: int,
    metric_label: str,
) -> RateWoWMetric:
    rec_r = safe_div(rec_num, rec_den)
    prev_r = safe_div(prev_num, prev_den)
    if rec_r is None or prev_r is None:
        return RateWoWMetric(
            status=FACT_STATUS_SUSPENDED,
            recent_rate=rec_r,
            prev_rate=prev_r,
            recent_numerator=rec_num,
            recent_denominator=rec_den,
            prev_numerator=prev_num,
            prev_denominator=prev_den,
            suspended_reason=f"{metric_label}の分母が0のため比較保留",
        )
    return RateWoWMetric(
        status=FACT_STATUS_OK,
        recent_rate=rec_r,
        prev_rate=prev_r,
        diff_pt=rec_r - prev_r,
        recent_numerator=rec_num,
        recent_denominator=rec_den,
        prev_numerator=prev_num,
        prev_denominator=prev_den,
    )


def _compute_apps_wow(
    apps_df: pd.DataFrame,
    window: WoWWindow,
    source_max_dates: dict[str, str | None],
) -> ScalarWoWMetric:
    if not window.has_full_14d:
        return _suspended_scalar(window.insufficient_reason)
    stale = _check_source_freshness("applications", source_max_dates, window.eff_end)
    if stale:
        return _suspended_scalar(stale)
    if apps_df.empty:
        return _suspended_scalar("申込実績が未取得のため比較保留")

    in_win = apps_df[apps_df["date"].isin(window.all_14_dates)]
    present_dates = set(in_win["date"].astype(str))
    missing = window.all_14_dates - present_dates
    if missing:
        return _suspended_scalar(
            f"直近14日間に申込実績の欠損日（{len(missing)}日）があるため比較保留",
            days=len(present_dates),
        )
    rec_sum = float(in_win.loc[in_win["date"].isin(window.recent_dates), "applications"].sum())
    prev_sum = float(in_win.loc[in_win["date"].isin(window.prev_dates), "applications"].sum())
    return _build_scalar_wow(rec_sum, prev_sum, 14, zero_den_reason="直前7日の申込実績が0件のため変化率算出不可")


def _compute_paid_channel_cpa_wow(
    ch_str: str,
    is_paid: bool,
    grp: pd.DataFrame,
    dash_res: DashboardAnalysisResult,
    window: WoWWindow,
    ads_stale_reason: str | None,
) -> tuple[ScalarWoWMetric, int | None, int | None, int | None, int | None]:
    if not is_paid:
        return (ScalarWoWMetric("not_applicable", False, suspended_reason="非広告チャネルのため CPA 対象外"), None, None, None, None)
    if ads_stale_reason:
        return (_suspended_scalar(ads_stale_reason), None, None, None, None)
    ad_miss = set(dash_res.missing_ads.missing_by_channel.get(ch_str, [])) & window.all_14_dates
    ga4_miss = set(grp.loc[grp["is_ga4_missing"], "date"].astype(str)) & window.all_14_dates
    if ad_miss or ga4_miss:
        cnt = len(ad_miss | ga4_miss)
        return (_suspended_scalar(f"{ch_str} の直近14日間に欠損日（{cnt}日）があるため CPA 比較保留"), None, None, None, None)

    valid = grp[(~grp["is_ad_missing"]) & (~grp["is_ga4_missing"]) & grp["cost_jpy"].notna()]
    rec_v = valid[valid["date"].isin(window.recent_dates)]
    prev_v = valid[valid["date"].isin(window.prev_dates)]
    if rec_v.empty or prev_v.empty:
        return (_suspended_scalar(f"{ch_str} の広告費が両期間で揃っていないため CPA 比較保留"), None, None, None, None)

    r_cost, p_cost = int(rec_v["cost_jpy"].sum()), int(prev_v["cost_jpy"].sum())
    r_sub = int(rec_v["application_submit"].fillna(0).sum())
    p_sub = int(prev_v["application_submit"].fillna(0).sum())
    r_cpa, p_cpa = safe_div(r_cost, r_sub), safe_div(p_cost, p_sub)
    if r_cpa is None or p_cpa is None:
        return (_suspended_scalar(f"{ch_str} の GA4 本申込が 0 件のため CPA 比較保留"), r_cost, p_cost, r_sub, p_sub)
    return (_build_scalar_wow(r_cpa, p_cpa, 14, zero_den_reason=f"{ch_str} の直前7日 CPA が 0 のため変化率算出不可"), r_cost, p_cost, r_sub, p_sub)


def _compute_ga4_and_channel_wow(
    dash_res: DashboardAnalysisResult,
    window: WoWWindow,
    source_max_dates: dict[str, str | None],
    ads_stale_reason: str | None,
) -> tuple[Ga4OverallWoW, tuple[ChannelWoWMetric, ...]]:
    if not window.has_full_14d:
        return Ga4OverallWoW(FACT_STATUS_SUSPENDED, False, suspended_reason=window.insufficient_reason), ()
    stale = _check_source_freshness("ga4", source_max_dates, window.eff_end)
    if stale:
        return Ga4OverallWoW(FACT_STATUS_SUSPENDED, False, suspended_reason=stale), ()
    ch_df = dash_res.channel_daily_df
    if ch_df.empty:
        return Ga4OverallWoW(FACT_STATUS_SUSPENDED, False, suspended_reason="GA4 データが未取得のため比較保留"), ()

    in_win = ch_df[ch_df["date"].isin(window.all_14_dates)]
    ga4_valid = in_win[in_win["sessions"].notna()]
    present_dates = set(ga4_valid["date"].astype(str))
    full_missing = window.all_14_dates - present_dates
    partial_ga4_missing = set(in_win.loc[in_win["is_ga4_missing"], "date"].astype(str))
    overall_missing = full_missing | partial_ga4_missing

    if full_missing:
        return (
            Ga4OverallWoW(
                FACT_STATUS_SUSPENDED,
                False,
                days_available=len(present_dates),
                suspended_reason=f"直近14日間に GA4 欠損日（{len(full_missing)}日）があるため比較保留",
            ),
            (),
        )

    if partial_ga4_missing:
        ga4_ov = Ga4OverallWoW(
            status=FACT_STATUS_SUSPENDED,
            comparable_raw=False,
            days_available=14 - len(overall_missing),
            suspended_reason=(
                f"直近14日間に有料チャネルの GA4 行欠損日（{len(partial_ga4_missing)}日）があるため全体比較を保留"
            ),
        )
    else:
        rec_df = ga4_valid[ga4_valid["date"].isin(window.recent_dates)]
        prev_df = ga4_valid[ga4_valid["date"].isin(window.prev_dates)]
        r_sess, p_sess = int(rec_df["sessions"].sum()), int(prev_df["sessions"].sum())
        r_form, p_form = int(rec_df["form_start"].sum()), int(prev_df["form_start"].sum())
        r_sub, p_sub = int(rec_df["application_submit"].sum()), int(prev_df["application_submit"].sum())
        ga4_ov = Ga4OverallWoW(
            status=FACT_STATUS_OK,
            comparable_raw=True,
            days_available=14,
            recent_sessions=r_sess,
            prev_sessions=p_sess,
            recent_form_start=r_form,
            prev_form_start=p_form,
            recent_submit=r_sub,
            prev_submit=p_sub,
            sessions=_build_scalar_wow(float(r_sess), float(p_sess), 14, zero_den_reason="直前7日のセッションが0のため変化率算出不可"),
            form_start_rate=_build_rate_wow(r_form, r_sess, p_form, p_sess, "フォーム遷移率"),
            submit_completion_rate=_build_rate_wow(r_sub, r_form, p_sub, p_form, "申込完了率"),
            channel_cvr=_build_rate_wow(r_sub, r_sess, p_sub, p_sess, "GA4全体CVR"),
        )

    channels: list[ChannelWoWMetric] = []
    for ch, grp in in_win.groupby("channel_group", sort=True):
        ch_str = str(ch)
        is_paid = ch_str in PAID_CHANNELS
        ch_ga4_miss = set(grp.loc[grp["is_ga4_missing"], "date"].astype(str)) & window.all_14_dates
        g_ok = grp[grp["sessions"].notna()]
        rg = g_ok[g_ok["date"].isin(window.recent_dates)]
        pg = g_ok[g_ok["date"].isin(window.prev_dates)]
        rs, ps = int(rg["sessions"].sum()), int(pg["sessions"].sum())
        rf, pf = int(rg["form_start"].sum()), int(pg["form_start"].sum())
        rsu, psu = int(rg["application_submit"].sum()), int(pg["application_submit"].sum())
        cpa_m, rc, pc, rps, pps = _compute_paid_channel_cpa_wow(ch_str, is_paid, grp, dash_res, window, ads_stale_reason)
        if ch_ga4_miss:
            miss_reason = f"{ch_str} の直近14日間に GA4 行欠損日（{len(ch_ga4_miss)}日）があるため比較保留"
            sess_m = _suspended_scalar(miss_reason, days=14 - len(ch_ga4_miss))
            fs_m = RateWoWMetric(status=FACT_STATUS_SUSPENDED, suspended_reason=miss_reason)
            sc_m = RateWoWMetric(status=FACT_STATUS_SUSPENDED, suspended_reason=miss_reason)
            cvr_m = RateWoWMetric(status=FACT_STATUS_SUSPENDED, suspended_reason=miss_reason)
        else:
            sess_m = _build_scalar_wow(float(rs), float(ps), 14, zero_den_reason=f"{ch_str} の直前7日セッションが0のため変化率算出不可")
            fs_m = _build_rate_wow(rf, rs, pf, ps, f"{ch_str} フォーム遷移率")
            sc_m = _build_rate_wow(rsu, rf, psu, pf, f"{ch_str} 申込完了率")
            cvr_m = _build_rate_wow(rsu, rs, psu, ps, f"{ch_str} チャネルCVR")
        channels.append(
            ChannelWoWMetric(
                channel_group=ch_str,
                is_paid=is_paid,
                recent_sessions=rs,
                prev_sessions=ps,
                sessions=sess_m,
                form_start_rate=fs_m,
                submit_completion_rate=sc_m,
                channel_cvr=cvr_m,
                cpa=cpa_m,
                recent_cost_jpy=rc,
                prev_cost_jpy=pc,
                recent_paid_submit=rps,
                prev_paid_submit=pps,
            )
        )
    channels.sort(key=lambda c: (-c.recent_sessions, c.channel_group))
    return ga4_ov, tuple(channels)


def _compute_ads_and_platform_wow(
    dash_res: DashboardAnalysisResult,
    window: WoWWindow,
    source_max_dates: dict[str, str | None],
    ga4_comparable: bool,
) -> tuple[AdsOverallWoW, tuple[PlatformWoWMetric, ...]]:
    has_any_ads = (
        (not dash_res.platform_daily_df.empty)
        or bool(dash_res.missing_ads.all_affected_dates)
        or (dash_res.overall.total_ad_cost_jpy is not None and dash_res.overall.total_ad_cost_jpy > 0)
    )
    if not has_any_ads:
        return AdsOverallWoW("not_applicable", False, suspended_reason="広告出稿実績なし"), ()
    if not window.has_full_14d:
        return AdsOverallWoW(FACT_STATUS_SUSPENDED, False, suspended_reason=window.insufficient_reason), ()
    ads_stale = _check_source_freshness("ads", source_max_dates, window.eff_end)
    if ads_stale:
        return AdsOverallWoW(FACT_STATUS_SUSPENDED, False, suspended_reason=ads_stale), ()

    miss_in_14 = set(dash_res.missing_ads.all_affected_dates) & window.all_14_dates
    if miss_in_14:
        return (
            AdsOverallWoW(
                FACT_STATUS_SUSPENDED,
                False,
                days_available=14 - len(miss_in_14),
                suspended_reason=f"直近14日間に広告欠損日（{len(miss_in_14)}日）があるため比較保留",
            ),
            (),
        )

    plat_df = dash_res.platform_daily_df
    p_valid = plat_df[plat_df["date"].isin(window.all_14_dates) & (~plat_df["is_ad_missing"])]
    rec_p = p_valid[p_valid["date"].isin(window.recent_dates)]
    prev_p = p_valid[p_valid["date"].isin(window.prev_dates)]
    if rec_p.empty or prev_p.empty:
        return AdsOverallWoW(FACT_STATUS_SUSPENDED, False, suspended_reason="直近7日・直前7日の両期間に広告実績が揃っていないため比較保留"), ()

    r_cost, p_cost = int(rec_p["cost_jpy"].sum()), int(prev_p["cost_jpy"].sum())
    cost_m = _build_scalar_wow(float(r_cost), float(p_cost), 14, zero_den_reason="直前7日の広告費が¥0のため変化率算出不可")

    paid_df = dash_res.paid_cpa_daily_df
    paid_in = paid_df[paid_df["date"].isin(window.all_14_dates)]
    ga4_miss_paid = set(paid_in.loc[paid_in["is_ga4_missing"], "date"].astype(str))
    r_psub = p_psub = 0
    if not ga4_comparable or ga4_miss_paid:
        cpa_m = _suspended_scalar("GA4 データに欠損・遅れがあるため有料主指標 CPA 比較保留")
    else:
        vp = paid_in[(~paid_in["is_ad_missing"]) & (~paid_in["is_ga4_missing"]) & paid_in["cost_jpy"].notna()]
        r_psub = int(vp.loc[vp["date"].isin(window.recent_dates), "application_submit"].fillna(0).sum())
        p_psub = int(vp.loc[vp["date"].isin(window.prev_dates), "application_submit"].fillna(0).sum())
        r_cpa, p_cpa = safe_div(r_cost, r_psub), safe_div(p_cost, p_psub)
        cpa_m = (
            _suspended_scalar("有料チャネルの GA4 本申込が 0 件のため CPA 比較保留", comparable_raw=True)
            if (r_cpa is None or p_cpa is None)
            else _build_scalar_wow(r_cpa, p_cpa, 14, zero_den_reason="直前7日の有料 CPA が 0 のため変化率算出不可")
        )

    platforms = _compute_platform_wow_list(plat_df, dash_res, window)
    return AdsOverallWoW(FACT_STATUS_OK, True, 14, r_cost, p_cost, r_psub, p_psub, cost_m, cpa_m), platforms


def _compute_platform_wow_list(
    plat_df: pd.DataFrame,
    dash_res: DashboardAnalysisResult,
    window: WoWWindow,
) -> tuple[PlatformWoWMetric, ...]:
    items: list[PlatformWoWMetric] = []
    in_win = plat_df[plat_df["date"].isin(window.all_14_dates)]
    for plat, grp in in_win.groupby("platform", sort=True):
        p_str = str(plat)
        p_miss = set(dash_res.missing_ads.missing_by_platform.get(p_str, [])) & window.all_14_dates
        valid = grp[~grp["is_ad_missing"]]
        rg, pg = valid[valid["date"].isin(window.recent_dates)], valid[valid["date"].isin(window.prev_dates)]
        rc, pc = int(rg["cost_jpy"].sum()), int(pg["cost_jpy"].sum())
        rcv, pcv = float(rg["platform_conversions"].sum()), float(pg["platform_conversions"].sum())
        if p_miss:
            cpa_m = _suspended_scalar(f"{p_str} に欠損日（{len(p_miss)}日）があるため比較保留")
        elif rg.empty or pg.empty:
            cpa_m = _suspended_scalar(f"{p_str} の実績が両期間で揃っていないため比較保留")
        else:
            r_cpa, p_cpa = safe_div(rc, rcv), safe_div(pc, pcv)
            cpa_m = (
                _suspended_scalar(f"{p_str} の媒体申告 CV が 0 のため CPA 比較保留")
                if (r_cpa is None or p_cpa is None)
                else _build_scalar_wow(r_cpa, p_cpa, 14)
            )
        items.append(PlatformWoWMetric(p_str, rc, pc, rcv, pcv, cpa_m))
    items.sort(key=lambda x: (-x.recent_cost_jpy, x.platform))
    return tuple(items)


def compute_term_wow(
    *,
    term_id: str,
    course_name: str,
    recruitment_start: str,
    recruitment_end: str,
    reference_date: str,
    source_max_dates: dict[str, str | None],
    apps_df: pd.DataFrame,
    dash_res: DashboardAnalysisResult,
) -> TermWoWResult:
    """単一募集回の O-2 前週比（wow_7d）を算出する。"""
    window = resolve_wow_window(recruitment_start, recruitment_end, reference_date)
    ads_stale = _check_source_freshness("ads", source_max_dates, window.eff_end)
    apps_wow = _compute_apps_wow(apps_df, window, source_max_dates)
    ga4_ov, channels = _compute_ga4_and_channel_wow(dash_res, window, source_max_dates, ads_stale)
    ads_ov, platforms = _compute_ads_and_platform_wow(dash_res, window, source_max_dates, ga4_ov.comparable_raw)
    return TermWoWResult(term_id, course_name, window, apps_wow, ga4_ov, ads_ov, channels, platforms)


def compute_overall_wow(
    active_term_wows: list[TermWoWResult],
    reference_date: str,
) -> OverallWoWResult:
    """募集中講座群から同一募集回集合による全体前週比（overall_wow_7d）を算出する。"""
    ref_dt = parse_ymd(reference_date)
    win = WoWWindow(
        eff_end=reference_date,
        recent_start=(ref_dt - timedelta(days=6)).strftime("%Y-%m-%d"),
        recent_end=reference_date,
        prev_start=(ref_dt - timedelta(days=13)).strftime("%Y-%m-%d"),
        prev_end=(ref_dt - timedelta(days=7)).strftime("%Y-%m-%d"),
        recent_dates=frozenset(date_range_set(ref_dt - timedelta(days=6), ref_dt)),
        prev_dates=frozenset(date_range_set(ref_dt - timedelta(days=13), ref_dt - timedelta(days=7))),
        has_full_14d=True,
    )
    apps_g = _aggregate_overall_apps(active_term_wows, win)
    ga4_g = _aggregate_overall_ga4(active_term_wows, win)
    ads_cost_g, ads_cpa_g = _aggregate_overall_ads(active_term_wows, win)
    return OverallWoWResult(len(active_term_wows), apps_g, ga4_g, ads_cost_g, ads_cpa_g)


def _aggregate_overall_apps(term_wows: list[TermWoWResult], win: WoWWindow) -> OverallWoWGroup:
    inc: list[str] = []
    exc: list[ExcludedTermInfo] = []
    r_sum = p_sum = 0.0
    for tw in term_wows:
        if tw.apps.comparable_raw and tw.apps.recent_value is not None and tw.apps.prev_value is not None:
            inc.append(tw.term_id)
            r_sum += tw.apps.recent_value
            p_sum += tw.apps.prev_value
        else:
            exc.append(ExcludedTermInfo(tw.term_id, tw.course_name, tw.apps.suspended_reason or "比較不能"))
    metric = (
        _build_scalar_wow(r_sum, p_sum, 14, zero_den_reason="対象講座合計の直前7日申込が0件のため変化率算出不可")
        if inc
        else _suspended_scalar("両期間比較可能な募集中講座が0件のため比較保留")
    )
    return OverallWoWGroup(tuple(inc), tuple(exc), win, metric, {})


def _aggregate_overall_ga4(term_wows: list[TermWoWResult], win: WoWWindow) -> OverallWoWGroup:
    inc: list[str] = []
    exc: list[ExcludedTermInfo] = []
    r_sess = p_sess = r_form = p_form = r_sub = p_sub = 0
    for tw in term_wows:
        if tw.ga4_overall.comparable_raw:
            inc.append(tw.term_id)
            r_sess += tw.ga4_overall.recent_sessions
            p_sess += tw.ga4_overall.prev_sessions
            r_form += tw.ga4_overall.recent_form_start
            p_form += tw.ga4_overall.prev_form_start
            r_sub += tw.ga4_overall.recent_submit
            p_sub += tw.ga4_overall.prev_submit
        else:
            exc.append(ExcludedTermInfo(tw.term_id, tw.course_name, tw.ga4_overall.suspended_reason or "比較不能"))
    if not inc:
        return OverallWoWGroup((), tuple(exc), win, _suspended_scalar("GA4 を両期間比較可能な募集中講座が0件のため比較保留"), {})
    sess_m = _build_scalar_wow(float(r_sess), float(p_sess), 14, zero_den_reason="対象講座合計の直前7日セッションが0のため変化率算出不可")
    rates = {
        "form_start_rate": _build_rate_wow(r_form, r_sess, p_form, p_sess, "全体フォーム遷移率"),
        "submit_completion_rate": _build_rate_wow(r_sub, r_form, p_sub, p_form, "全体申込完了率"),
    }
    return OverallWoWGroup(tuple(inc), tuple(exc), win, sess_m, rates)


def _aggregate_overall_ads(
    term_wows: list[TermWoWResult],
    win: WoWWindow,
) -> tuple[OverallWoWGroup, OverallWoWGroup]:
    inc_c: list[str] = []
    exc_c: list[ExcludedTermInfo] = []
    inc_p: list[str] = []
    exc_p: list[ExcludedTermInfo] = []
    rc_sum = pc_sum = r_cc = p_cc = r_cs = p_cs = 0
    for tw in term_wows:
        if tw.ads_overall.comparable_raw:
            inc_c.append(tw.term_id)
            rc_sum += tw.ads_overall.recent_cost_jpy
            pc_sum += tw.ads_overall.prev_cost_jpy
            if tw.ads_overall.paid_cpa.comparable_raw:
                inc_p.append(tw.term_id)
                r_cc += tw.ads_overall.recent_cost_jpy
                p_cc += tw.ads_overall.prev_cost_jpy
                r_cs += tw.ads_overall.recent_paid_submit
                p_cs += tw.ads_overall.prev_paid_submit
            else:
                exc_p.append(ExcludedTermInfo(tw.term_id, tw.course_name, tw.ads_overall.paid_cpa.suspended_reason or "CPA 比較不能"))
        else:
            reason = tw.ads_overall.suspended_reason or "広告比較不能"
            exc_c.append(ExcludedTermInfo(tw.term_id, tw.course_name, reason))
            exc_p.append(ExcludedTermInfo(tw.term_id, tw.course_name, reason))

    cost_m = (
        _build_scalar_wow(float(rc_sum), float(pc_sum), 14, zero_den_reason="直前7日広告費合計が¥0のため変化率算出不可")
        if inc_c
        else _suspended_scalar("広告費を両期間比較可能な募集中講座が0件のため比較保留")
    )
    if not inc_p:
        cpa_m = _suspended_scalar("有料 CPA を両期間比較可能な募集中講座が0件のため比較保留")
    else:
        r_cpa, p_cpa = safe_div(r_cc, r_cs), safe_div(p_cc, p_cs)
        cpa_m = (
            _suspended_scalar("対象講座合計の有料 GA4 本申込が0件のため CPA 比較保留")
            if (r_cpa is None or p_cpa is None)
            else _build_scalar_wow(r_cpa, p_cpa, 14)
        )
    return (
        OverallWoWGroup(tuple(inc_c), tuple(exc_c), win, cost_m, {}),
        OverallWoWGroup(tuple(inc_p), tuple(exc_p), win, cpa_m, {}),
    )
