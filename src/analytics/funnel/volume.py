"""ファネル分析（R-1）の入口ボリューム診断（量の視点：必要日次セッション数【推定値】＋完了回平均【参考値】）。"""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from src.analytics.channel_metrics import safe_div
from src.analytics.funnel.models import FunnelVolumeContext


def _compute_recent_7d_sessions(
    term_all_ch_daily_sessions_df: pd.DataFrame,
    reference_date: str,
    progress_row: pd.Series | None,
    term_recruitment_end: str | None,
) -> tuple[float | None, int, str]:
    """終点を min(recruitment_end, reference_date) に固定した暦日 7 日窓の日次セッション平均を算出する。"""
    eff_rec_end_str = term_recruitment_end
    if eff_rec_end_str is None and progress_row is not None:
        raw_rec_end = progress_row.get("recruitment_end")
        if raw_rec_end is not None and not pd.isna(raw_rec_end):
            eff_rec_end_str = str(raw_rec_end)
    window_end_str = (
        min(str(eff_rec_end_str), str(reference_date))
        if eff_rec_end_str
        else str(reference_date)
    )
    window_end_dt = datetime.strptime(window_end_str, "%Y-%m-%d").date()
    window_start_str = (window_end_dt - timedelta(days=6)).strftime("%Y-%m-%d")

    if term_all_ch_daily_sessions_df.empty:
        return None, 0, window_end_str

    rec_win = term_all_ch_daily_sessions_df[
        term_all_ch_daily_sessions_df["sessions"].notna()
        & (term_all_ch_daily_sessions_df["date"] >= window_start_str)
        & (term_all_ch_daily_sessions_df["date"] <= window_end_str)
    ]
    recent_7d_days = int(len(rec_win))
    recent_7d_sessions = (
        safe_div(float(rec_win["sessions"].sum()), recent_7d_days)
        if recent_7d_days > 0
        else None
    )
    return recent_7d_sessions, recent_7d_days, window_end_str


def _compute_completed_avg_daily_sessions(
    completed_overall_summaries_df: pd.DataFrame,
    term_id: str,
) -> tuple[float | None, int]:
    """完了済み他募集回の平均日次セッション数【参考値】と対象募集回数を返す。"""
    if completed_overall_summaries_df.empty:
        return None, 0
    valid_comp = completed_overall_summaries_df[
        (completed_overall_summaries_df["term_id"] != str(term_id))
        & (completed_overall_summaries_df["active_days"] > 0)
    ]
    if valid_comp.empty:
        return None, 0
    daily_means = valid_comp["sessions"].astype(float) / valid_comp["active_days"].astype(float)
    return float(daily_means.mean()), int(len(valid_comp))


def compute_funnel_volume_context(
    term_id: str,
    selected_period_total_sessions: int,
    selected_period_ga4_days: int,
    term_all_ch_daily_sessions_df: pd.DataFrame,
    term_overall_actual_cvr: float | None,
    progress_row: pd.Series | None,
    completed_overall_summaries_df: pd.DataFrame,
    reference_date: str,
    term_recruitment_end: str | None = None,
) -> FunnelVolumeContext:
    """入口ボリュームの診断指標（量の視点）を算出する。

    - 募集中講座の必要日次セッション数【推定値】＝ 必要日次申込数（M-3） ÷ 募集期間全体の実申込 CVR
    - 比較対象となる直近 7 日平均日次セッション数は必ず全チャネル合計で、
      終点を基準日（min(recruitment_end, reference_date)）に固定した 7 日窓 [終点-6日, 終点] で算出する。
      窓内の取得が 0 日なら過去の値で代替せず算出不可（None）とする。
    """
    sel_avg = safe_div(selected_period_total_sessions, selected_period_ga4_days)
    recent_7d_sessions, recent_7d_days, window_end_str = _compute_recent_7d_sessions(
        term_all_ch_daily_sessions_df, reference_date, progress_row, term_recruitment_end
    )
    completed_avg, completed_count = _compute_completed_avg_daily_sessions(
        completed_overall_summaries_df, term_id
    )

    is_active = False
    remaining_days: int | None = None
    req_daily_apps: float | None = None
    rec_7d_apps: float | None = None
    req_daily_sess: float | None = None
    sess_gap: float | None = None
    sess_suff: float | None = None

    if progress_row is not None:
        term_state = progress_row.get("term_state")
        if term_state is not None and not pd.isna(term_state):
            is_active = str(term_state) == "募集中"
        else:
            is_active = bool(progress_row.get("is_active", False))
        rem_val = progress_row.get("remaining_days")
        if rem_val is not None and not pd.isna(rem_val):
            remaining_days = int(rem_val)
        req_val = progress_row.get("required_daily_pace")
        if req_val is not None and not pd.isna(req_val):
            req_daily_apps = float(req_val)
        rec_app_val = progress_row.get("recent_7d_avg")
        if rec_app_val is not None and not pd.isna(rec_app_val):
            rec_7d_apps = float(rec_app_val)

        if is_active and req_daily_apps is not None:
            if req_daily_apps <= 0.0:
                req_daily_sess = 0.0
            elif term_overall_actual_cvr is not None and term_overall_actual_cvr > 0.0:
                req_daily_sess = req_daily_apps / term_overall_actual_cvr

            if req_daily_sess is not None and recent_7d_sessions is not None:
                sess_gap = recent_7d_sessions - req_daily_sess
                sess_suff = safe_div(recent_7d_sessions, req_daily_sess) if req_daily_sess > 0 else None

    return FunnelVolumeContext(
        term_id=str(term_id),
        is_active_term=is_active,
        selected_period_avg_daily_sessions=sel_avg,
        selected_period_active_days=int(selected_period_ga4_days),
        recent_7d_daily_sessions=recent_7d_sessions,
        recent_7d_days=recent_7d_days,
        remaining_days=remaining_days,
        required_daily_applications=req_daily_apps,
        recent_7d_daily_applications=rec_7d_apps,
        term_overall_actual_cvr=term_overall_actual_cvr,
        required_daily_sessions_estimate=req_daily_sess,
        daily_session_gap_estimate=sess_gap,
        daily_session_sufficiency_ratio=sess_suff,
        completed_avg_daily_sessions=completed_avg,
        completed_term_count=completed_count,
        recent_7d_window_end=window_end_str,
    )
