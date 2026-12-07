"""選択期間内で ②申込完了率（7 日合算）が最も低かった 7 日間の事実メモ抽出ロジック。"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd

from src.analytics.channel_metrics import safe_div
from src.analytics.constants import FUNNEL_MIN_BENCHMARK_DENOMINATOR
from src.analytics.funnel.models import WorstRollingWindowFact


def _find_worst_7d_window_in_map(
    daily_map: dict[str, tuple[int, int]],
    start_bound: date,
    end_bound: date,
    min_active_days: int,
    min_form_start: int,
) -> tuple[float, str, str, int, int] | None:
    """連続暦日軸上の 7 日窓を走査し、完了率最小の窓情報を返す。"""
    best: tuple[float, str, str, int, int] | None = None
    cur_end = start_bound + timedelta(days=6)
    while cur_end <= end_bound:
        cur_start = cur_end - timedelta(days=6)
        active_cnt = 0
        f_sum = 0
        a_sum = 0
        for offset in range(7):
            d_str = (cur_start + timedelta(days=offset)).strftime("%Y-%m-%d")
            rec = daily_map.get(d_str)
            if rec is not None:
                active_cnt += 1
                f_sum += rec[0]
                a_sum += rec[1]
        if active_cnt >= min_active_days and f_sum >= min_form_start:
            rate = a_sum / float(f_sum)
            if best is None or rate < best[0]:
                best = (
                    rate,
                    cur_start.strftime("%Y-%m-%d"),
                    cur_end.strftime("%Y-%m-%d"),
                    f_sum,
                    a_sum,
                )
        cur_end += timedelta(days=1)
    return best


def find_lowest_completion_7d_window(
    channel_daily_df: pd.DataFrame,
    display_start_date: str,
    display_end_date: str | None = None,
    hide_unassigned: bool = True,
    min_form_start: int = FUNNEL_MIN_BENCHMARK_DENOMINATOR,
    min_active_days: int = 5,
) -> WorstRollingWindowFact:
    """選択期間内で ②申込完了率（7 日合算）が最も低かった 7 日間を事実として抽出する。"""
    if channel_daily_df.empty:
        return WorstRollingWindowFact(available=False, note="対象期間の GA4 データがありません。")

    work = channel_daily_df[channel_daily_df["date"] >= str(display_start_date)].copy()
    if display_end_date is not None:
        work = work[work["date"] <= str(display_end_date)].copy()
    if hide_unassigned and "Unassigned" in work["channel_group"].unique():
        non_u = work[work["channel_group"] != "Unassigned"]
        if not non_u.empty:
            work = non_u.copy()

    valid = work[work["sessions"].notna()]
    if valid.empty:
        return WorstRollingWindowFact(available=False, note="有効な GA4 データがありません。")

    daily = (
        valid.groupby("date", as_index=False)
        .agg(
            form_start=("form_start", "sum"),
            application_submit=("application_submit", "sum"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    if len(daily) < min_active_days:
        return WorstRollingWindowFact(
            available=False,
            note="7 日間ローリングの最低値を確認するには 7 日以上の期間を選択してください。",
        )

    period_avg = safe_div(float(daily["application_submit"].sum()), float(daily["form_start"].sum()))
    start_bound = datetime.strptime(str(display_start_date), "%Y-%m-%d").date()
    end_bound_str = display_end_date or str(daily["date"].iloc[-1])
    end_bound = datetime.strptime(str(end_bound_str), "%Y-%m-%d").date()
    if (end_bound - start_bound).days + 1 < 7:
        return WorstRollingWindowFact(
            available=False,
            note="7 日間ローリングの最低値を確認するには 7 日以上の期間を選択してください。",
        )

    daily_map: dict[str, tuple[int, int]] = {
        str(r.date): (int(r.form_start), int(r.application_submit))
        for r in daily.itertuples(index=False)
    }
    best = _find_worst_7d_window_in_map(
        daily_map, start_bound, end_bound, min_active_days, min_form_start
    )
    if best is None:
        return WorstRollingWindowFact(
            available=False,
            note="7 日以上の連続窓（または十分なフォーム遷移件数）がないため、最小 7 日間を算出していません。",
        )

    rate, w_start_str, w_end_str, f_sum, a_sum = best
    diff_pt = (rate - period_avg) if period_avg is not None else None
    avg_txt = (
        f"（期間平均 {period_avg * 100:.1f}% 比 {diff_pt * 100:+.1f}pt）"
        if (period_avg is not None and diff_pt is not None)
        else ""
    )
    note = (
        f"参考（事実）：選択期間内で ②申込完了率（7日合算）が最も低かった 7 日間は "
        f"{w_start_str}〜{w_end_str} の {rate * 100:.1f}%{avg_txt} "
        f"（フォーム遷移 {f_sum:,} 件 → GA4 本申込 {a_sum:,} 件）"
    )
    return WorstRollingWindowFact(
        available=True,
        window_start=w_start_str,
        window_end=w_end_str,
        completion_rate=rate,
        period_avg_rate=period_avg,
        diff_pt=diff_pt,
        form_start_sum=f_sum,
        submit_sum=a_sum,
        note=note,
    )
