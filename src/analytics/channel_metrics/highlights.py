"""直近 7 日 vs その前 7 日（短期時は後半 vs 前半）の変化ハイライト算出ロジック。"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd

from src.analytics.channel_metrics.models import ChangeHighlightSummary, safe_div


def _resolve_comparison_windows(
    s_dt: date,
    e_dt: date,
    total_days: int,
) -> tuple[str, str, str, str, str]:
    """選択期間の前後比較ウィンドウ（recent / prev の開始・終了日とラベル）を返す。"""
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
    return rec_start, rec_end, prev_start, prev_end, comp_label


def _agg_ga4_window(
    df: pd.DataFrame,
    w_start: str,
    w_end: str,
) -> tuple[float | None, float | None, float | None]:
    """指定期間内の 1 日あたりセッション、フォーム遷移率、申込完了率を合算ベースで算出する。"""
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
    """指定期間内の有料全体主指標 CPA を欠損日両側除外・合算ベースで算出する。"""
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


def _build_highlight_headline(
    comp_label: str,
    sess_chg: float | None,
    form_diff: float | None,
    comp_diff: float | None,
    cpa_diff: float | None,
    cpa_chg: float | None,
) -> str:
    """事実ベースの注目メモを優先順位付きで生成する。"""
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
        return "注目ポイント：" + " ／ ".join(alerts)
    return f"{comp_label}で大きな悪化サインは検知されていません（中期の推移や特定期間イベントは下の 7 日ローリング合算グラフで確認できます）。"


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

    rec_start, rec_end, prev_start, prev_end, comp_label = _resolve_comparison_windows(
        s_dt, e_dt, total_days
    )

    if channel_daily_df.empty and paid_cpa_daily_df.empty:
        return ChangeHighlightSummary(
            available=False,
            comparison_label=f"{comp_label}（比較データ不足）",
            recent_range=f"{rec_start}〜{rec_end}",
            prev_range=f"{prev_start}〜{prev_end}",
            headline_note="選択条件に該当する有効データがないため、変化を比較できません。",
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

    headline = _build_highlight_headline(
        comp_label=comp_label,
        sess_chg=sess_chg,
        form_diff=form_diff,
        comp_diff=comp_diff,
        cpa_diff=cpa_diff,
        cpa_chg=cpa_chg,
    )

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
