"""画面 2（M-2）直近の変化チェック（ミニ診断サマリー）の描画。"""

from __future__ import annotations

import streamlit as st

from src.analytics.channel_metrics import (
    ChangeHighlightSummary,
    DashboardAnalysisResult,
    compute_change_highlights,
)
from src.analytics.constants import (
    BADGE_CPA_GA4,
    BADGE_GA4,
    LABEL_NOT_CALCULABLE,
)
from src.ui.components import (
    fmt_float,
    fmt_jpy,
    fmt_pct,
    fmt_signed_pct_pt,
    render_conclusion_banner,
    render_section_footer,
    render_section_header,
)


def _render_highlight_metrics(hl: ChangeHighlightSummary) -> None:
    """直近変化チェックの 4 KPI メトリクスカードを描画する。"""
    h1, h2, h3, h4 = st.columns(4)
    sess_delta = (
        f"{hl.sessions_change_pct * 100:+.1f}%"
        if hl.sessions_change_pct is not None
        else None
    )
    h1.metric(
        "1日平均セッション",
        fmt_float(hl.recent_daily_sessions, 1, " /日"),
        delta=sess_delta,
        help=f"比較元（{hl.prev_range}）：{fmt_float(hl.prev_daily_sessions, 1, ' /日')}",
    )
    h2.metric(
        "① フォーム遷移率",
        fmt_pct(hl.recent_form_start_rate, 2, LABEL_NOT_CALCULABLE),
        delta=fmt_signed_pct_pt(hl.form_start_rate_diff_pt, 1)
        if hl.form_start_rate_diff_pt is not None
        else None,
        help=f"比較元（{hl.prev_range}）：{fmt_pct(hl.prev_form_start_rate, 2, LABEL_NOT_CALCULABLE)}",
    )
    h3.metric(
        "② 申込完了率",
        fmt_pct(hl.recent_submit_completion_rate, 2, LABEL_NOT_CALCULABLE),
        delta=fmt_signed_pct_pt(hl.submit_completion_rate_diff_pt, 1)
        if hl.submit_completion_rate_diff_pt is not None
        else None,
        help=f"比較元（{hl.prev_range}）：{fmt_pct(hl.prev_submit_completion_rate, 2, LABEL_NOT_CALCULABLE)}",
    )
    cpa_delta = (
        f"{hl.paid_cpa_diff_jpy:+,.0f}円 ({hl.paid_cpa_change_pct * 100:+.1f}%)"
        if hl.paid_cpa_diff_jpy is not None and hl.paid_cpa_change_pct is not None
        else None
    )
    h4.metric(
        "有料全体 主指標 CPA",
        fmt_jpy(hl.recent_paid_cpa, LABEL_NOT_CALCULABLE),
        delta=cpa_delta,
        delta_color="inverse",
        help=f"比較元（{hl.prev_range}）：{fmt_jpy(hl.prev_paid_cpa, LABEL_NOT_CALCULABLE)}（上昇は悪化・低下は改善）",
    )


def _render_change_highlights(
    res: DashboardAnalysisResult,
    course_name: str,
    start_date: str,
    end_date: str,
    selected_channels: list[str] | None = None,
) -> None:
    """選択期間内の直近変化から、最初に確認すべき箇所の当たりを付けるミニ診断カード。"""
    hl = compute_change_highlights(
        channel_daily_df=res.channel_daily_df,
        paid_cpa_daily_df=res.paid_cpa_daily_df,
        start_date=start_date,
        end_date=end_date,
        selected_channels=selected_channels,
    )
    render_section_header(
        title=f"2. 直近の変化チェック（{hl.comparison_label}｜{course_name}）",
        badges=[BADGE_GA4, BADGE_CPA_GA4],
        box_variant="ga4",
    )
    if not hl.available:
        st.caption(hl.headline_note)
        return

    comparable_map = [
        ("セッション", hl.sessions_change_pct is not None),
        ("①遷移率", hl.form_start_rate_diff_pt is not None),
        ("②完了率", hl.submit_completion_rate_diff_pt is not None),
        ("有料CPA", hl.paid_cpa_change_pct is not None),
    ]
    comp_ok_names = [name for name, ok in comparable_map if ok]
    comp_na_names = [name for name, ok in comparable_map if not ok]
    scope_suffix = (
        f"（比較済み：{'・'.join(comp_ok_names)} ／ 比較不可・対象外：{'・'.join(comp_na_names)}）"
        if comp_na_names
        else ""
    )

    if hl.headline_note.startswith("注目ポイント："):
        render_conclusion_banner(
            level="warning",
            headline=f"🟡 {hl.headline_note}",
            detail=f"比較期間：{hl.recent_range} vs {hl.prev_range}{scope_suffix}",
        )
    else:
        render_conclusion_banner(
            level="ok",
            headline=f"🟢 {hl.comparison_label}の比較可能指標で大きな悪化サインは検知されていません",
            detail=f"比較期間：{hl.recent_range} vs {hl.prev_range}{scope_suffix}",
        )

    _render_highlight_metrics(hl)

    render_section_footer(
        short_note=f"比較期間：{hl.recent_range} vs {hl.prev_range}｜率は合計分子÷合計分母、CPA は欠損日両側除外",
        popover_label="❓ 判定基準",
        popover_md=(
            "- **注目ポイントの目安**：②申込完了率 -3.0pt 以下、①フォーム遷移率 -2.0pt 以下、有料 CPA +20% 以上、日次セッション -15% 以下の変化を自動ハイライトします。\n"
            "- **注意点**：直近 7 日間と直前 7 日間の比較のため、募集期間の中盤に起きた過去イベントは下の 7 日ローリンググラフで確認します。"
        ),
    )
