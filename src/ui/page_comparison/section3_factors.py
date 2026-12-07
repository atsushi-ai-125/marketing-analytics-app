"""画面 4（R-3）セクション 3：なぜ差がついたか？（集客量・申込率・広告費の要因比較＋導線）。"""

from __future__ import annotations

from typing import Callable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics.constants import (
    BADGE_ACTUAL_X_GA4,
    BADGE_AD_ACTUAL,
    BADGE_GA4,
)
from src.analytics.term_comparison import TermComparisonResult
from src.ui.components import (
    render_section_footer,
    render_section_header,
)
from src.ui.page_comparison.helpers import _build_factor_comparison_table


def _build_cumulative_sessions_figure(
    df_day: pd.DataFrame,
    cur_term_id: str,
    prev_term_id: str,
) -> go.Figure:
    """累積セッション推移の前回比較 Figure を構築する。"""
    fig_s = go.Figure()
    fig_s.add_trace(
        go.Scatter(
            x=df_day["day"],
            y=df_day["prev_cum_sessions"],
            mode="lines",
            name=f"前回：{prev_term_id}",
            line=dict(color="#64748b", width=2.0, dash="dash"),
            connectgaps=False,
            hovertemplate=f"前回 {prev_term_id}<br>Day %{{x}}<br>%{{y:,.0f}}<extra></extra>",
        )
    )
    fig_s.add_trace(
        go.Scatter(
            x=df_day["day"],
            y=df_day["cur_cum_sessions"],
            mode="lines",
            name=f"今期：{cur_term_id}",
            line=dict(color="#0f172a", width=2.8),
            connectgaps=False,
            hovertemplate=f"今期 {cur_term_id}<br>Day %{{x}}<br>%{{y:,.0f}}<extra></extra>",
        )
    )
    fig_s.update_layout(
        title=dict(text="集客量：累積セッション推移【GA4計測値】", x=0.0, font=dict(size=14)),
        xaxis_title="経過日数（Day）",
        yaxis_title="累積セッション数",
        height=340,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.27, xanchor="center", x=0.5),
        margin=dict(t=42, b=82, l=56, r=16),
    )
    return fig_s


def _build_cumulative_ad_cost_figure(
    df_day: pd.DataFrame,
    cur_term_id: str,
    prev_term_id: str,
    cur_ad_missing_day_numbers: list[int],
) -> go.Figure:
    """累積広告費推移の前回比較 Figure（欠損日縦点線つき）を構築する。"""
    fig_a = go.Figure()
    fig_a.add_trace(
        go.Scatter(
            x=df_day["day"],
            y=df_day["prev_cum_ad_cost"],
            mode="lines",
            name=f"前回：{prev_term_id}",
            line=dict(color="#64748b", width=2.0, dash="dash"),
            connectgaps=False,
            hovertemplate=f"前回 {prev_term_id}<br>Day %{{x}}<br>¥%{{y:,.0f}}<extra></extra>",
        )
    )
    fig_a.add_trace(
        go.Scatter(
            x=df_day["day"],
            y=df_day["cur_cum_ad_cost"],
            mode="lines",
            name=f"今期：{cur_term_id}",
            line=dict(color="#0f172a", width=2.8),
            connectgaps=False,
            hovertemplate=f"今期 {cur_term_id}<br>Day %{{x}}<br>¥%{{y:,.0f}}<extra></extra>",
        )
    )
    # 広告欠損日がある場合は細い灰色点線で明示（0 補完しない）
    for idx_m, m_day in enumerate(cur_ad_missing_day_numbers[:3]):
        fig_a.add_vline(
            x=m_day,
            line_dash="dot",
            line_color="#94a3b8",
            line_width=1.2,
            annotation_text="今期欠損" if idx_m == 0 else None,
            annotation_position="top right",
            annotation_font_size=10,
            annotation_font_color="#475569",
            annotation_bgcolor="rgba(255,255,255,0.88)",
        )
    fig_a.update_layout(
        title=dict(text="投入コスト：累積広告費推移【広告実測】", x=0.0, font=dict(size=14)),
        xaxis_title="経過日数（Day）",
        yaxis_title="累積広告費（円）",
        height=340,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.27, xanchor="center", x=0.5),
        margin=dict(t=42, b=82, l=66, r=16),
    )
    return fig_a


def _render_factor_summary_tables(res: TermComparisonResult) -> None:
    """同経過時点（および終了回の最終実績タブ）の要因比較表を描画する。"""
    cur = res.current
    prev = res.previous
    assert prev is not None
    if res.common_snapshot is None:
        return

    cur_lbl = f"今期 ({cur.term_id})"
    prev_lbl = f"前回 ({prev.term_id})"
    if res.final_snapshot is not None:
        t_common, t_final = st.tabs(
            [
                f"同経過時点（Day {res.common_day}）で比較",
                f"最終実績（締切時：今期 {cur.total_days}日 vs 前回 {prev.total_days}日）で比較",
            ]
        )
        with t_common:
            st.dataframe(
                _build_factor_comparison_table(res.common_snapshot, cur_label=cur_lbl, prev_label=prev_lbl),
                width="stretch",
                hide_index=True,
            )
        with t_final:
            st.dataframe(
                _build_factor_comparison_table(res.final_snapshot, cur_label=cur_lbl, prev_label=prev_lbl),
                width="stretch",
                hide_index=True,
            )
    else:
        st.dataframe(
            _build_factor_comparison_table(res.common_snapshot, cur_label=cur_lbl, prev_label=prev_lbl),
            width="stretch",
            hide_index=True,
        )


def _render_section3_action_buttons(
    term_id: str,
    on_open_dashboard: Callable[[str], None],
    on_open_funnel: Callable[[str], None],
) -> None:
    """詳細画面（チャネル別ダッシュボード／ファネル分析）への遷移ボタンを描画する。"""
    st.markdown("")
    b1, b2 = st.columns(2)
    with b1:
        if st.button(
            f"📈 {term_id} チャネル別・広告 CPA →",
            key=f"r3_go_dash_{term_id}",
            width="stretch",
        ):
            on_open_dashboard(term_id)
            st.rerun()
    with b2:
        if st.button(
            f"🔍 {term_id} ファネル分析（申込率） →",
            key=f"r3_go_funnel_{term_id}",
            width="stretch",
        ):
            on_open_funnel(term_id)
            st.rerun()


@st.fragment
def _render_section3_factor_breakdown(
    res: TermComparisonResult,
    on_open_dashboard: Callable[[str], None],
    on_open_funnel: Callable[[str], None],
) -> None:
    """セクション 3：なぜ差がついたか？（集客量・申込率・広告費の前回比較＋詳細画面導線）。"""
    cur = res.current
    prev = res.previous
    assert prev is not None

    render_section_header(
        title=f"3. なぜ差がついたか？（集客量・申込率・広告費の比較｜{cur.term_id} vs {prev.term_id}）",
        badges=[BADGE_GA4, BADGE_ACTUAL_X_GA4, BADGE_AD_ACTUAL],
        box_variant="ga4",
    )

    df_day = res.aligned_by_day_df
    if not df_day.empty:
        col_sess, col_ad = st.columns(2)
        with col_sess:
            fig_s = _build_cumulative_sessions_figure(df_day, cur.term_id, prev.term_id)
            st.plotly_chart(fig_s, width="stretch", config={"displaylogo": False})
        with col_ad:
            fig_a = _build_cumulative_ad_cost_figure(
                df_day, cur.term_id, prev.term_id, cur.ad_missing_day_numbers
            )
            st.plotly_chart(fig_a, width="stretch", config={"displaylogo": False})

    _render_factor_summary_tables(res)
    _render_section3_action_buttons(cur.term_id, on_open_dashboard, on_open_funnel)

    render_section_footer(
        short_note=(
            "全体実申込 CVR＝申込システム実数 ÷ GA4 合計セッション（両データ共通日のみ照合）。"
            "広告欠損日は 0 補完せず途切れ表示・欠損日数を明記しています。"
        ),
        popover_label="❓ 補足",
        popover_md=(
            "- **申込↓・セッション並み・CVR↓ の場合**（例：`A-2026A`）：集客ではなく LP〜フォームの申込率低下が主因です。「🔍 ファネル分析」で①フォーム遷移率・②申込完了率の急落時期を確認してください。\n"
            "- **申込は堅調・広告費が大きく↑ の場合**（例：`B-2026A`）：広告単価（CPC/CPA）高騰の可能性が高いです。「📈 チャネル別ダッシュボード」で媒体別 CPA を確認してください。\n"
            "- **セッション↓・CVR 並み の場合**：集客ボリューム不足が主因です。広告予算消化と流入チャネル配分を確認してください。"
        ),
    )
