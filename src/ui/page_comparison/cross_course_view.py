"""画面 4（R-3）前回募集回がない講座向けの他講座参考カーブ比較ビュー。"""

from __future__ import annotations

from typing import Callable

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.analytics.constants import (
    BADGE_ACTUAL,
    BADGE_AD_ACTUAL,
    BADGE_GA4,
    BADGE_REFERENCE_CROSS_COURSE,
    LABEL_MISSING,
)
from src.analytics.term_comparison import TermComparisonResult
from src.ui.components import (
    fmt_int,
    fmt_jpy,
    fmt_pct,
    fmt_signed_pct_pt,
    render_section_footer,
    render_section_header,
)


def _render_cross_course_summary_kpis(res: TermComparisonResult) -> None:
    """他講座参考ビューの現在実績 4 KPI メトリクスを描画する。"""
    cur = res.current
    cref = res.cross_course_ref
    assert cref is not None and cref.available

    snap = cref.cur_snapshot
    cur_apps_val = snap.cum_apps if snap is not None else None
    cur_sess_val = snap.cum_sessions if snap is not None else None
    cur_ad_cost_val = snap.cum_ad_cost if snap is not None else None
    cur_budget_util = snap.budget_utilization if snap is not None else None
    cur_ad_is_missing = snap.ad_cost_is_missing if snap is not None else cur.ad_cost_is_missing
    cur_ad_missing_days = snap.ad_missing_days if snap is not None else cur.ad_missing_days

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "現在達成率",
        fmt_pct(cref.cur_achievement_rate, 1, "未取得（—）"),
        delta=(
            fmt_signed_pct_pt(cref.diff_from_median_pt, 1)
            if cref.diff_from_median_pt is not None
            else None
        ),
        help=(
            f"申込実数 {fmt_int(cur_apps_val)} / 目標 {cur.target_applications:,} 件（経過 {cur.elapsed_ratio * 100:.1f}%・Day {cur.elapsed_days}/{cur.total_days}）。"
            f"同経過時点の標準進捗 S(p)：{fmt_pct(cref.ref_median_rate, 1)}（レンジ {fmt_pct(cref.ref_min_rate, 1)}〜{fmt_pct(cref.ref_max_rate, 1)}）。"
        ),
    )
    k2.metric(
        "標準ペース S(p)",
        fmt_pct(cref.ref_median_rate, 1),
        delta=f"経過 {cur.elapsed_ratio * 100:.1f}%",
        delta_color="off",
        help=(
            f"完了済み他講座 {len(cref.reference_term_ids)} 回について、各回の最終実申込数を 100% として正規化した"
            "累積申込シェアの中央値（目標進捗一覧と同一基準）【参考基準：他講座】。"
        ),
    )
    k3.metric(
        "累積セッション",
        "未取得（—）" if cur_sess_val is None else fmt_int(cur_sess_val),
        delta="GA4 合計",
        delta_color="off",
        help="全チャネル合計の累積セッション数（他講座とは目標規模が異なるため実績値のみ表示）。",
    )
    k4.metric(
        "累積広告費",
        LABEL_MISSING if cur_ad_is_missing or cur_ad_cost_val is None else fmt_jpy(cur_ad_cost_val),
        delta=(
            None
            if cur_ad_is_missing or cur_budget_util is None
            else f"予算消化 {fmt_pct(cur_budget_util, 1)}"
        ),
        delta_color="off",
        help=f"広告予算 {fmt_jpy(cur.ad_budget_jpy)} に対する累計実績。欠損 {cur_ad_missing_days} 日。",
    )


def _render_cross_course_summary_card(res: TermComparisonResult) -> None:
    """セクション 1：現在実績と他講座標準ペースとの立ち位置カードを描画する。"""
    cur = res.current
    cref = res.cross_course_ref
    assert cref is not None and cref.available

    with st.container(border=True, key="card_r3_cross_summary"):
        render_section_header(
            title=f"1. いまの立ち位置：他講座の標準ペースと比べてどうか？（{cur.course_name} / {cur.term_id}）",
            badges=[BADGE_ACTUAL, BADGE_REFERENCE_CROSS_COURSE, BADGE_GA4, BADGE_AD_ACTUAL],
            box_variant="actual",
        )
        st.info(
            f"**同一講座（{cur.course_name}）の前回の募集回はありません。**  \n"
            f"代わりに、完了済み他講座 **{len(cref.reference_term_ids)} 回**（`{', '.join(cref.reference_term_ids)}`）の "
            "**標準進捗カーブ S(p)**（各回の最終実申込数を 100% として正規化した時間配分中央値・目標進捗一覧と同一基準）を "
            "**【参考基準：他講座】** として経過割合揃えで表示しています。"
            "他講座の目標設定の甘辛さに左右されず「今期目標 100% に対する標準ペース」と比較できます（実申込数・セッション・広告費の他講座比較は行いません）。"
        )

        _render_cross_course_summary_kpis(res)

        render_section_footer(
            short_note=(
                f"対象：{cur.term_id}（{cur.recruitment_start}〜{cur.recruitment_end}・Day {cur.elapsed_days}/{cur.total_days}）。"
                "標準ペース S(p) は他講座の最終実申込数を 100% として正規化した時間配分中央値（画面 1 の目標進捗一覧と同一基準）です。"
            ),
            popover_label="❓ 補足",
            popover_md=(
                "- **なぜ最終実申込数で 100% 正規化するのか**：他講座の実績達成率（÷他講座目標）を基準にすると、他講座の目標設定が甘かった／厳しかった影響で基準線自体が歪みます。最終実申込数＝100% で正規化した時間配分カーブ S(p) を使うことで、「今期の目標 100% を達成するための標準ペース」と歪みなく比較でき、画面 1 の判定値とも一致します。\n"
                "- **この画面で分かること**：画面 1（目標進捗一覧）では現在時点の差しか見えませんが、下の軌跡グラフで「募集初動（Day 1〜10）から一貫して出遅れていたのか」「途中から急に失速したのか」をひと目で判別できます。"
            ),
        )


def _add_cross_course_upper_traces(fig: go.Figure, res: TermComparisonResult) -> None:
    """上段（最小〜最大レンジ帯・標準進捗カーブ S(p)・今期達成率・現在時点線）を追加する。"""
    cur = res.current
    cref = res.cross_course_ref
    assert cref is not None and cref.available
    cdf = cref.curve_df

    fig.add_trace(
        go.Scatter(
            x=cdf["ratio_pct"],
            y=cdf["ref_max"] * 100.0,
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=cdf["ratio_pct"],
            y=cdf["ref_min"] * 100.0,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(148, 163, 184, 0.22)",
            name=f"標準ペースレンジ（最小〜最大・他講座 {len(cref.reference_term_ids)} 回・最終100%正規化）",
            hovertemplate="経過 %{x:.0f}%<br>標準下限: %{y:.1f}%<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=cdf["ratio_pct"],
            y=cdf["ref_median"] * 100.0,
            mode="lines",
            name="標準進捗カーブ S(p)（最終100%正規化）【参考基準：他講座】",
            line=dict(color="#64748b", width=2.2, dash="dot"),
            hovertemplate="経過 %{x:.0f}%<br>標準 S(p): %{y:.1f}%<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=cdf["ratio_pct"],
            y=cdf["cur_ach"] * 100.0,
            mode="lines",
            name=f"今期：{cur.term_id}【申込システム実測】",
            line=dict(color="#0f172a", width=3.0),
            connectgaps=False,
            hovertemplate=f"今期 {cur.term_id}<br>経過 %{{x:.0f}}%<br>達成率: %{{y:.1f}}%<extra></extra>",
        ),
        row=1,
        col=1,
    )

    if cur.term_state == "募集中":
        now_pct = cur.elapsed_ratio * 100.0
        fig.add_vline(
            x=now_pct,
            line_dash="dot",
            line_color="#1d4ed8",
            line_width=1.5,
            annotation_text=f"現在 {now_pct:.1f}%",
            annotation_position="top right",
            annotation_font_size=11,
            annotation_font_color="#1d4ed8",
            annotation_bgcolor="rgba(255,255,255,0.88)",
            row=1,
            col=1,
        )
        fig.add_vline(x=now_pct, line_dash="dot", line_color="#1d4ed8", line_width=1.2, row=2, col=1)


def _build_cross_course_curve_figure(res: TermComparisonResult) -> go.Figure:
    """経過割合揃え達成率軌跡 vs 標準進捗カーブ S(p) の 2 段連動 Figure を構築する。"""
    cref = res.cross_course_ref
    assert cref is not None and cref.available
    cdf = cref.curve_df

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.11,
        row_heights=[0.66, 0.34],
        subplot_titles=(
            "今期の目標達成率【申込システム実測】 vs 標準進捗カーブ S(p)（他講座・最終100%正規化）【参考基準】",
            "標準進捗カーブ S(p) との差（pt：プラス＝標準ペース超え／マイナス＝標準ペース未満）",
        ),
    )

    _add_cross_course_upper_traces(fig, res)

    diff_vals = cdf["diff_pt"] * 100.0
    bar_cols = ["#dc2626" if (pd.notna(v) and float(v) < 0) else "#2563eb" for v in diff_vals]
    fig.add_trace(
        go.Bar(
            x=cdf["ratio_pct"],
            y=diff_vals,
            marker_color=bar_cols,
            opacity=0.80,
            showlegend=False,
            hovertemplate="経過 %{x:.0f}%<br>他講座中央比: %{y:+.1f}pt<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0, line_color="#475569", line_width=1.0, row=2, col=1)

    fig.update_yaxes(title_text="達成率 / 標準 S(p)（%）", gridcolor="#e2e8f0", row=1, col=1)
    fig.update_yaxes(title_text="標準 S(p) 差（pt）", gridcolor="#e2e8f0", row=2, col=1)
    fig.update_xaxes(title_text="募集期間の経過割合（%）", range=[0, 102], gridcolor="#e2e8f0", row=2, col=1)
    fig.update_layout(
        height=500,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.13, xanchor="center", x=0.5),
        margin=dict(t=42, b=66, l=56, r=24),
    )
    return fig


def _render_cross_course_chart_card(
    res: TermComparisonResult,
    on_open_dashboard: Callable[[str], None],
    on_open_funnel: Callable[[str], None],
) -> None:
    """セクション 2：経過割合揃え達成率軌跡カードおよび詳細画面導線を描画する。"""
    cur = res.current
    cref = res.cross_course_ref
    assert cref is not None and cref.available

    with st.container(border=True, key="card_r3_cross_chart"):
        render_section_header(
            title=f"2. 初動から遅れていたか、途中から失速したか？（経過割合揃え｜{cur.term_id} vs 標準ペース S(p)）",
            badges=[BADGE_ACTUAL, BADGE_REFERENCE_CROSS_COURSE],
            box_variant="ga4",
        )

        fig = _build_cross_course_curve_figure(res)
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False})

        # 次の深掘り導線
        b1, b2 = st.columns(2)
        with b1:
            if st.button(
                f"📈 {cur.term_id} チャネル別・広告費 →",
                key=f"r3_cross_go_dash_{cur.term_id}",
                width="stretch",
            ):
                on_open_dashboard(cur.term_id)
                st.rerun()
        with b2:
            if st.button(
                f"🔍 {cur.term_id} ファネル分析 →",
                key=f"r3_cross_go_funnel_{cur.term_id}",
                width="stretch",
            ):
                on_open_funnel(cur.term_id)
                st.rerun()

        render_section_footer(
            short_note=(
                f"参考母集団：同一講座を除く完了済み他講座 {len(cref.reference_term_ids)} 回"
                f"（{', '.join(cref.reference_term_ids)}・最終100%正規化）。"
                "経過割合軸の今期線は連続取得区間のみ線形補間し、欠損日区間は空白表示します。"
            ),
        )


def _render_cross_course_reference_view(
    res: TermComparisonResult,
    on_open_dashboard: Callable[[str], None],
    on_open_funnel: Callable[[str], None],
) -> None:
    """前回回なし講座（C-2026 / D-2026A / E-2027S 等）向けの他講座参考カーブ比較ビュー。"""
    cref = res.cross_course_ref
    assert cref is not None and cref.available
    _render_cross_course_summary_card(res)
    _render_cross_course_chart_card(res, on_open_dashboard, on_open_funnel)
