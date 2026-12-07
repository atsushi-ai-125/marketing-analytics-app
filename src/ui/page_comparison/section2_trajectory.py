"""画面 4（R-3）セクション 2：いつ差がつき始めたか？（経過揃え累積カーブ＋累積差の 2 段連動グラフ）。"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.analytics.constants import (
    BADGE_ACTUAL,
    COMPARE_AXIS_DAYS,
    COMPARE_AXIS_LABELS,
    COMPARE_AXIS_RATIO,
    COMPARE_METRIC_ACHIEVEMENT,
    COMPARE_METRIC_APPS,
    COMPARE_METRIC_LABELS,
)
from src.analytics.term_comparison import TermComparisonResult
from src.ui.components import (
    fmt_signed_int,
    render_section_footer,
    render_section_header,
)


def _should_show_drop_band(res: TermComparisonResult, is_ratio: bool) -> bool:
    """経過日数モードで顕著な悪化 5 日間ハイライト帯を表示すべきか判定する。"""
    drop = res.largest_drop
    return bool(
        not is_ratio
        and drop.available
        and drop.delta_diff_apps is not None
        and drop.delta_diff_apps <= -150
        and res.common_snapshot is not None
        and res.common_snapshot.prev.cum_apps
        and abs(drop.delta_diff_apps) / res.common_snapshot.prev.cum_apps >= 0.02
    )


def _add_upper_trajectory_markers(
    fig: go.Figure,
    res: TermComparisonResult,
    is_ach: bool,
    is_ratio: bool,
) -> None:
    """目標 100% 線および募集中講座の現在時点ラインを Figure に追加する。"""
    cur = res.current
    if is_ach:
        fig.add_hline(
            y=100.0,
            line_dash="dot",
            line_color="#94a3b8",
            line_width=1.2,
            annotation_text="目標 100%",
            annotation_position="top left",
            annotation_font_size=11,
            annotation_font_color="#475569",
            annotation_bgcolor="rgba(255,255,255,0.88)",
            row=1,
            col=1,
        )

    # 募集中なら現在時点マーカーを縦点線で表示し、「この先（締切まで）の前回推移」を明示
    if cur.term_state == "募集中" and cur.elapsed_days > 0:
        now_x = cur.elapsed_ratio * 100.0 if is_ratio else cur.elapsed_days
        now_lbl = f"現在 {cur.elapsed_ratio * 100:.1f}%" if is_ratio else f"現在 Day {cur.elapsed_days}"
        fig.add_vline(
            x=now_x,
            line_dash="dot",
            line_color="#1d4ed8",
            line_width=1.5,
            annotation_text=now_lbl,
            annotation_position="top right",
            annotation_font_size=11,
            annotation_font_color="#1d4ed8",
            annotation_bgcolor="rgba(255,255,255,0.88)",
            row=1,
            col=1,
        )
        fig.add_vline(x=now_x, line_dash="dot", line_color="#1d4ed8", line_width=1.2, row=2, col=1)


def _add_drop_band_vrects(
    fig: go.Figure,
    res: TermComparisonResult,
    show_drop_band: bool,
) -> None:
    """最大悪化 5 日間ハイライト帯を上段・下段に追加する。"""
    drop = res.largest_drop
    if show_drop_band and drop.start_day is not None and drop.end_day is not None:
        fig.add_vrect(
            x0=drop.start_day - 0.4,
            x1=drop.end_day + 0.4,
            fillcolor="rgba(217, 119, 6, 0.14)",
            line_width=1,
            line_dash="dot",
            line_color="#d97706",
            annotation_text=f"最大悪化 Day {drop.start_day}〜{drop.end_day}",
            annotation_position="top left",
            annotation_font_size=11,
            annotation_font_color="#92400e",
            annotation_bgcolor="rgba(255,255,255,0.88)",
            row=1,
            col=1,
        )
        fig.add_vrect(
            x0=drop.start_day - 0.4,
            x1=drop.end_day + 0.4,
            fillcolor="rgba(217, 119, 6, 0.14)",
            line_width=1,
            line_dash="dot",
            line_color="#d97706",
            row=2,
            col=1,
        )


def _extract_trajectory_series(
    res: TermComparisonResult,
    is_ach: bool,
    is_ratio: bool,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, str, str, str, str, str]:
    """選択された縦軸・横軸モードに応じた系列データと軸ラベル・ホバー書式を返す。"""
    df = res.aligned_by_ratio_df if is_ratio else res.aligned_by_day_df
    x_vals = df["ratio_pct"] if is_ratio else df["day"]
    x_title = "募集期間の経過割合（%）" if is_ratio else "募集開始からの経過日数（Day）"

    if is_ach:
        return (
            x_vals,
            df["cur_ach"] * 100.0,
            df["prev_ach"] * 100.0,
            df["diff_ach_pt"] * 100.0,
            x_title,
            "目標達成率（%）",
            "前回差（pt）",
            "%{y:.1f}%",
            "%{y:+.1f}pt",
        )
    return (
        x_vals,
        df["cur_cum_apps"],
        df["prev_cum_apps"],
        df["diff_cum_apps"],
        x_title,
        "累積申込数（件）",
        "累積差（件）",
        "%{y:,.0f} 件",
        "%{y:+,.0f} 件",
    )


def _configure_trajectory_layout(
    fig: go.Figure,
    x_title: str,
    y1_title: str,
    y2_title: str,
) -> None:
    """2 段連動推移グラフの軸タイトル・グリッド・余白を設定する。"""
    fig.update_yaxes(title_text=y1_title, gridcolor="#e2e8f0", row=1, col=1)
    fig.update_yaxes(title_text=y2_title, gridcolor="#e2e8f0", zeroline=True, row=2, col=1)
    fig.update_xaxes(title_text=x_title, gridcolor="#e2e8f0", row=2, col=1)
    fig.update_layout(
        height=520,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.13, xanchor="center", x=0.5),
        margin=dict(t=42, b=66, l=56, r=24),
    )


def _render_largest_drop_caption(res: TermComparisonResult, show_drop_band: bool) -> None:
    """顕著な悪化 5 日間の事実 1 行メモを描画する。"""
    drop = res.largest_drop
    if not (show_drop_band and drop.start_day is not None and drop.end_day is not None):
        return
    date_txt = (
        f"（今期 {drop.start_date_cur}〜{drop.end_date_cur}）"
        if drop.start_date_cur and drop.end_date_cur
        else ""
    )
    st.caption(
        f"📌 **差が最も開いた {drop.window_days} 日間（事実）**："
        f"Day {drop.start_day}〜{drop.end_day}{date_txt} に累積申込差が "
        f"{fmt_signed_int(drop.diff_before)} 件 → {fmt_signed_int(drop.diff_after)} 件"
        f"（**{fmt_signed_int(drop.delta_diff_apps)} 件悪化**）へ変化しています。"
    )


def _build_trajectory_figure(
    res: TermComparisonResult,
    metric_mode: str,
    is_ach: bool,
    is_ratio: bool,
    show_drop_band: bool,
) -> go.Figure:
    """累積推移比較（上段）＋累積差棒グラフ（下段）の 2 段連動 Figure を構築する。"""
    cur = res.current
    prev = res.previous
    assert prev is not None
    x_vals, y_cur, y_prev, y_diff, x_title, y1_title, y2_title, val_fmt_hover, diff_fmt_hover = (
        _extract_trajectory_series(res, is_ach=is_ach, is_ratio=is_ratio)
    )
    x_hover = "経過 %{x:.0f}%" if is_ratio else "Day %{x}"

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.66, 0.34],
        subplot_titles=(
            f"累積推移の比較（{COMPARE_METRIC_LABELS[metric_mode]}）",
            "累積差の推移（今期 − 前回：プラス＝前回超え／マイナス＝前回未満）",
        ),
    )

    # 上段：前回（スレート破線）→ 今期（濃紺太実線）の順に描画
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=y_prev,
            mode="lines",
            name=f"前回：{prev.term_id}（{prev.total_days}日・目標 {prev.target_applications:,}）",
            line=dict(color="#64748b", width=2.2, dash="dash"),
            connectgaps=False,
            hovertemplate=f"前回 {prev.term_id}<br>{x_hover}<br>{val_fmt_hover}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=y_cur,
            mode="lines",
            name=f"今期：{cur.term_id}（{cur.total_days}日・目標 {cur.target_applications:,}）",
            line=dict(color="#0f172a", width=3.0),
            connectgaps=False,
            hovertemplate=f"今期 {cur.term_id}<br>{x_hover}<br>{val_fmt_hover}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    _add_upper_trajectory_markers(fig, res, is_ach=is_ach, is_ratio=is_ratio)

    # 下段：累積差（プラス＝落ち着いた青、マイナス＝赤）
    diff_colors = ["#dc2626" if (pd.notna(v) and float(v) < 0) else "#2563eb" for v in y_diff]
    fig.add_trace(
        go.Bar(
            x=x_vals,
            y=y_diff,
            name="今期 − 前回",
            marker_color=diff_colors,
            opacity=0.82,
            showlegend=False,
            hovertemplate=f"{x_hover}<br>前回差: {diff_fmt_hover}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0, line_color="#475569", line_width=1.0, row=2, col=1)

    _add_drop_band_vrects(fig, res, show_drop_band=show_drop_band)
    _configure_trajectory_layout(fig, x_title=x_title, y1_title=y1_title, y2_title=y2_title)
    return fig


@st.fragment
def _render_section2_trajectory_fragment(res: TermComparisonResult) -> None:
    """セクション 2：いつ差がつき始めたか？（経過揃え累積カーブ＋累積差の 2 段連動グラフ）。"""
    cur = res.current
    prev = res.previous
    assert prev is not None

    render_section_header(
        title=f"2. いつ差がつき始めたか？（{cur.course_name}｜{cur.term_id} vs 前回 {prev.term_id}）",
        badges=[BADGE_ACTUAL],
        box_variant="actual",
    )

    if res.aligned_by_day_df.empty:
        st.info("比較できる経過日次データがまだありません。")
        return

    c_metric, c_axis = st.columns([1, 1])
    with c_metric:
        metric_mode = st.radio(
            "表示指標（縦軸）",
            options=[COMPARE_METRIC_APPS, COMPARE_METRIC_ACHIEVEMENT],
            format_func=lambda m: COMPARE_METRIC_LABELS[m],
            horizontal=True,
            key=f"r3_metric_radio_{cur.term_id}_{prev.term_id}",
        )
    with c_axis:
        axis_mode = st.radio(
            "横軸の揃え方",
            options=[COMPARE_AXIS_DAYS, COMPARE_AXIS_RATIO],
            format_func=lambda a: COMPARE_AXIS_LABELS[a],
            horizontal=True,
            key=f"r3_axis_radio_{cur.term_id}_{prev.term_id}",
        )

    # 募集日数が異なる 2 回を経過日数で見ている場合のみ親切ガイドを表示
    if axis_mode == COMPARE_AXIS_DAYS and res.total_days_diff != 0:
        st.caption(
            f"💡 総募集日数が **{abs(res.total_days_diff)} 日** 異なります（今期 {cur.total_days} 日 vs 前回 {prev.total_days} 日）。"
            "終盤の締切ラッシュの位置を揃えて比べる場合は、上の横軸を **「経過割合（0%〜100%）」** に切り替えてください。"
        )

    is_ach = metric_mode == COMPARE_METRIC_ACHIEVEMENT
    is_ratio = axis_mode == COMPARE_AXIS_RATIO
    show_drop_band = _should_show_drop_band(res, is_ratio=is_ratio)
    fig = _build_trajectory_figure(
        res, metric_mode=metric_mode, is_ach=is_ach, is_ratio=is_ratio, show_drop_band=show_drop_band
    )
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})

    _render_largest_drop_caption(res, show_drop_band=show_drop_band)

    ratio_interp_note = (
        " 経過割合（0%〜100%）表示では連続して取得済みの暦日区間を線形補間しています（欠損日を含む区間は補間せず空白表示）。"
        if is_ratio
        else ""
    )
    render_section_footer(
        short_note=(
            "上段＝申込システム確定実数の累積推移（今期＝濃紺実線／前回＝グレー破線）、"
            "下段＝同経過時点の累積差（今期 − 前回）。開始曜日の違いによる日次ノイズを避けるため累積差を表示しています。"
            + ratio_interp_note
        ),
        popover_label="❓ 見方",
        popover_md=(
            "- **なぜ「累積差」を下段に出すのか**：今期と前回は募集開始の曜日が異なるため、日次単体の差は週末の落ち込みで激しく上下します。累積差を見ることで、特定期間の急落（下向きの段差）や継続的なペース差（右肩下がりの傾き）だけを明確に捉えられます。\n"
            "- **経過日数 vs 経過割合**：同じ経過日数（Day 1〜N）で比べるのが基本ですが、募集日数が異なる 2 回（例：66 日 vs 69 日）の終盤は締切直前ラッシュの位置がズレるため、「経過割合（0%〜100%）」へ切り替えると位相を揃えて比較できます。経過割合軸では連続して取得済みの暦日区間を線形補間し、欠損日を含む区間は補間せず空白として表示します。\n"
            "- **募集中講座の場合**：今期の線は現在日までで止まりますが、前回の線は締切日まで表示されるため、残り期間の駆け込み規模の目安になります。"
        ),
    )
