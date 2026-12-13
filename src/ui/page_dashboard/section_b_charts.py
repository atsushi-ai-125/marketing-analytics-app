"""画面 2（M-2）セクション B の Plotly グラフ描画フラグメント（アクセス数・3 段階 CVR）。"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics.channel_metrics import build_channel_series_by_granularity
from src.analytics.constants import (
    ALL_KNOWN_CHANNELS,
    BADGE_GA4,
    CHANNEL_COLOR_MAP,
    GRANULARITY_ROLLING_7D,
    GRANULARITY_WEEKLY,
)
from src.ui.components import granularity_suffix, has_isolated_valid_point
from src.ui.page_dashboard.helpers import _split_contiguous_valid_segments


def _order_channels_for_plot(series_df: pd.DataFrame) -> list[str]:
    """チャネルを既知チャネル順＋未知チャネル辞書順で並べる。"""
    unique_ch = set(series_df["channel_group"].unique())
    return [ch for ch in ALL_KNOWN_CHANNELS if ch in unique_ch] + [
        ch for ch in sorted(unique_ch) if ch not in ALL_KNOWN_CHANNELS
    ]


def _build_sessions_figure(
    sess_series: pd.DataFrame,
    sess_mode: str,
    granularity: str,
) -> go.Figure:
    """アクセス数推移（積み上げ面／チャネル別折れ線）の Plotly Figure を構築する。"""
    sess_y_label = (
        "週次合計セッション数"
        if granularity == GRANULARITY_WEEKLY
        else ("1日平均セッション数（7日窓）" if granularity == GRANULARITY_ROLLING_7D else "セッション数 (LP到達)")
    )
    sess_title = (
        f"流入チャネル別 アクセス数（セッション数）推移{granularity_suffix(granularity, is_sessions=True)} {BADGE_GA4}"
    )
    ordered_channels = _order_channels_for_plot(sess_series)
    fig_sess = go.Figure()

    if sess_mode.startswith("積み上げ面"):
        for ch in ordered_channels:
            sub = sess_series[sess_series["channel_group"] == ch].sort_values("date")
            color = CHANNEL_COLOR_MAP.get(ch, "#64748b")
            segments = _split_contiguous_valid_segments(sub, "sessions")
            for seg_idx, seg in enumerate(segments):
                seg_mode = "lines+markers" if len(seg) == 1 else "lines"
                fig_sess.add_trace(
                    go.Scatter(
                        x=seg["date"],
                        y=seg["sessions"],
                        mode=seg_mode,
                        name=ch,
                        legendgroup=ch,
                        showlegend=(seg_idx == 0),
                        stackgroup=f"seg_{seg_idx}",
                        line=dict(width=0.8, color=color),
                        fillcolor=color,
                        connectgaps=False,
                        hovertemplate=f"{ch}: %{{y:,.1f}}<extra></extra>"
                        if granularity == GRANULARITY_ROLLING_7D
                        else f"{ch}: %{{y:,.0f}}<extra></extra>",
                    )
                )
    else:
        for ch in ordered_channels:
            sub = sess_series[sess_series["channel_group"] == ch].sort_values("date")
            need_markers = (granularity == GRANULARITY_WEEKLY) or has_isolated_valid_point(sub["sessions"])
            fig_sess.add_trace(
                go.Scatter(
                    x=sub["date"],
                    y=sub["sessions"],
                    mode="lines+markers" if need_markers else "lines",
                    name=ch,
                    line=dict(color=CHANNEL_COLOR_MAP.get(ch, "#64748b"), width=2.0),
                    connectgaps=False,
                    hovertemplate=f"{ch}: %{{y:,.1f}}<extra></extra>"
                    if granularity == GRANULARITY_ROLLING_7D
                    else f"{ch}: %{{y:,.0f}}<extra></extra>",
                )
            )

    fig_sess.update_layout(
        title=dict(text=sess_title, x=0.0, xanchor="left"),
        xaxis_title="週開始日" if granularity == GRANULARITY_WEEKLY else None,
        yaxis_title=sess_y_label,
        hovermode="x unified",
        height=400,
        margin=dict(t=55, b=98, l=45, r=20),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.28 if granularity == GRANULARITY_WEEKLY else -0.22,
            xanchor="center",
            x=0.5,
            title_text="",
        ),
    )
    return fig_sess


@st.fragment
def _render_section_b_sessions_fragment(
    channel_daily_df: pd.DataFrame,
    granularity: str,
    display_start_date: str,
    gap_dates: list[str],
) -> None:
    """グラフ 1：流入チャネル別アクセス数（デフォルト：積み上げ面、任意で折れ線切替）。"""
    sess_mode = st.radio(
        "アクセス数グラフの表示形式",
        options=["積み上げ面（全体＋構成比・推奨）", "チャネル別折れ線"],
        horizontal=True,
        index=0,
        key="dashboard_sessions_chart_mode",
    )
    sess_series, _, _ = build_channel_series_by_granularity(
        channel_daily_df,
        granularity=granularity,
        hide_unassigned=False,
        display_start_date=display_start_date,
        gap_dates=gap_dates,
    )
    fig_sess = _build_sessions_figure(sess_series, sess_mode, granularity)
    st.plotly_chart(fig_sess, width="stretch", config={"displaylogo": False})


def _build_cvr_figure(
    cvr_series: pd.DataFrame,
    cvr_total: pd.DataFrame,
    cvr_col: str,
    selected_cvr_label: str,
    avg_val: float | None,
    show_individual_cvr: bool,
    granularity: str,
) -> go.Figure:
    """3 段階 CVR 推移（選択チャネル合計太線＋期間平均点線＋個別チャネル補助線）の Plotly Figure を構築する。"""
    fig_cvr = go.Figure()
    n_ind_channels = int(cvr_series["channel_group"].nunique()) if not cvr_series.empty else 0
    ind_width = 2.2 if n_ind_channels <= 3 else 1.3
    ind_opacity = 0.85 if n_ind_channels <= 3 else 0.40

    if show_individual_cvr and not cvr_series.empty:
        for ch in _order_channels_for_plot(cvr_series):
            sub = cvr_series[cvr_series["channel_group"] == ch].sort_values("date")
            y_pct = pd.to_numeric(sub[cvr_col], errors="coerce") * 100.0
            ind_mode = (
                "lines+markers"
                if (granularity == GRANULARITY_WEEKLY or has_isolated_valid_point(y_pct))
                else "lines"
            )
            fig_cvr.add_trace(
                go.Scatter(
                    x=sub["date"],
                    y=y_pct,
                    mode=ind_mode,
                    name=ch,
                    opacity=ind_opacity,
                    line=dict(color=CHANNEL_COLOR_MAP.get(ch, "#64748b"), width=ind_width),
                    connectgaps=False,
                    hovertemplate=f"{ch}: %{{y:.1f}}%<extra></extra>",
                )
            )

    if not cvr_total.empty:
        tot_y_pct = pd.to_numeric(cvr_total[cvr_col], errors="coerce") * 100.0
        tot_mode = (
            "lines+markers"
            if (granularity == GRANULARITY_WEEKLY or has_isolated_valid_point(tot_y_pct))
            else "lines"
        )
        fig_cvr.add_trace(
            go.Scatter(
                x=cvr_total["date"],
                y=tot_y_pct,
                mode=tot_mode,
                name="選択チャネル合計（全体）",
                line=dict(color="#0f172a", width=3.5),
                connectgaps=False,
                hovertemplate="選択チャネル合計: %{y:.1f}%<extra></extra>",
            )
        )

    if avg_val is not None:
        avg_pct = avg_val * 100.0
        fig_cvr.add_hline(
            y=avg_pct,
            line_dash="dot",
            line_color="#475569",
            line_width=1.5,
            annotation_text=f"期間平均 {avg_pct:.1f}%",
            annotation_position="top right",
            annotation_font_color="#334155",
            annotation_font_size=11,
            annotation_bgcolor="rgba(255, 255, 255, 0.88)",
        )

    fig_cvr.update_layout(
        title=dict(
            text=f"流入チャネル別 {selected_cvr_label}{granularity_suffix(granularity)} {BADGE_GA4}",
            x=0.0,
            xanchor="left",
        ),
        xaxis_title="週開始日" if granularity == GRANULARITY_WEEKLY else None,
        yaxis_title="CVR (%)",
        hovermode="x unified",
        height=420,
        margin=dict(t=55, b=102, l=45, r=36),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.28 if granularity == GRANULARITY_WEEKLY else -0.22,
            xanchor="center",
            x=0.5,
            title_text="",
        ),
    )
    return fig_cvr


@st.fragment
def _render_section_b_cvr_fragment(
    channel_daily_df: pd.DataFrame,
    granularity: str,
    display_start_date: str,
    gap_dates: list[str],
) -> None:
    """グラフ 2：3 段階 CVR 推移（選択チャネル合計太線 ＋ 期間平均点線 ＋ 個別チャネル補助線）。"""
    cvr_stage_map = {
        "① フォーム遷移率（LP→フォーム）": (
            "form_start_rate",
            "計算式：フォーム遷移数 ÷ セッション数（LP の訴求力・流入の質）",
        ),
        "② 申込完了率（フォーム→本申込）": (
            "submit_completion_rate",
            "計算式：GA4 本申込数 ÷ フォーム遷移数（フォーム画面での離脱・障害検知）",
        ),
        "③ チャネル全体 CVR（LP→本申込）": (
            "channel_cvr",
            "計算式：GA4 本申込数 ÷ セッション数（LP 到達から本申込完了までのトータル転換率）",
        ),
    }
    selected_cvr_label = st.radio(
        "表示する CVR の段階を選択（すべて GA4 計測値）",
        options=list(cvr_stage_map.keys()),
        horizontal=True,
        key="dashboard_cvr_stage_radio",
    )
    cvr_col, cvr_desc = cvr_stage_map[selected_cvr_label]

    opt_c1, opt_c2 = st.columns([2, 2])
    with opt_c1:
        hide_unassigned_cvr = st.checkbox(
            "少量チャネル（Unassigned）をグラフから除外（ノイズ軽減）",
            value=True,
            key="dashboard_hide_unassigned_cvr",
            help="Unassigned は分母が小さく日次 CVR が 0%〜100% に乱高下しやすいため、グラフ上のみ除外します（下の集計表には表示されます）。",
        )
    with opt_c2:
        show_individual_cvr = st.checkbox(
            "個別チャネル線を背景に重ねて表示",
            value=True,
            key="dashboard_show_individual_cvr",
            help="OFF にすると選択チャネル合計（太線）と期間平均点線のみ表示し、全体の異常変化に集中できます。",
        )

    cvr_series, cvr_total, cvr_period_avg = build_channel_series_by_granularity(
        channel_daily_df,
        granularity=granularity,
        hide_unassigned=hide_unassigned_cvr,
        display_start_date=display_start_date,
        gap_dates=gap_dates,
    )

    avg_val = cvr_period_avg.get(cvr_col)
    avg_txt = f" ／ 選択チャネル合計の期間平均：**{avg_val * 100:.2f}%**" if avg_val is not None else ""
    st.caption(
        f"{cvr_desc}{avg_txt} ／ ※太線（濃紺）が選択チャネル合計、点線が期間平均です。分母 0・欠損日はプロットしません。"
    )

    fig_cvr = _build_cvr_figure(
        cvr_series=cvr_series,
        cvr_total=cvr_total,
        cvr_col=cvr_col,
        selected_cvr_label=selected_cvr_label,
        avg_val=avg_val,
        show_individual_cvr=show_individual_cvr,
        granularity=granularity,
    )
    st.plotly_chart(fig_cvr, width="stretch", config={"displaylogo": False})
