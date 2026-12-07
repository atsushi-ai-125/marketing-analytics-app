"""画面 3（R-1）第 3 層：時期別の変化（上下 2 段連動ファネル時系列グラフ）の描画。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.analytics.constants import (
    ALL_KNOWN_CHANNELS,
    BADGE_GA4,
    CHANNEL_COLOR_MAP,
    FUNNEL_MIN_BENCHMARK_DENOMINATOR,
    FUNNEL_MIN_DENOMINATOR_POINT,
    GRANULARITY_ROLLING_7D,
    GRANULARITY_WEEKLY,
)
from src.analytics.funnel import (
    FunnelTimeseriesBundle,
    build_funnel_timeseries_bundle,
    find_lowest_completion_7d_window,
)
from src.ui.components import (
    granularity_suffix,
    has_isolated_valid_point,
    render_section_footer,
    render_section_header,
)


def _add_low_n_marker_trace(
    fig: go.Figure,
    low_sub: pd.DataFrame,
    row_idx: int,
    rate_col: str,
    denom_col: str,
    denom_label: str,
    hover_prefix: str,
    marker_size: int,
) -> None:
    """低母数データ点を白抜き灰丸トレースとして指定サブプロットへ追加する。"""
    fig.add_trace(
        go.Scatter(
            x=low_sub["date"],
            y=pd.to_numeric(low_sub[rate_col], errors="coerce") * 100.0,
            mode="markers",
            name=f"低母数（分母<{FUNNEL_MIN_DENOMINATOR_POINT}件）",
            legendgroup="low_n_points",
            showlegend=False,
            marker=dict(color="#94a3b8", size=marker_size, symbol="circle-open"),
            customdata=pd.to_numeric(low_sub[denom_col], errors="coerce").fillna(0).to_numpy(),
            hovertemplate=(
                f"{hover_prefix}: %{{y:.1f}}%（分母 {denom_label}: %{{customdata:,.0f}}件）<extra></extra>"
            ),
        ),
        row=row_idx,
        col=1,
    )


def _add_individual_stage_traces(
    fig: go.Figure,
    ch_df: pd.DataFrame,
    ind_channels: list[str],
    row_idx: int,
    rate_col: str,
    denom_col: str,
    low_col: str,
    denom_label: str,
    granularity: str,
    ind_width: float,
    ind_opacity: float,
) -> bool:
    """個別チャネル線および低母数白抜き灰丸をサブプロットへ追加し、低母数有無を返す。"""
    has_low_n = False
    for ch in ind_channels:
        sub = ch_df[ch_df["channel_group"] == ch].sort_values("date")
        y_pct = pd.to_numeric(sub[rate_col], errors="coerce") * 100.0
        denoms = pd.to_numeric(sub[denom_col], errors="coerce")
        low_mask = sub[low_col].fillna(False).astype(bool)

        y_normal = y_pct.where(~low_mask, np.nan)
        mode = (
            "lines+markers"
            if (granularity == GRANULARITY_WEEKLY or has_isolated_valid_point(y_normal))
            else "lines"
        )
        fig.add_trace(
            go.Scatter(
                x=sub["date"],
                y=y_normal,
                mode=mode,
                name=ch,
                legendgroup=f"ch_{ch}",
                showlegend=(row_idx == 1),
                opacity=ind_opacity,
                line=dict(color=CHANNEL_COLOR_MAP.get(ch, "#64748b"), width=ind_width),
                connectgaps=False,
                customdata=denoms.fillna(0).to_numpy(),
                hovertemplate=(
                    f"{ch}: %{{y:.1f}}%（分母 {denom_label}: %{{customdata:,.0f}}件）<extra></extra>"
                ),
            ),
            row=row_idx,
            col=1,
        )

        low_sub = sub[low_mask & y_pct.notna()]
        if not low_sub.empty:
            has_low_n = True
            _add_low_n_marker_trace(
                fig, low_sub, row_idx, rate_col, denom_col, denom_label, f"{ch} [低母数]", 5
            )
    return has_low_n


def _add_daily_overlay_traces(
    fig: go.Figure,
    ov_df: pd.DataFrame,
    row_idx: int,
    rate_col: str,
    denom_col: str,
    low_col: str,
    denom_label: str,
) -> bool:
    """7 日ローリング表示時の日次生値オーバーレイ点（低母数分離）を追加し、低母数有無を返す。"""
    if ov_df.empty:
        return False
    has_low_n = False
    ov_y = pd.to_numeric(ov_df[rate_col], errors="coerce") * 100.0
    ov_low = ov_df[low_col].fillna(False).astype(bool)

    ov_norm = ov_df[(~ov_low) & ov_y.notna()]
    if not ov_norm.empty:
        fig.add_trace(
            go.Scatter(
                x=ov_norm["date"],
                y=pd.to_numeric(ov_norm[rate_col], errors="coerce") * 100.0,
                mode="markers",
                name="選択チャネル合計（日次生値・遅延補正）",
                legendgroup="daily_overlay",
                showlegend=(row_idx == 1),
                marker=dict(color="rgba(15, 23, 42, 0.35)", size=5),
                customdata=pd.to_numeric(ov_norm[denom_col], errors="coerce").fillna(0).to_numpy(),
                hovertemplate=(
                    f"合計（日次生値）: %{{y:.1f}}%（分母 {denom_label}: %{{customdata:,.0f}}件）<extra></extra>"
                ),
            ),
            row=row_idx,
            col=1,
        )
    ov_low_sub = ov_df[ov_low & ov_y.notna()]
    if not ov_low_sub.empty:
        has_low_n = True
        _add_low_n_marker_trace(
            fig, ov_low_sub, row_idx, rate_col, denom_col, denom_label, "合計（日次生値）[低母数]", 5
        )
    return has_low_n


def _add_total_series_traces(
    fig: go.Figure,
    tot_df: pd.DataFrame,
    row_idx: int,
    rate_col: str,
    denom_col: str,
    low_col: str,
    denom_label: str,
    granularity: str,
) -> bool:
    """選択チャネル合計の太線および低母数白抜き灰丸を追加し、低母数有無を返す。"""
    if tot_df.empty:
        return False
    has_low_n = False
    tot_y = pd.to_numeric(tot_df[rate_col], errors="coerce") * 100.0
    tot_d = pd.to_numeric(tot_df[denom_col], errors="coerce")
    tot_low = tot_df[low_col].fillna(False).astype(bool)
    tot_y_normal = tot_y.where(~tot_low, np.nan)
    tot_mode = (
        "lines+markers"
        if (granularity == GRANULARITY_WEEKLY or has_isolated_valid_point(tot_y_normal))
        else "lines"
    )
    fig.add_trace(
        go.Scatter(
            x=tot_df["date"],
            y=tot_y_normal,
            mode=tot_mode,
            name="選択チャネル合計（全体）",
            legendgroup="total_line",
            showlegend=(row_idx == 1),
            line=dict(color="#0f172a", width=3.2),
            connectgaps=False,
            customdata=tot_d.fillna(0).to_numpy(),
            hovertemplate=(
                f"選択チャネル合計: %{{y:.1f}}%（分母 {denom_label}: %{{customdata:,.0f}}件）<extra></extra>"
            ),
        ),
        row=row_idx,
        col=1,
    )
    tot_low_sub = tot_df[tot_low & tot_y.notna()]
    if not tot_low_sub.empty:
        has_low_n = True
        _add_low_n_marker_trace(
            fig, tot_low_sub, row_idx, rate_col, denom_col, denom_label, "選択チャネル合計 [低母数]", 6
        )
    return has_low_n


def _build_dual_timeseries_figure(
    bundle: FunnelTimeseriesBundle,
    granularity: str,
    show_individual: bool,
    show_daily_overlay: bool,
) -> tuple[go.Figure, bool]:
    """上下 2 段連動ファネル時系列サブプロットの Plotly Figure と低母数有無を返す。"""
    ch_df = bundle.channel_series_df
    tot_df = bundle.total_series_df
    ov_df = bundle.daily_total_overlay_df
    period_avg = bundle.period_avg

    suffix = granularity_suffix(granularity)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.11,
        subplot_titles=(
            f"上段：① フォーム遷移率（LP→フォーム）{suffix}",
            f"下段：② 申込完了率（フォーム→GA4本申込）{suffix}",
        ),
    )

    stages = [
        (1, "form_start_rate", "denom_sessions", "is_low_n_form", "①フォーム遷移率", "セッション"),
        (2, "submit_completion_rate", "denom_form_start", "is_low_n_submit", "②申込完了率", "フォーム遷移"),
    ]
    n_ind = int(ch_df["channel_group"].nunique()) if not ch_df.empty else 0
    ind_width = 2.1 if n_ind <= 3 else 1.3
    ind_opacity = 0.85 if n_ind <= 3 else 0.45
    ind_channels = (
        [ch for ch in ALL_KNOWN_CHANNELS if ch in set(ch_df["channel_group"].unique())]
        + [ch for ch in sorted(ch_df["channel_group"].unique()) if ch not in ALL_KNOWN_CHANNELS]
        if not ch_df.empty
        else []
    )

    has_any_low_n = False
    for row_idx, rate_col, denom_col, low_col, stage_name, denom_label in stages:
        if show_individual and not ch_df.empty and n_ind > 1:
            has_any_low_n |= _add_individual_stage_traces(
                fig, ch_df, ind_channels, row_idx, rate_col, denom_col, low_col,
                denom_label, granularity, ind_width, ind_opacity,
            )
        if show_daily_overlay and granularity == GRANULARITY_ROLLING_7D:
            has_any_low_n |= _add_daily_overlay_traces(
                fig, ov_df, row_idx, rate_col, denom_col, low_col, denom_label,
            )
        has_any_low_n |= _add_total_series_traces(
            fig, tot_df, row_idx, rate_col, denom_col, low_col, denom_label, granularity,
        )

        avg_val = period_avg.get(rate_col)
        if avg_val is not None:
            avg_pct = avg_val * 100.0
            fig.add_hline(
                y=avg_pct,
                line_dash="dot",
                line_color="#475569",
                line_width=1.4,
                annotation_text=f"期間平均 {avg_pct:.1f}%",
                annotation_position="top right",
                annotation_font_color="#334155",
                annotation_font_size=11,
                annotation_bgcolor="rgba(255,255,255,0.88)",
                row=row_idx,
                col=1,
            )
        fig.update_yaxes(title_text=f"{stage_name} (%)", row=row_idx, col=1)

    fig.update_xaxes(title_text="週開始日" if granularity == GRANULARITY_WEEKLY else None, row=2, col=1)
    fig.update_layout(
        height=640,
        hovermode="x unified",
        margin=dict(t=45, b=95, l=55, r=20),
        legend=dict(orientation="h", yanchor="top", y=-0.11, xanchor="center", x=0.5, title_text=""),
    )
    return fig, has_any_low_n


def _render_layer3_controls(granularity: str) -> tuple[bool, bool, bool]:
    """第 3 層の表示切替チェックボックス（Unassigned 除外・個別線・日次点）を描画する。"""
    c1, c2, c3 = st.columns([2, 2, 2])
    with c1:
        hide_unassigned = st.checkbox(
            "少量チャネル（Unassigned）を除外（ノイズ軽減）",
            value=True,
            key="funnel_hide_unassigned",
            help="Unassigned は日次フォーム遷移数の中央値が 9 件と小さく乱高下しやすいため、グラフから除外します。",
        )
        prev_hide = st.session_state.get("_funnel_prev_hide_unassigned")
        st.session_state["_funnel_prev_hide_unassigned"] = bool(hide_unassigned)
        if prev_hide is not None and bool(prev_hide) != bool(hide_unassigned):
            st.rerun(scope="app")
    with c2:
        show_individual = st.checkbox(
            "個別チャネル線を重ねて表示（広がりの切り分け）",
            value=True,
            key="funnel_show_individual",
            help="全チャネル共通の障害（A-2026A 等）か、単一チャネルの異常・構成比効果（C-2026 等）かを識別します。",
        )
    with c3:
        if granularity == GRANULARITY_ROLLING_7D:
            show_daily_overlay = st.checkbox(
                "合計の日次値を薄い点で重ねる（7日窓の遅延補正）",
                value=True,
                key="funnel_show_daily_overlay",
                help="7 日ローリングは異常の終わりが数日遅れて見えるため、選択チャネル合計の日次生値を薄い点で重ねて発生日を把握しやすくします。",
            )
        else:
            show_daily_overlay = False
            st.caption("※日次オーバーレイ点は 7 日ローリング表示時に有効です。")
    return bool(hide_unassigned), bool(show_individual), bool(show_daily_overlay)


@st.fragment
def _render_layer3_dual_timeseries_fragment(
    channel_daily_df: pd.DataFrame,
    granularity: str,
    display_start_date: str,
    display_end_date: str,
    gap_dates: list[str],
    course_name: str,
    period_label: str,
) -> None:
    """第 3 層：時期別の変化（いつ・どの段階で悪化したか？）。"""
    render_section_header(
        title=f"3. 時期別の変化：いつ・どの段階で悪化したか？（{course_name}｜{period_label}）",
        badges=[BADGE_GA4],
        box_variant="ga4",
    )

    if channel_daily_df.empty:
        st.warning("選択条件に該当する GA4 データがありません。")
        return

    hide_unassigned, show_individual, show_daily_overlay = _render_layer3_controls(granularity)

    worst_fact = find_lowest_completion_7d_window(
        channel_daily_df=channel_daily_df,
        display_start_date=display_start_date,
        display_end_date=display_end_date,
        hide_unassigned=hide_unassigned,
        min_form_start=FUNNEL_MIN_BENCHMARK_DENOMINATOR,
    )
    if worst_fact.available:
        if worst_fact.diff_pt is not None and worst_fact.diff_pt <= -0.03:
            st.warning(f"🔎 {worst_fact.note}")
        else:
            st.info(f"ℹ️ {worst_fact.note}")
    else:
        st.caption(f"ℹ️ {worst_fact.note}")

    bundle = build_funnel_timeseries_bundle(
        channel_daily_df=channel_daily_df,
        granularity=granularity,
        hide_unassigned=hide_unassigned,
        display_start_date=display_start_date,
        display_end_date=display_end_date,
        gap_dates=gap_dates,
        min_denom_point=FUNNEL_MIN_DENOMINATOR_POINT,
    )
    fig, has_any_low_n = _build_dual_timeseries_figure(
        bundle, granularity, show_individual, show_daily_overlay
    )
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})

    low_n_short = (
        f"／白抜き灰丸＝低母数（分母<{FUNNEL_MIN_DENOMINATOR_POINT}件）" if has_any_low_n else ""
    )
    render_section_footer(
        short_note=f"上段＝①フォーム遷移率、下段＝②申込完了率（すべて GA4 計測値・太線＝選択チャネル合計・点線＝期間平均{low_n_short}）",
        popover_label="❓ 見方・注意点",
        popover_md=(
            "- **原因の切り分け方**：上段（①）は横ばいで下段（②）だけ全チャネル一斉に落ちていれば「フォーム障害・離脱」、1 チャネルだけ落ちていれば「特定チャネル固有の事象」と判断できます。\n"
            "- **構成比効果に注意**：選択チャネル合計（太線）の ① が動いても、個別チャネル線が横ばいであれば「低 CVR チャネルの流入急増による構成比変化」です（例：C-2026 6/20〜21 の Organic Social 急増）。\n"
            "- **7 日ローリングの遅延に注意**：過去 7 日分の合算のため、障害終了後も数日間は低い値が残ります（薄い点＝日次生値で発生・回復日を確認できます）。\n"
            f"- **低母数ノイズ対策**：分母が {FUNNEL_MIN_DENOMINATOR_POINT} 件未満の点は実線から切り離し、灰色の白抜き丸点として表示しています。"
        ),
    )
