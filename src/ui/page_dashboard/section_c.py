"""画面 2（M-2）セクション C：広告 CPA 分析（主指標：チャネル別 ／ 補助指標：媒体別）の描画。"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics.channel_metrics import (
    DashboardAnalysisResult,
    build_paid_cpa_series_by_granularity,
    build_platform_cpa_series_by_granularity,
)
from src.analytics.constants import (
    BADGE_CPA_GA4,
    BADGE_CPA_PLATFORM,
    CHANNEL_COLOR_MAP,
    GRANULARITY_ROLLING_7D,
    GRANULARITY_WEEKLY,
    LABEL_MISSING,
    LABEL_NOT_CALCULABLE,
    PLATFORM_COLOR_MAP,
)
from src.ui.components import (
    fmt_int,
    fmt_jpy,
    fmt_pct,
    granularity_suffix,
    has_isolated_valid_point,
    render_section_footer,
    render_section_header,
)
from src.ui.page_dashboard.helpers import (
    _add_missing_date_markers,
    _format_cpa_cell,
)


def _build_cpa_line_figure(
    plot_df: pd.DataFrame,
    group_col: str,
    value_col: str,
    color_map: dict[str, str],
    period_avg: float | None,
    avg_prefix: str,
    marker_dates: list[str],
    title_text: str,
    yaxis_title: str,
    granularity: str,
) -> go.Figure:
    """有料チャネル別／広告媒体別 CPA 折れ線グラフの共通 Plotly Figure を構築する。"""
    fig = go.Figure()
    for name, grp in plot_df.groupby(group_col, sort=True):
        sub = grp.sort_values("date")
        need_markers = (granularity != GRANULARITY_ROLLING_7D) or has_isolated_valid_point(sub[value_col])
        fig.add_trace(
            go.Scatter(
                x=sub["date"],
                y=sub[value_col],
                mode="lines+markers" if need_markers else "lines",
                name=str(name),
                line=dict(color=color_map.get(str(name), "#64748b"), width=2.5),
                connectgaps=False,
                hovertemplate=f"{name}: ¥%{{y:,.0f}}<extra></extra>",
            )
        )
    if period_avg is not None:
        fig.add_hline(
            y=period_avg,
            line_dash="dot",
            line_color="#475569",
            line_width=1.5,
            annotation_text=f"{avg_prefix} {fmt_jpy(period_avg)}",
            annotation_position="top right",
            annotation_font_color="#334155",
            annotation_font_size=11,
            annotation_bgcolor="rgba(255, 255, 255, 0.85)",
        )
    if marker_dates and granularity != GRANULARITY_WEEKLY:
        _add_missing_date_markers(fig, marker_dates)
    fig.update_layout(
        title=dict(text=title_text, x=0.0, xanchor="left"),
        xaxis_title="週開始日" if granularity == GRANULARITY_WEEKLY else None,
        yaxis_title=yaxis_title,
        hovermode="x unified",
        height=375,
        margin=dict(t=55, b=80, l=45, r=20),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.26 if granularity == GRANULARITY_WEEKLY else -0.18,
            xanchor="center",
            x=0.5,
            title_text="",
        ),
    )
    return fig


def _render_paid_cpa_daily_expander(paid_cpa_daily_df: pd.DataFrame) -> None:
    """有料チャネル別日次 CPA テーブルの折りたたみ描画。"""
    with st.expander("📋 有料チャネル別 日次 CPA テーブルを開く", expanded=False):
        if st.checkbox(
            f"有料チャネル別 日次 CPA テーブル（{len(paid_cpa_daily_df):,} 行）を表示する",
            value=False,
            key="dashboard_show_paid_cpa_daily_tbl",
        ):
            paid_d_tbl = pd.DataFrame(
                {
                    "日付": paid_cpa_daily_df["date"],
                    "有料チャネル": paid_cpa_daily_df["channel_group"],
                    "広告費": [
                        LABEL_MISSING if m else fmt_jpy(c)
                        for c, m in zip(
                            paid_cpa_daily_df["cost_jpy"],
                            paid_cpa_daily_df["is_ad_missing"],
                        )
                    ],
                    "GA4本申込": [
                        LABEL_MISSING if gm else fmt_int(v)
                        for v, gm in zip(
                            paid_cpa_daily_df["application_submit"],
                            paid_cpa_daily_df["is_ga4_missing"],
                        )
                    ],
                    "日次 CPA": [
                        _format_cpa_cell(v, s)
                        for v, s in zip(
                            paid_cpa_daily_df["cpa_ga4"],
                            paid_cpa_daily_df["cpa_status"],
                        )
                    ],
                }
            )
            st.dataframe(paid_d_tbl, width="stretch", hide_index=True)


def _render_paid_cpa_tab(
    res: DashboardAnalysisResult,
    visible_missing_ad_dates: list[str],
    ga4_missing_dates_in_paid: list[str],
    granularity: str,
) -> None:
    """セクション C タブ 1（主指標：有料チャネル別 CPA）を描画する。"""
    st.caption(
        "計算式: `広告費 ÷ GA4 有料本申込数`（Google広告 → Paid Search、Meta広告＋X広告 → Paid Social）。"
        "媒体間の重複カウントを避けて比較できる一方、GA4 計測漏れ（約 10%）のぶん CPA は実態よりやや高めに表示されます。"
    )
    if res.paid_cpa_daily_df.empty:
        st.info("選択中のチャネルまたは期間に有料広告チャネル（Paid Search / Paid Social）のデータがありません。")
        return

    paid_src_df = (
        res.rolling_paid_cpa_daily_df
        if granularity == GRANULARITY_ROLLING_7D and not res.rolling_paid_cpa_daily_df.empty
        else res.paid_cpa_daily_df
    )
    cpa_main_plot, _, period_avg_main = build_paid_cpa_series_by_granularity(
        paid_src_df,
        granularity=granularity,
        display_start_date=res.overall.start_date,
        gap_dates=res.calendar_gap_dates,
    )
    if not bool(cpa_main_plot["cpa_ga4"].notna().any()):
        st.info(
            "選択期間は広告データ欠損（または GA4 本申込 0 件）のため、CPA 推移グラフを表示できません。"
        )
    else:
        marker_dates = sorted(
            set(visible_missing_ad_dates)
            | set(ga4_missing_dates_in_paid)
            | set(res.calendar_gap_dates)
        )
        fig_cpa_main = _build_cpa_line_figure(
            plot_df=cpa_main_plot,
            group_col="channel_group",
            value_col="cpa_ga4",
            color_map=CHANNEL_COLOR_MAP,
            period_avg=period_avg_main,
            avg_prefix="有料全体 期間平均",
            marker_dates=marker_dates,
            title_text=f"有料チャネル別 CPA 推移{granularity_suffix(granularity)} {BADGE_CPA_GA4}",
            yaxis_title="CPA (円)",
            granularity=granularity,
        )
        st.plotly_chart(fig_cpa_main, width="stretch", config={"displaylogo": False})

    paid_sum_tbl = pd.DataFrame(
        {
            "有料チャネル": res.paid_cpa_summary_df["channel_group"],
            "広告費合計（欠損日除外後）": res.paid_cpa_summary_df["cost_jpy"].map(fmt_jpy),
            "GA4本申込（欠損日除外後）": res.paid_cpa_summary_df[
                "cpa_denominator_ga4_submit"
            ].map(fmt_int),
            "除外した欠損日数": res.paid_cpa_summary_df["excluded_missing_days"].map(
                lambda v: f"{int(v)} 日"
            ),
            "期間 CPA": [
                _format_cpa_cell(v, s)
                for v, s in zip(
                    res.paid_cpa_summary_df["cpa_ga4"],
                    res.paid_cpa_summary_df["cpa_status"],
                )
            ],
        }
    )
    st.dataframe(paid_sum_tbl, width="stretch", hide_index=True)
    _render_paid_cpa_daily_expander(res.paid_cpa_daily_df)


def _render_platform_daily_expander(platform_daily_df: pd.DataFrame) -> None:
    """広告媒体別日次詳細テーブルの折りたたみ描画。"""
    with st.expander("📋 広告媒体別 日次詳細テーブルを開く", expanded=False):
        if st.checkbox(
            f"広告媒体別 日次詳細テーブル（{len(platform_daily_df):,} 行）を表示する",
            value=False,
            key="dashboard_show_platform_daily_tbl",
        ):
            plat_d_tbl = pd.DataFrame(
                {
                    "日付": platform_daily_df["date"],
                    "広告媒体": platform_daily_df["platform"],
                    "広告費": [
                        LABEL_MISSING if m else fmt_jpy(c)
                        for c, m in zip(
                            platform_daily_df["cost_jpy"],
                            platform_daily_df["is_ad_missing"],
                        )
                    ],
                    "クリック数": [
                        LABEL_MISSING if m else fmt_int(c)
                        for c, m in zip(
                            platform_daily_df["clicks"],
                            platform_daily_df["is_ad_missing"],
                        )
                    ],
                    "媒体申告CV": [
                        LABEL_MISSING if m else fmt_int(cv)
                        for cv, m in zip(
                            platform_daily_df["platform_conversions"],
                            platform_daily_df["is_ad_missing"],
                        )
                    ],
                    "日次 媒体CPA": [
                        _format_cpa_cell(v, s)
                        for v, s in zip(
                            platform_daily_df["cpa_platform"],
                            platform_daily_df["cpa_status"],
                        )
                    ],
                }
            )
            st.dataframe(plat_d_tbl, width="stretch", hide_index=True)


def _render_platform_cpa_tab(
    res: DashboardAnalysisResult,
    visible_missing_ad_dates: list[str],
    granularity: str,
) -> None:
    """セクション C タブ 2（補助指標：広告媒体別 CPA）を描画する。"""
    st.caption(
        "計算式: `広告費 ÷ 媒体申告 CV`。GA4 では分離できない **Meta 広告と X 広告の比較** に有効です。"
        "各媒体のアトリビューション重複・推定補完・クリック日基準集計などにより、媒体申告 CV は GA4 有料本申込より 1.12〜1.20 倍多く出やすく、"
        "主指標 CPA より安めに表示される点にご注意ください。"
    )
    if res.platform_daily_df.empty:
        st.info("選択中のチャネルまたは期間に広告媒体データがありません。")
        return

    plat_src_df = (
        res.rolling_platform_daily_df
        if granularity == GRANULARITY_ROLLING_7D and not res.rolling_platform_daily_df.empty
        else res.platform_daily_df
    )
    cpa_sub_plot, _, period_avg_sub = build_platform_cpa_series_by_granularity(
        plat_src_df,
        granularity=granularity,
        display_start_date=res.overall.start_date,
        gap_dates=res.calendar_gap_dates,
    )
    if not bool(cpa_sub_plot["cpa_platform"].notna().any()):
        st.info(
            "選択期間は広告データ欠損（または媒体申告 CV 0 件）のため、媒体 CPA 推移グラフを表示できません。"
        )
    else:
        sub_marker_dates = sorted(set(visible_missing_ad_dates) | set(res.calendar_gap_dates))
        fig_cpa_sub = _build_cpa_line_figure(
            plot_df=cpa_sub_plot,
            group_col="platform",
            value_col="cpa_platform",
            color_map=PLATFORM_COLOR_MAP,
            period_avg=period_avg_sub,
            avg_prefix="全媒体 期間平均",
            marker_dates=sub_marker_dates,
            title_text=f"広告媒体別 CPA 推移{granularity_suffix(granularity)} {BADGE_CPA_PLATFORM}",
            yaxis_title="媒体 CPA (円)",
            granularity=granularity,
        )
        st.plotly_chart(fig_cpa_sub, width="stretch", config={"displaylogo": False})

    plat_sum_tbl = pd.DataFrame(
        {
            "広告媒体": res.platform_summary_df["platform"],
            "対応チャネル": res.platform_summary_df["mapped_channel"],
            "対象日数": res.platform_summary_df["recorded_days"].map(lambda v: f"{int(v)} 日"),
            "表示回数": res.platform_summary_df["impressions"].map(fmt_int),
            "クリック数": res.platform_summary_df["clicks"].map(fmt_int),
            "CTR": res.platform_summary_df["ctr"].map(lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)),
            "CPC": res.platform_summary_df["cpc"].map(lambda v: fmt_jpy(v, LABEL_NOT_CALCULABLE)),
            "広告費": res.platform_summary_df["cost_jpy"].map(fmt_jpy),
            "媒体申告CV": res.platform_summary_df["platform_conversions"].map(fmt_int),
            "期間 媒体CPA": [
                _format_cpa_cell(v, s)
                for v, s in zip(
                    res.platform_summary_df["cpa_platform"],
                    res.platform_summary_df["cpa_status"],
                )
            ],
            "欠損日数": res.platform_summary_df["excluded_missing_days"].map(lambda v: f"{int(v)} 日"),
        }
    )
    st.dataframe(plat_sum_tbl, width="stretch", hide_index=True)
    _render_platform_daily_expander(res.platform_daily_df)


@st.fragment
def _render_section_c_fragment(
    res: DashboardAnalysisResult,
    course_name: str,
    period_label: str,
    selected_channels: list[str] | None,
    granularity: str,
) -> None:
    """セクション C：広告 CPA 分析（主指標：チャネル別 ／ 補助指標：媒体別・部分再描画）。"""
    render_section_header(
        title=f"4. 広告の獲得コスト効率：CPA（{course_name}｜{period_label}）",
        badges=[BADGE_CPA_GA4, BADGE_CPA_PLATFORM],
        box_variant="cpa",
    )

    visible_missing_ad_dates = res.missing_ads.affected_dates_for_channels(selected_channels)
    ga4_missing_dates_in_paid = (
        sorted(res.paid_cpa_daily_df.loc[res.paid_cpa_daily_df["is_ga4_missing"], "date"].unique())
        if not res.paid_cpa_daily_df.empty and "is_ga4_missing" in res.paid_cpa_daily_df.columns
        else []
    )
    if visible_missing_ad_dates:
        st.warning(
            f"⚠️ **広告実績データの欠損日を検知しました**（対象日：`{', '.join(visible_missing_ad_dates)}`）。  \n"
            "ルールに従い 0 補完は行わず、日次・7日ローリングでは欠損日を **「欠損（—）／空白」** とし、"
            "期間集計・週次・7日ローリング合算 CPA は **欠損日の広告費（分子）と GA4 本申込数（分母）の両方を除外** して算出しています。"
        )
    if ga4_missing_dates_in_paid:
        st.warning(
            f"⚠️ **GA4 データの欠損日を検知しました**（対象日：`{', '.join(ga4_missing_dates_in_paid)}`）。  \n"
            "広告費は記録されていますが同日の GA4 データが欠損しているため、期間・ローリング CPA の算出からは両側除外しています。"
        )

    tab_main, tab_sub = st.tabs(
        [
            f"主指標：有料チャネル別 CPA {BADGE_CPA_GA4}",
            f"補助指標：広告媒体別 CPA (Google / Meta / X) {BADGE_CPA_PLATFORM}",
        ]
    )
    with tab_main:
        _render_paid_cpa_tab(res, visible_missing_ad_dates, ga4_missing_dates_in_paid, granularity)
    with tab_sub:
        _render_platform_cpa_tab(res, visible_missing_ad_dates, granularity)

    render_section_footer(
        short_note="非広告チャネルは CPA 対象外（—）／ 欠損日は分子・分母の両側除外（0 補完なし）",
        popover_label="❓ CPA 補足",
        popover_md=(
            "- **CPA の見方**：1 件の申込獲得にかかった広告費です。**低いほど効率が良く、高いほど悪化**を示します。\n"
            "- **主指標（GA4 本申込ベース）**：Paid Search（Google広告）／ Paid Social（Meta+X広告）。媒体間の重複カウントを避けて比較できます。\n"
            "- **補助指標（媒体申告 CV ベース）**：Google広告 / Meta広告 / X広告。GA4 で分離できない Meta vs X の比較に使います（媒体重複によりやや安めに出ます）。\n"
            "- **非広告チャネル**：Organic Search / Organic Social / Direct / Referral / Unassigned は広告費が発生しないため「対象外（—）」とします。"
        ),
    )
