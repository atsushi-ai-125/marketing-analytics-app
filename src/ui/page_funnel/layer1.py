"""画面 3（R-1）第 1 層：全体の状況（全体 3 段階ファネル・実測突合・入口ボリューム診断）の描画。"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics.channel_metrics import DashboardAnalysisResult
from src.analytics.constants import (
    BADGE_ACTUAL,
    BADGE_ACTUAL_X_GA4,
    BADGE_ESTIMATE,
    BADGE_GA4,
    BADGE_MEASUREMENT_RATE,
    LABEL_NOT_CALCULABLE,
)
from src.analytics.funnel import FunnelVolumeContext
from src.ui.components import (
    fmt_float,
    fmt_int,
    fmt_pct,
    render_badge_html,
    render_section_footer,
    render_section_header,
)


def _build_overall_funnel_bar_figure(
    tot_s: int,
    tot_f: int,
    tot_a: int,
    r_form: float | None,
    r_comp: float | None,
    r_tot: float | None,
) -> go.Figure:
    """全体 3 段階ファネル横棒グラフの Plotly Figure を構築する。"""
    stage_labels = ["③ GA4 本申込", "② フォーム遷移", "① LP 到達"]
    stage_values = [tot_a, tot_f, tot_s]
    max_x = max(stage_values) if stage_values else 1
    text_positions = ["inside" if v >= max_x * 0.65 else "outside" for v in stage_values]
    stage_texts = [
        f" {tot_a:,} 件（②完了率 {fmt_pct(r_comp, 1, LABEL_NOT_CALCULABLE)}｜全体 {fmt_pct(r_tot, 2, LABEL_NOT_CALCULABLE)}）",
        f" {tot_f:,} 件（①遷移率 {fmt_pct(r_form, 1, LABEL_NOT_CALCULABLE)}）",
        f"{tot_s:,} 件（基準 100%）",
    ]
    fig_f = go.Figure(
        go.Bar(
            y=stage_labels,
            x=stage_values,
            orientation="h",
            text=stage_texts,
            textposition=text_positions,
            insidetextanchor="end",
            insidetextfont=dict(size=12, color="#ffffff"),
            outsidetextfont=dict(size=12, color="#0f172a"),
            cliponaxis=False,
            marker=dict(
                color=["#475569", "#334155", "#1e293b"],
                line=dict(width=1, color="#ffffff"),
            ),
            hovertemplate="%{y}<br>件数: %{x:,}<extra></extra>",
        )
    )
    fig_f.update_layout(
        height=260,
        margin=dict(t=8, b=24, l=10, r=24),
        xaxis=dict(
            range=[0, max_x * 1.15],
            showgrid=True,
            gridcolor="#e2e8f0",
            title="件数（GA4）",
        ),
        yaxis=dict(showgrid=False),
        showlegend=False,
    )
    return fig_f


def _render_layer1_actual_reconciliation(
    res: DashboardAnalysisResult,
    has_ga4: bool,
    tot_a: int,
) -> None:
    """第 3 段：本申込の実測突合（別枠）を描画する。"""
    st.markdown(
        f"**第 3 段：本申込の実測突合（別枠）**<br>"
        f"{render_badge_html(BADGE_ACTUAL)} {render_badge_html(BADGE_ACTUAL_X_GA4)}",
        unsafe_allow_html=True,
    )
    apps_disp = (
        "未取得（—）"
        if res.overall.actual_applications is None
        else fmt_int(res.overall.actual_applications)
    )
    ga4_sub_disp = fmt_int(tot_a) if has_ga4 else "未取得（—）"
    m1, m2 = st.columns(2)
    m1.metric(
        "申込実数",
        apps_disp,
        help="Omnicampus 申込システムの確定実数（真値・申込システム実測）。募集期間内で行が無い場合は 0 補完せず未取得（—）とします。",
    )
    m2.metric(
        "GA4 本申込",
        ga4_sub_disp,
        help="GA4 keyEvents_application_submit の合計（GA4計測値）。未取得の場合は未取得（—）、取得済みのゼロは 0 と表示します。",
    )

    cvr_help = (
        "計算式：申込システム実数 ÷ GA4 合計セッション【実測×GA4複合】。"
        "募集期間外を含む選択のため、期間外セッション（申込 0 件前提）も分母に含み、募集期間内の片側欠損日のみ除外しています。"
        if res.overall.includes_out_of_period
        else "計算式：申込システム実数 ÷ GA4 合計セッション（両データ共通日で照合）【実測×GA4複合】。"
    )
    m3, m4 = st.columns(2)
    m3.metric(
        "GA4 計測率",
        fmt_pct(res.overall.ga4_measurement_rate, 1, LABEL_NOT_CALCULABLE),
        help="計算式：期間累計 GA4 本申込 ÷ 期間累計 申込システム実数（共通日ベース）。",
    )
    m4.metric(
        "全体実申込 CVR",
        fmt_pct(res.overall.overall_actual_cvr, 2, LABEL_NOT_CALCULABLE),
        help=cvr_help,
    )

    st.metric(
        "実申込 ÷ フォーム遷移数【実測×GA4】",
        fmt_pct(res.overall.overall_actual_per_form_start_rate, 1, LABEL_NOT_CALCULABLE),
        help=(
            f"計算式：申込システム実数 ÷ GA4 合計フォーム遷移数（両ソース共通 {res.overall.common_days} 日ベース"
            f"／片側欠損除外 {res.overall.date_mismatch_days} 日）。"
            "下の共通日ベース GA4 ②申込完了率と並べて確認することで、急落が『真のフォーム離脱』か『GA4 計測タグ障害』かを切り分けできます。"
        ),
    )
    mismatch_note = (
        f"・片側欠損除外 {res.overall.date_mismatch_days} 日"
        if res.overall.date_mismatch_days > 0
        else ""
    )
    st.caption(
        f"同対象日（共通 {res.overall.common_days} 日{mismatch_note}）の GA4 ②完了率：**{fmt_pct(res.overall.common_ga4_submit_completion_rate, 1, LABEL_NOT_CALCULABLE)}**"
    )


def _render_layer1_volume_diagnosis(
    volume_ctx: FunnelVolumeContext,
    excluded_overlap_days: int,
) -> str:
    """入口ボリューム診断（量の視点）を描画し、セクションフッター用の短文注記を返す。"""
    st.divider()
    st.markdown(
        f"**入口ボリューム（集客人数は足りているか？）** {render_badge_html(BADGE_GA4)} {render_badge_html(BADGE_ESTIMATE)}",
        unsafe_allow_html=True,
    )
    if not volume_ctx.is_active_term:
        v1, v2 = st.columns(2)
        v1.metric(
            "選択期間の 1 日平均セッション（全チャネル）",
            fmt_float(volume_ctx.selected_period_avg_daily_sessions, 0, " /日", LABEL_NOT_CALCULABLE),
            help=f"選択期間の GA4 稼働 {volume_ctx.selected_period_active_days} 日間の 1 日あたり全チャネル合計セッション数。",
        )
        v2.metric(
            "完了回平均セッション【参考基準】",
            fmt_float(volume_ctx.completed_avg_daily_sessions, 0, " /日", LABEL_NOT_CALCULABLE),
            help=f"完了済み他募集回（{volume_ctx.completed_term_count} 回）の 1 日あたりセッション平均（規模の参考目安）。",
        )
        return "定義：①遷移率＝フォーム遷移÷セッション ／ ②完了率＝GA4本申込÷フォーム遷移 ／ 実申込CVR＝申込実数÷合計セッション（別軸分離）"

    v1, v2, v3, v4 = st.columns(4)
    v1.metric(
        f"直近7日平均（{volume_ctx.recent_7d_days}/7日）",
        fmt_float(volume_ctx.recent_7d_daily_sessions, 0, " /日", LABEL_NOT_CALCULABLE),
        help=(
            f"終点 {volume_ctx.recent_7d_window_end} の暦日 7 日窓（全チャネル合計）における 1 日あたり GA4 セッション数。"
            "窓内の取得が 0 日の場合は過去値で代替せず算出不可（—）とします。"
        ),
    )
    v2.metric(
        "必要目安【推定】",
        fmt_float(volume_ctx.required_daily_sessions_estimate, 0, " /日", LABEL_NOT_CALCULABLE),
        help=(
            "算出式：必要日次申込数（目標進捗一覧） ÷ 募集期間全体の実申込 CVR。"
            f"前提：必要日次申込数 {fmt_float(volume_ctx.required_daily_applications, 1, ' 件/日')}、"
            f"残日数 {fmt_int(volume_ctx.remaining_days)} 日、"
            f"全体実申込 CVR {fmt_pct(volume_ctx.term_overall_actual_cvr, 2)}。"
        ),
    )
    gap_txt = (
        f"{volume_ctx.daily_session_gap_estimate:+,.0f} /日"
        if volume_ctx.daily_session_gap_estimate is not None
        else LABEL_NOT_CALCULABLE
    )
    suff_delta: str | None = None
    if volume_ctx.daily_session_sufficiency_ratio is not None:
        suff_pct = volume_ctx.daily_session_sufficiency_ratio * 100.0
        suff_delta = (
            f"-{100.0 - suff_pct:.1f}%（充足 {suff_pct:.1f}%）"
            if suff_pct < 100.0
            else f"+{suff_pct - 100.0:.1f}%（充足 {suff_pct:.1f}%）"
        )
    v3.metric(
        "日次過不足【推定】",
        gap_txt,
        delta=suff_delta,
        delta_color="normal",
        help="直近 7 日平均セッション − 必要日次セッション数【推定値】。マイナスは入口ボリューム不足を示します。",
    )
    v4.metric(
        "完了回平均【参考基準】",
        fmt_float(volume_ctx.completed_avg_daily_sessions, 0, " /日", LABEL_NOT_CALCULABLE),
        help=f"完了済み他募集回（{volume_ctx.completed_term_count} 回）の 1 日あたりセッション平均。他講座を含む規模の目安です。",
    )
    overlap_note = (
        f"／同一 LP 重複 {excluded_overlap_days} 日除外" if excluded_overlap_days > 0 else ""
    )
    return (
        f"①遷移率＝フォーム÷セッション ／ ②完了率＝GA4本申込÷フォーム ／ 未遷移＝回数差概算 ｜ "
        f"必要日次セッション【推定】＝必要日次申込（{fmt_float(volume_ctx.required_daily_applications, 1, '件/日')}）÷ "
        f"募集全体実申込CVR（{fmt_pct(volume_ctx.term_overall_actual_cvr, 2)}）（終点 {volume_ctx.recent_7d_window_end}{overlap_note}）"
    )


def _render_layer1_weekly_reconciliation_expander(wk_df: pd.DataFrame) -> None:
    """週次 実測 vs GA4 突合表（日次非表示・タグ障害と真の離脱の切り分け）を描画する。"""
    with st.expander(
        f"📋 週次 実測 vs GA4 突合表（真のフォーム離脱 vs GA4 計測障害の切り分け） {BADGE_MEASUREMENT_RATE}",
        expanded=False,
    ):
        st.caption(
            "日次単位では計測タイミングのズレにより GA4 本申込が実申込数を上回る日（100% 超）が発生するため、"
            "本表は **週次（共通日ベース）のみ** で算出しています。GA4 ②申込完了率と「実申込÷フォーム遷移率」が同時に低下した週は"
            "真のフォーム離脱・障害、GA4 のみ低下した週は計測側の異常と判断できます。"
        )
        if wk_df.empty:
            st.info("週次の突合データがありません。")
            return
        wk_disp = pd.DataFrame(
            {
                "週開始日": wk_df["week_start"],
                "共通日数": wk_df["common_days"].map(fmt_int),
                "フォーム遷移数(GA4)": wk_df["form_start"].map(fmt_int),
                "GA4 本申込": wk_df["ga4_submit"].map(fmt_int),
                "申込実数(真値)": wk_df["actual_applications"].map(fmt_int),
                "GA4 ②申込完了率": wk_df["ga4_submit_completion_rate"].map(
                    lambda v: fmt_pct(v, 1, LABEL_NOT_CALCULABLE)
                ),
                "実申込÷フォーム遷移率【実測×GA4】": wk_df["actual_per_form_start_rate"].map(
                    lambda v: fmt_pct(v, 1, LABEL_NOT_CALCULABLE)
                ),
                "週次 GA4 計測率": wk_df["measurement_rate"].map(
                    lambda v: fmt_pct(v, 1, LABEL_NOT_CALCULABLE)
                ),
            }
        )
        st.dataframe(wk_disp, width="stretch", hide_index=True)


def _render_layer1_overall_funnel(
    res: DashboardAnalysisResult,
    volume_ctx: FunnelVolumeContext,
    course_name: str,
    period_label: str,
    excluded_overlap_days: int = 0,
) -> None:
    """第 1 層：全体の状況（人数不足か、申込率の低下か？）。"""
    render_section_header(
        title=f"1. 全体の状況：人数不足か、申込率の低下か？（{course_name} / {res.overall.term_id}｜{period_label}）",
        badges=[BADGE_GA4, BADGE_ACTUAL, BADGE_ACTUAL_X_GA4, BADGE_ESTIMATE],
        box_variant="actual",
    )

    has_ga4 = bool(res.overall.has_ga4_data)
    tot_s = int(res.overall.total_sessions)
    tot_f = int(res.overall.total_ga4_form_start)
    tot_a = int(res.overall.total_ga4_submit)
    un_lp = tot_s - tot_f
    un_form = tot_f - tot_a
    r_form = (tot_f / tot_s) if (has_ga4 and tot_s > 0) else None
    r_comp = (tot_a / tot_f) if (has_ga4 and tot_f > 0) else None
    r_tot = (tot_a / tot_s) if (has_ga4 and tot_s > 0) else None

    col_funnel, col_actual = st.columns([3, 2])
    with col_funnel:
        st.markdown(
            f"**全体 3 段階ファネル（全チャネル合計）** {render_badge_html(BADGE_GA4)}",
            unsafe_allow_html=True,
        )
        if not has_ga4:
            st.info("選択期間の GA4 データが未取得です（0 補完せず未取得として扱います）。")
        elif tot_s <= 0:
            st.info("選択期間の GA4 セッション数は 0 件です。")
        else:
            fig_f = _build_overall_funnel_bar_figure(tot_s, tot_f, tot_a, r_form, r_comp, r_tot)
            st.plotly_chart(fig_f, width="stretch", config={"displaylogo": False})
            st.caption(
                f"未遷移数（差分・概算）：LP→フォーム **{un_lp:,}** ／ フォーム→本申込 **{un_form:,}**"
            )
            if un_lp < 0 or un_form < 0:
                st.warning(
                    "⚠️ 選択期間に `form_start > sessions` または `application_submit > form_start` の不整合行が含まれています。"
                    "丸め処理せずそのまま表示しています。"
                )

    with col_actual:
        _render_layer1_actual_reconciliation(res, has_ga4, tot_a)

    short_l1 = _render_layer1_volume_diagnosis(volume_ctx, excluded_overlap_days)
    render_section_footer(
        short_note=short_l1,
        popover_label="❓ 補足・定義",
        popover_md=(
            "- **実測 vs GA4 の使い分け**：左のファネルは GA4 計測値、右の突合枠は申込システム確定実数（真値）ベースです（混同防止のため別枠分離）。\n"
            "- **未遷移数（差分・概算）**：GA4 のセッション数とイベント回数の差であり、厳密な人数・セッション離脱数ではありません。\n"
            "- **真のフォーム離脱 vs GA4 計測障害**：GA4 ②完了率と「実申込÷フォーム遷移率」が同時に低下していれば真のフォーム離脱、GA4 のみ低下なら計測側の異常と判断できます（週次内訳は下の折りたたみ参照）。\n"
            "- **入口ボリューム【推定値】**：募集中講座では目標進捗一覧の必要日次申込数と全体実申込 CVR から必要セッション数を逆算し、人数不足か率低下かを切り分けます。"
        ),
    )
    _render_layer1_weekly_reconciliation_expander(res.overall.weekly_measurement_df)
