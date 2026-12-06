"""画面 3：キーイベント別ファネル分析（R-1）。

Opus クロスレビューを踏まえた確定設計（docs/discussion_notes.md 2026-12-06）:
- 気づきの 3 軸: 「段階（①フォーム遷移 / ②申込完了）× 広がり（全チャネル共通 / 単一チャネル）× 量の変化（セッション急増・不足）」
- M-2 とキャッシュ（load_dashboard_analysis_cached）およびフィルタ状態（講座・期間・チャネル・粒度）を共有し、
  M-2 の焼き直しを避けて「ボトルネック診断・構成比ギャップ・量の視点・上下 2 段連動推移」に特化する。
- PDF 静止画検収に配慮し、ファネル図の件数・転換率・未遷移数、散布図のチャネル名、時系列の期間平均線は
  すべてホバーなしでも読める静的ラベルで描画する。
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.analytics.channel_metrics import DashboardAnalysisResult
from src.analytics.constants import (
    ALL_KNOWN_CHANNELS,
    BADGE_ACTUAL,
    BADGE_ACTUAL_X_GA4,
    BADGE_ESTIMATE,
    BADGE_GA4,
    BADGE_MEASUREMENT_RATE,
    BADGE_REFERENCE_BENCHMARK,
    CHANNEL_COLOR_MAP,
    FUNNEL_BENCHMARK_FLAT_THRESHOLD_PT,
    FUNNEL_MIN_BENCHMARK_DENOMINATOR,
    FUNNEL_MIN_DENOMINATOR_POINT,
    GRANULARITY_DAILY,
    GRANULARITY_LABELS,
    GRANULARITY_OPTIONS,
    GRANULARITY_ROLLING_7D,
    GRANULARITY_WEEKLY,
    LABEL_NOT_CALCULABLE,
)
from src.analytics.funnel import (
    FunnelBenchmarkResult,
    FunnelVolumeContext,
    build_channel_funnel_table,
    build_funnel_benchmark,
    build_funnel_timeseries_bundle,
    compute_funnel_volume_context,
    find_lowest_completion_7d_window,
    find_previous_term,
)
from src.ui.components import (
    compute_safe_out_of_period_bounds,
    fmt_float,
    fmt_int,
    fmt_pct,
    fmt_signed_pct_pt,
    get_active_db_path,
    get_shared_channels,
    get_shared_date_range,
    get_shared_granularity,
    get_shared_include_out,
    granularity_suffix,
    has_isolated_valid_point,
    load_dashboard_analysis_cached,
    load_funnel_auxiliary_cached,
    load_progress_analysis_cached,
    load_sidebar_context_cached,
    load_term_filter_meta_cached,
    parse_date_range_selection,
    render_badge_html,
    render_conclusion_banner,
    render_empty_db_guide,
    render_page_guide,
    render_section_footer,
    render_section_header,
    sanitize_date_range_state,
    save_shared_channels,
    save_shared_date_range,
    save_shared_granularity,
    save_shared_include_out,
    str_to_date,
)

PAGE_ID_FUNNEL = "funnel"


def _format_bench_diff_cell(diff_pt: object, level: str) -> str:
    if level in ("—", "母数不足"):
        return level
    if diff_pt is None or pd.isna(diff_pt):
        return "—"
    return f"{fmt_signed_pct_pt(diff_pt, 1)}（{level}）"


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
            # 1段目（最長バー）はバー内配置、2・3段目はバー外濃色＋短文ラベルに統一し、
            # 画面幅にかかわらず描画領域からの文字切れ・白文字はみ出しを完全に防止する。
            # 色は落ち着いた濃紺〜スレート濃淡とし、赤・黄の状態色と競合させない。
            stage_labels = [
                "③ GA4 本申込",
                "② フォーム遷移",
                "① LP 到達",
            ]
            stage_values = [tot_a, tot_f, tot_s]
            max_x = max(stage_values) if stage_values else 1
            text_positions = [
                "inside" if v >= max_x * 0.65 else "outside" for v in stage_values
            ]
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
            "申込実数【実測】",
            apps_disp,
            help="Omnicampus 申込システムの確定実数（真値）。募集期間内で行が無い場合は 0 補完せず未取得（—）とします。",
        )
        m2.metric(
            "GA4 本申込【計測】",
            ga4_sub_disp,
            help="GA4 keyEvents_application_submit の合計。未取得の場合は未取得（—）、取得済みのゼロは 0 と表示します。",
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

    # --- 入口ボリューム診断（量の視点：D-2026A 対応） ---
    st.divider()
    st.markdown(
        f"**入口ボリューム（集客人数は足りているか？）** {render_badge_html(BADGE_GA4)} {render_badge_html(BADGE_ESTIMATE)}",
        unsafe_allow_html=True,
    )
    if volume_ctx.is_active_term:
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
            fmt_float(
                volume_ctx.required_daily_sessions_estimate, 0, " /日", LABEL_NOT_CALCULABLE
            ),
            help=(
                "算出式：必要日次申込数（M-3） ÷ 募集期間全体の実申込 CVR。"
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
            if suff_pct < 100.0:
                suff_delta = f"-{100.0 - suff_pct:.1f}%（充足 {suff_pct:.1f}%）"
            else:
                suff_delta = f"+{suff_pct - 100.0:.1f}%（充足 {suff_pct:.1f}%）"
        v3.metric(
            "日次過不足【推定】",
            gap_txt,
            delta=suff_delta,
            delta_color="normal",
            help="直近 7 日平均セッション − 必要日次セッション数【推定値】。マイナスは入口ボリューム不足を示します。",
        )
        v4.metric(
            "完了回平均【参考】",
            fmt_float(volume_ctx.completed_avg_daily_sessions, 0, " /日", LABEL_NOT_CALCULABLE),
            help=f"完了済み他募集回（{volume_ctx.completed_term_count} 回）の 1 日あたりセッション平均。他講座を含む規模の目安です。",
        )
        overlap_note = (
            f"／同一 LP 重複 {excluded_overlap_days} 日除外"
            if excluded_overlap_days > 0
            else ""
        )
        short_l1 = (
            f"①遷移率＝フォーム÷セッション ／ ②完了率＝GA4本申込÷フォーム ／ 未遷移＝回数差概算 ｜ "
            f"必要日次セッション【推定】＝必要日次申込（{fmt_float(volume_ctx.required_daily_applications, 1, '件/日')}）÷ "
            f"募集全体実申込CVR（{fmt_pct(volume_ctx.term_overall_actual_cvr, 2)}）（終点 {volume_ctx.recent_7d_window_end}{overlap_note}）"
        )
    else:
        v1, v2 = st.columns(2)
        v1.metric(
            "選択期間の 1 日平均セッション（全チャネル）",
            fmt_float(volume_ctx.selected_period_avg_daily_sessions, 0, " /日", LABEL_NOT_CALCULABLE),
            help=f"選択期間の GA4 稼働 {volume_ctx.selected_period_active_days} 日間の 1 日あたり全チャネル合計セッション数。",
        )
        v2.metric(
            "完了済み他募集回の平均日次セッション【参考値】",
            fmt_float(volume_ctx.completed_avg_daily_sessions, 0, " /日", LABEL_NOT_CALCULABLE),
            help=f"完了済み他募集回（{volume_ctx.completed_term_count} 回）の平均日次セッション数（規模の参考目安）。",
        )
        short_l1 = "定義：①遷移率＝フォーム遷移÷セッション ／ ②完了率＝GA4本申込÷フォーム遷移 ／ 実申込CVR＝申込実数÷合計セッション（別軸分離）"

    render_section_footer(
        short_note=short_l1,
        popover_label="❓ 補足・定義",
        popover_md=(
            "- **実測 vs GA4 の使い分け**：左のファネルは GA4 計測値、右の突合枠は申込システム確定実数（真値）ベースです（混同防止のため別枠分離）。\n"
            "- **未遷移数（差分・概算）**：GA4 のセッション数とイベント回数の差であり、厳密な人数・セッション離脱数ではありません。\n"
            "- **真のフォーム離脱 vs GA4 計測障害**：GA4 ②完了率と「実申込÷フォーム遷移率」が同時に低下していれば真のフォーム離脱、GA4 のみ低下なら計測側の異常と判断できます（週次内訳は下の折りたたみ参照）。\n"
            "- **入口ボリューム【推定値】**：募集中講座では M-3 の必要日次申込数と全体実申込 CVR から必要セッション数を逆算し、人数不足か率低下かを切り分けます。"
        ),
    )

    # --- 週次 実測 vs GA4 突合表（日次非表示・タグ障害と真の離脱の切り分け） ---
    with st.expander(
        f"📋 週次 実測 vs GA4 突合表（真のフォーム離脱 vs GA4 計測障害の切り分け） {BADGE_MEASUREMENT_RATE}",
        expanded=False,
    ):
        st.caption(
            "日次単位では計測タイミングのズレにより GA4 本申込が実申込数を上回る日（100% 超）が発生するため、"
            "本表は **週次（共通日ベース）のみ** で算出しています。GA4 ②申込完了率と「実申込÷フォーム遷移率」が同時に低下した週は"
            "真のフォーム離脱・障害、GA4 のみ低下した週は計測側の異常と判断できます。"
        )
        wk_df = res.overall.weekly_measurement_df
        if wk_df.empty:
            st.info("週次の突合データがありません。")
        else:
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


@st.fragment
def _render_layer2_channel_structure_fragment(
    channel_summary_df: pd.DataFrame,
    master_df: pd.DataFrame,
    term_channel_summaries_df: pd.DataFrame,
    term_id: str,
    course_name: str,
    period_label: str,
    reference_date: str,
) -> None:
    """第 2 層：チャネル別の特徴（どの流入元が強く、どこに余地があるか？）。"""
    render_section_header(
        title=f"2. チャネル別の特徴：どの流入元が強く、どこに余地があるか？（{course_name}｜{period_label}）",
        badges=[BADGE_GA4, BADGE_REFERENCE_BENCHMARK],
        box_variant="ga4",
    )

    if channel_summary_df.empty:
        st.warning("選択したチャネル・期間に該当する GA4 データがありません。")
        return

    prev_row = find_previous_term(master_df, term_id)
    if prev_row is not None:
        prev_tid = str(prev_row["term_id"])
        bench_options = ["previous_term", "completed_all", "none"]
        bench_labels = {
            "previous_term": f"前回募集回（{prev_tid}）",
            "completed_all": "完了済み他募集回の合算平均【参考値】",
            "none": "比較基準なし",
        }
        default_idx = 0
    else:
        st.info(
            f"ℹ️ {course_name}（{term_id}）には同一講座の前回募集データがありません。"
            "必要に応じて「完了済み他募集回の合算平均【参考値】」を比較基準に選択できます。"
        )
        bench_options = ["none", "completed_all"]
        bench_labels = {
            "none": "比較基準なし（前回募集なし）",
            "completed_all": "完了済み他募集回の合算平均【参考値】",
        }
        default_idx = 0

    selected_bench_mode = st.radio(
        "期間合計ベンチマーク（構造の平常確認用）",
        options=bench_options,
        format_func=lambda m: bench_labels[m],
        horizontal=True,
        index=default_idx,
        key=f"funnel_bench_mode_{term_id}",
    )

    benchmark: FunnelBenchmarkResult = build_funnel_benchmark(
        master_df=master_df,
        term_channel_summaries_df=term_channel_summaries_df,
        term_id=term_id,
        reference_date=reference_date,
        mode=selected_bench_mode,
    )

    funnel_tbl = build_channel_funnel_table(
        channel_summary_df=channel_summary_df,
        benchmark=benchmark,
        min_benchmark_denom=FUNNEL_MIN_BENCHMARK_DENOMINATOR,
        flat_threshold_pt=FUNNEL_BENCHMARK_FLAT_THRESHOLD_PT,
    )

    # 全体平均（選択チャネル合計・GA4 取得済みチャネルの合算率）
    ga4_tbl = funnel_tbl[funnel_tbl["has_ga4_data"].astype(bool)]
    tot_s = float(ga4_tbl["sessions"].sum()) if not ga4_tbl.empty else 0.0
    tot_f = float(ga4_tbl["form_start"].sum()) if not ga4_tbl.empty else 0.0
    tot_a = float(ga4_tbl["application_submit"].sum()) if not ga4_tbl.empty else 0.0
    avg_form_pct = (tot_f / tot_s * 100.0) if tot_s > 0 else None
    avg_submit_pct = (tot_a / tot_f * 100.0) if tot_f > 0 else None

    # --- 1) チャネル別 2 軸散布図（バブルサイズ＝セッション数、象限レッテルなし、チャネル名常時表示） ---
    plot_df = funnel_tbl[
        funnel_tbl["form_start_rate"].notna() & funnel_tbl["submit_completion_rate"].notna()
    ].copy()
    if not plot_df.empty:
        st.markdown(
            f"**チャネル別 ①フォーム遷移率 × ②申込完了率マップ**（円の大きさ＝セッション数） {render_badge_html(BADGE_GA4)}",
            unsafe_allow_html=True,
        )
        max_sess = max(float(plot_df["sessions"].max()), 1.0)
        # 面積がセッション数におおむね比例するよう平方根スケール（最小 14px〜最大 46px）
        sizes = [14.0 + 32.0 * float(np.sqrt(max(float(s), 0.0) / max_sess)) for s in plot_df["sessions"]]
        # チャネル名が重なりにくいよう位置を交互に微調整
        text_positions = [
            "top center" if idx % 2 == 0 else "bottom center" for idx in range(len(plot_df))
        ]

        fig_bubble = go.Figure()
        for idx, r in enumerate(plot_df.itertuples(index=False)):
            ch = str(r.channel_group)
            x_pct = float(r.form_start_rate) * 100.0
            y_pct = float(r.submit_completion_rate) * 100.0
            fig_bubble.add_trace(
                go.Scatter(
                    x=[x_pct],
                    y=[y_pct],
                    mode="markers+text",
                    name=ch,
                    text=[ch],
                    textposition=text_positions[idx],
                    textfont=dict(size=11, color="#0f172a"),
                    marker=dict(
                        size=sizes[idx],
                        color=CHANNEL_COLOR_MAP.get(ch, "#64748b"),
                        opacity=0.82,
                        line=dict(width=1.5, color="#ffffff"),
                    ),
                    hovertemplate=(
                        f"<b>{ch}</b><br>"
                        f"①フォーム遷移率: {x_pct:.1f}%<br>"
                        f"②申込完了率: {y_pct:.1f}%<br>"
                        f"セッション: {int(r.sessions):,}（構成比 {fmt_pct(r.sessions_share, 1)}）<br>"
                        f"GA4 本申込: {int(r.application_submit):,}（構成比 {fmt_pct(r.submit_share, 1)}）"
                        "<extra></extra>"
                    ),
                )
            )

        if avg_form_pct is not None:
            fig_bubble.add_vline(
                x=avg_form_pct,
                line_dash="dot",
                line_color="#64748b",
                line_width=1.4,
                annotation_text=f"全体平均 ① {avg_form_pct:.1f}%",
                annotation_position="top right",
                annotation_font_size=11,
                annotation_font_color="#334155",
                annotation_bgcolor="rgba(255,255,255,0.85)",
            )
        if avg_submit_pct is not None:
            fig_bubble.add_hline(
                y=avg_submit_pct,
                line_dash="dot",
                line_color="#64748b",
                line_width=1.4,
                annotation_text=f"全体平均 ② {avg_submit_pct:.1f}%",
                annotation_position="bottom right",
                annotation_font_size=11,
                annotation_font_color="#334155",
                annotation_bgcolor="rgba(255,255,255,0.85)",
            )

        y_min_val = float(plot_df["submit_completion_rate"].min()) * 100.0
        y_max_val = float(plot_df["submit_completion_rate"].max()) * 100.0
        y_pad = max((y_max_val - y_min_val) * 0.35, 3.0)
        x_min_val = float(plot_df["form_start_rate"].min()) * 100.0
        x_max_val = float(plot_df["form_start_rate"].max()) * 100.0
        x_pad = max((x_max_val - x_min_val) * 0.2, 2.5)

        fig_bubble.update_layout(
            xaxis_title="① フォーム遷移率（LP→フォーム, %）",
            yaxis_title="② 申込完了率（フォーム→本申込, %）",
            xaxis=dict(range=[max(0.0, x_min_val - x_pad), x_max_val + x_pad]),
            yaxis=dict(range=[max(0.0, y_min_val - y_pad), y_max_val + y_pad]),
            height=380,
            margin=dict(t=35, b=55, l=55, r=25),
            showlegend=False,
        )
        st.plotly_chart(fig_bubble, width="stretch", config={"displaylogo": False})
        if x_max_val > 100.0 or y_max_val > 100.0:
            st.warning(
                "⚠️ GA4 のイベント件数逆転（例：`form_start > sessions` や `application_submit > form_start`）により、"
                "100% を超える転換率のチャネルが含まれています（丸め・切り捨てせずそのまま描画しています）。"
            )

    # --- 2) チャネル別ファネル比較テーブル（各段階件数＋離脱ボリューム・構成比ギャップ・ベンチマーク） ---
    st.markdown(
        f"**チャネル別 ファネル件数・構成比・過去比較表** {render_badge_html(BADGE_GA4)}",
        unsafe_allow_html=True,
    )

    def _fmt_ga4_count(val: object, has_data: bool) -> str:
        if not has_data:
            return "未取得（—）"
        return fmt_int(val)

    has_flags = funnel_tbl["has_ga4_data"].astype(bool).tolist()
    disp_cols: dict[str, object] = {
        "チャネル": funnel_tbl["channel_group"],
        "セッション": [_fmt_ga4_count(v, h) for v, h in zip(funnel_tbl["sessions"], has_flags)],
        "フォーム(GA4)": [_fmt_ga4_count(v, h) for v, h in zip(funnel_tbl["form_start"], has_flags)],
        "本申込(GA4)": [
            _fmt_ga4_count(v, h) for v, h in zip(funnel_tbl["application_submit"], has_flags)
        ],
        "①遷移率": funnel_tbl["form_start_rate"].map(
            lambda v: fmt_pct(v, 1, LABEL_NOT_CALCULABLE)
        ),
        "LP未遷移": [_fmt_ga4_count(v, h) for v, h in zip(funnel_tbl["untransitioned_lp"], has_flags)],
        "②完了率": funnel_tbl["submit_completion_rate"].map(
            lambda v: fmt_pct(v, 1, LABEL_NOT_CALCULABLE)
        ),
        "フォーム未遷移": [
            _fmt_ga4_count(v, h) for v, h in zip(funnel_tbl["untransitioned_form"], has_flags)
        ],
        "流入比": funnel_tbl["sessions_share"].map(
            lambda v: fmt_pct(v, 1, LABEL_NOT_CALCULABLE)
        ),
        "申込比": funnel_tbl["submit_share"].map(
            lambda v: fmt_pct(v, 1, LABEL_NOT_CALCULABLE)
        ),
        "構成比差": funnel_tbl["share_gap_pt"].map(
            lambda v: fmt_signed_pct_pt(v, 1, LABEL_NOT_CALCULABLE)
        ),
    }
    if benchmark.mode != "none":
        disp_cols["①基準比"] = [
            _format_bench_diff_cell(d, lvl)
            for d, lvl in zip(funnel_tbl["bench_form_diff_pt"], funnel_tbl["bench_form_level"])
        ]
        disp_cols["②基準比"] = [
            _format_bench_diff_cell(d, lvl)
            for d, lvl in zip(funnel_tbl["bench_submit_diff_pt"], funnel_tbl["bench_submit_level"])
        ]

    st.dataframe(pd.DataFrame(disp_cols), width="stretch", hide_index=True)

    bench_short = (
        f"比較基準：{benchmark.label}（全体参考 ①{fmt_pct(benchmark.overall_form_start_rate, 1)} / ②{fmt_pct(benchmark.overall_submit_completion_rate, 1)}）｜"
        if benchmark.mode != "none"
        else ""
    )
    render_section_footer(
        short_note=f"{bench_short}全件数・率は GA4 計測値（未取得は「未取得（—）」）／ 構成比差＝申込比−流入比",
        popover_label="❓ 補足・定義",
        popover_md=(
            "- **散布図の見方**：右に行くほど LP→フォーム遷移率（①）が高く、上に行くほどフォーム→申込完了率（②）が高いチャネルです。破線は選択チャネル合計の平均です。\n"
            "- **構成比差**：プラスは「流入の割に申込貢献が高い効率的なチャネル」、マイナスは「流入は多いが申込率が相対的に低いチャネル」を示します。\n"
            f"- **過去ベンチマーク**：期間合計の構造が平常かどうかの確認用です（短期障害は期間合計では埋もれるため、下の「3. 時期別の変化」で確認します）。±{FUNNEL_BENCHMARK_FLAT_THRESHOLD_PT * 100:.1f}pt 未満は「同水準」、分母 {FUNNEL_MIN_BENCHMARK_DENOMINATOR} 件未満は「母数不足」とします。\n"
            "- **未遷移（概算）**：GA4 イベント回数との差であり、厳密な人数・セッション離脱数ではありません。"
        ),
    )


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

    c1, c2, c3 = st.columns([2, 2, 2])
    with c1:
        hide_unassigned = st.checkbox(
            "少量チャネル（Unassigned）を除外（ノイズ軽減）",
            value=True,
            key="funnel_hide_unassigned",
            help="Unassigned は日次フォーム遷移数の中央値が 9 件と小さく乱高下しやすいため、グラフから除外します。",
        )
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

    # 案 A：期間内で ②申込完了率が最も低かった 7 日間の事実メモ（1 行）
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
        # 1) 個別チャネル線（1 チャネル単独選択時は合計線と完全一致するため重複描画しない）
        if show_individual and not ch_df.empty and n_ind > 1:
            for ch in ind_channels:
                sub = ch_df[ch_df["channel_group"] == ch].sort_values("date")
                y_pct = pd.to_numeric(sub[rate_col], errors="coerce") * 100.0
                denoms = pd.to_numeric(sub[denom_col], errors="coerce")
                low_mask = sub[low_col].fillna(False).astype(bool)

                # 通常母数のみ線で描画（低母数 < 10 点は線を切ってグレー小点で別描画し、乱高下ノイズを視認分離）
                y_normal = y_pct.where(~low_mask, np.nan)
                mode = (
                    "lines+markers"
                    if (granularity == GRANULARITY_WEEKLY or has_isolated_valid_point(y_normal))
                    else "lines"
                )
                custom_d = denoms.fillna(0).to_numpy()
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
                        customdata=custom_d,
                        hovertemplate=(
                            f"{ch}: %{{y:.1f}}%（分母 {denom_label}: %{{customdata:,.0f}}件）<extra></extra>"
                        ),
                    ),
                    row=row_idx,
                    col=1,
                )

                low_sub = sub[low_mask & y_pct.notna()]
                if not low_sub.empty:
                    has_any_low_n = True
                    low_y = pd.to_numeric(low_sub[rate_col], errors="coerce") * 100.0
                    low_d = pd.to_numeric(low_sub[denom_col], errors="coerce").fillna(0).to_numpy()
                    fig.add_trace(
                        go.Scatter(
                            x=low_sub["date"],
                            y=low_y,
                            mode="markers",
                            name=f"低母数（分母<{FUNNEL_MIN_DENOMINATOR_POINT}件）",
                            legendgroup="low_n_points",
                            showlegend=False,
                            marker=dict(color="#94a3b8", size=5, symbol="circle-open"),
                            customdata=low_d,
                            hovertemplate=(
                                f"{ch} [低母数]: %{{y:.1f}}%（分母 {denom_label}: %{{customdata:,.0f}}件）<extra></extra>"
                            ),
                        ),
                        row=row_idx,
                        col=1,
                    )

        # 2) 7 日ローリング時の選択チャネル合計 日次生値オーバーレイ（低母数点は白抜き灰色で分離）
        if show_daily_overlay and granularity == GRANULARITY_ROLLING_7D and not ov_df.empty:
            ov_y = pd.to_numeric(ov_df[rate_col], errors="coerce") * 100.0
            ov_d = pd.to_numeric(ov_df[denom_col], errors="coerce")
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
                has_any_low_n = True
                fig.add_trace(
                    go.Scatter(
                        x=ov_low_sub["date"],
                        y=pd.to_numeric(ov_low_sub[rate_col], errors="coerce") * 100.0,
                        mode="markers",
                        name=f"低母数（分母<{FUNNEL_MIN_DENOMINATOR_POINT}件）",
                        legendgroup="low_n_points",
                        showlegend=False,
                        marker=dict(color="#94a3b8", size=5, symbol="circle-open"),
                        customdata=pd.to_numeric(ov_low_sub[denom_col], errors="coerce").fillna(0).to_numpy(),
                        hovertemplate=(
                            f"合計（日次生値）[低母数]: %{{y:.1f}}%（分母 {denom_label}: %{{customdata:,.0f}}件）<extra></extra>"
                        ),
                    ),
                    row=row_idx,
                    col=1,
                )

        # 3) 主役：選択チャネル合計（太線・濃紺、低母数点は線から切り離して白抜き灰色で描画）
        if not tot_df.empty:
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
                has_any_low_n = True
                fig.add_trace(
                    go.Scatter(
                        x=tot_low_sub["date"],
                        y=pd.to_numeric(tot_low_sub[rate_col], errors="coerce") * 100.0,
                        mode="markers",
                        name=f"低母数（分母<{FUNNEL_MIN_DENOMINATOR_POINT}件）",
                        legendgroup="low_n_points",
                        showlegend=False,
                        marker=dict(color="#94a3b8", size=6, symbol="circle-open"),
                        customdata=pd.to_numeric(tot_low_sub[denom_col], errors="coerce").fillna(0).to_numpy(),
                        hovertemplate=(
                            f"選択チャネル合計 [低母数]: %{{y:.1f}}%（分母 {denom_label}: %{{customdata:,.0f}}件）<extra></extra>"
                        ),
                    ),
                    row=row_idx,
                    col=1,
                )

        # 4) 期間平均水平点線（右寄せ背景付きラベルで左端データ線始点との接触を回避）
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

    fig.update_xaxes(
        title_text="週開始日" if granularity == GRANULARITY_WEEKLY else None,
        row=2,
        col=1,
    )
    fig.update_layout(
        height=640,
        hovermode="x unified",
        margin=dict(t=45, b=95, l=55, r=20),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.11,
            xanchor="center",
            x=0.5,
            title_text="",
        ),
    )
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})

    low_n_short = (
        f"／白抜き灰丸＝低母数（分母<{FUNNEL_MIN_DENOMINATOR_POINT}件）"
        if has_any_low_n
        else ""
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


def render_page_funnel(
    on_go_import: Callable[[], None],
    on_open_dashboard: Callable[[str], None] | None = None,
) -> None:
    """画面 3：キーイベント別ファネル分析（R-1）を描画する。"""
    st.title("🔍 キーイベント別 ファネル分析")

    db_path = get_active_db_path()
    ctx = load_sidebar_context_cached(str(db_path))
    summary: dict[str, object] = ctx["summary"]  # type: ignore[assignment]
    if not summary.get("has_core_data"):
        render_empty_db_guide(on_go_import)
        return

    render_page_guide(
        summary="講座 LP から申込完了までのどの段階で人が減っているかを診断する画面です（上から順に確認します）。",
        steps=[
            ("1. 全体の状況", "人数不足か、申込率の低下か"),
            ("2. チャネル別の特徴", "どの流入元が強く、どこに余地があるか"),
            ("3. 時期別の変化", "いつ・どの段階で急に悪化したか"),
        ],
    )

    master_df: pd.DataFrame = ctx["master"]  # type: ignore[assignment]
    ref_date = str(summary["reference_date"])

    # --- M-2 / M-3 とのフィルタ状態共有（ページ遷移時のみ shared_* から復元） ---
    term_ids = list(master_df["term_id"])
    term_labels = {
        str(r.term_id): f"{r.course_name} ({r.term_id}｜{r.recruitment_start}〜{r.recruitment_end})"
        for r in master_df.itertuples(index=False)
    }

    just_entered = st.session_state.get("last_rendered_page") != PAGE_ID_FUNNEL
    st.session_state["last_rendered_page"] = PAGE_ID_FUNNEL

    if "pending_term_id" in st.session_state:
        pending_tid = st.session_state.pop("pending_term_id")
        if pending_tid in term_ids:
            st.session_state["funnel_term_select"] = pending_tid
            st.session_state["selected_term_id"] = pending_tid

    shared_tid = st.session_state.get("selected_term_id")
    if (
        just_entered
        or "funnel_term_select" not in st.session_state
        or st.session_state["funnel_term_select"] not in term_ids
    ):
        st.session_state["funnel_term_select"] = (
            shared_tid if shared_tid in term_ids else term_ids[0]
        )

    start_str: str | None = None
    end_str: str | None = None

    with st.container(border=True, key="card_funnel_filter_top"):
        f_col1, f_col2 = st.columns([3, 2])
        with f_col1:
            selected_term_id = st.selectbox(
                "① 講座（募集回）を選択",
                options=term_ids,
                format_func=lambda tid: term_labels[tid],
                key="funnel_term_select",
            )
            st.session_state["selected_term_id"] = selected_term_id

        term_row = master_df[master_df["term_id"] == selected_term_id].iloc[0]
        course_id = str(term_row["course_id"])
        course_name = str(term_row["course_name"])
        lp = str(term_row["landing_page"])
        rec_start = str(term_row["recruitment_start"])
        rec_end = str(term_row["recruitment_end"])
        eff_rec_end = min(rec_end, ref_date) if rec_start <= ref_date else rec_end

        filter_meta = load_term_filter_meta_cached(
            str(db_path),
            course_id=course_id,
            term_id=selected_term_id,
            landing_page=lp,
            rec_start=rec_start,
            eff_rec_end=eff_rec_end,
        )
        lp_min_date: str | None = filter_meta["lp_min_date"]  # type: ignore[assignment]
        lp_max_date: str | None = filter_meta["lp_max_date"]  # type: ignore[assignment]
        lp_channels: list[str] = filter_meta["lp_channels"]  # type: ignore[assignment]
        common_max: str | None = filter_meta["common_max_date"]  # type: ignore[assignment]

        default_end = max(rec_start, eff_rec_end)
        if common_max and rec_start <= common_max <= default_end:
            default_end = common_max

        include_out_wkey = f"funnel_include_out_{selected_term_id}"
        if just_entered or include_out_wkey not in st.session_state:
            st.session_state[include_out_wkey] = get_shared_include_out(selected_term_id)
        include_out_current = bool(st.session_state.get(include_out_wkey, False))

        if include_out_current:
            min_avail, max_avail = compute_safe_out_of_period_bounds(
                term_row=term_row,
                master_df=master_df,
                lp_min_date=lp_min_date,
                lp_max_date=lp_max_date,
                eff_rec_end=max(rec_start, eff_rec_end),
            )
        else:
            min_avail = rec_start
            max_avail = max(rec_start, eff_rec_end)

        date_wkey = f"funnel_date_range_{selected_term_id}_{include_out_current}"
        shared_range = get_shared_date_range(
            term_id=selected_term_id,
            include_out=include_out_current,
            min_avail=min_avail,
            max_avail=max_avail,
            default_start=rec_start,
            default_end=default_end,
        )
        sanitize_date_range_state(
            widget_key=date_wkey,
            min_avail=min_avail,
            max_avail=max_avail,
            fallback_range=shared_range,
            force_reset=just_entered,
        )

        with f_col2:
            date_val = st.date_input(
                "② 集計期間を選択",
                min_value=str_to_date(min_avail),
                max_value=str_to_date(max_avail),
                key=date_wkey,
            )
            start_str, end_str = parse_date_range_selection(date_val)
            save_shared_date_range(selected_term_id, include_out_current, start_str, end_str)

        opt_l, opt_r = st.columns([2, 1])
        with opt_l:
            new_include_out = st.checkbox(
                "募集期間外も含めて期間選択する（既定 OFF）",
                key=include_out_wkey,
                help="募集期間外は申込フォーム閉鎖中のため本申込 0 件です。同一 LP を使う別募集回の期間は自動除外されます。",
            )
            save_shared_include_out(selected_term_id, bool(new_include_out))
        with opt_r:
            if on_open_dashboard is not None:
                if st.button(
                    "📈 M-2 ダッシュボードへ",
                    key="funnel_go_dashboard_btn",
                    width="stretch",
                ):
                    on_open_dashboard(selected_term_id)
                    st.rerun()

    if start_str is None or end_str is None:
        st.info("集計期間が未選択です。上の **「② 集計期間を選択」** から開始日・終了日を選択してください。")
        return

    available_channels = sorted(
        set(lp_channels).union(set(ALL_KNOWN_CHANNELS))
        if lp_channels
        else set(ALL_KNOWN_CHANNELS),
        key=lambda c: ALL_KNOWN_CHANNELS.index(c) if c in ALL_KNOWN_CHANNELS else 999,
    )

    ch_wkey = f"funnel_channels_{selected_term_id}"
    if just_entered or ch_wkey not in st.session_state:
        st.session_state[ch_wkey] = get_shared_channels(selected_term_id, available_channels)

    gran_wkey = "funnel_granularity_radio"
    if just_entered or gran_wkey not in st.session_state:
        shared_g = get_shared_granularity()
        st.session_state[gran_wkey] = (
            shared_g if shared_g in GRANULARITY_OPTIONS else GRANULARITY_ROLLING_7D
        )

    # 冒頭の「いまの結論サマリー」スロット（データ読み込み後に赤／黄／緑の 1 行結論を描画）
    conclusion_slot = st.empty()

    # 第 1 層カード（③チャネル絞り込みより上に配置し「全体サマリーがチャネル絞り込みで動かない」ことを構造で明示）
    layer1_container = st.container(border=True, key="card_funnel_layer1")

    with st.container(border=True, key="card_funnel_filter_channel"):
        ch_col, gr_col = st.columns([3, 2])
        with ch_col:
            selected_channels = st.multiselect(
                "③ 流入チャネルで絞り込み（下の第 2 層・第 3 層に連動）",
                options=available_channels,
                key=ch_wkey,
            )
            save_shared_channels(selected_term_id, selected_channels)
        with gr_col:
            granularity = st.radio(
                "④ 時系列グラフの表示粒度（第 3 層に連動）",
                options=list(GRANULARITY_OPTIONS),
                format_func=lambda g: GRANULARITY_LABELS[g],
                horizontal=True,
                key=gran_wkey,
                help="7 日ローリング合算は単純な日次率の平均ではなく「直近 7 日合計分子 ÷ 直近 7 日合計分母」で算出します。",
            )
            save_shared_granularity(granularity)

    # M-2 と完全同一キーでキャッシュ再利用（ページ移動時の再計算・再クエリを回避）
    res = load_dashboard_analysis_cached(
        str(db_path),
        term_id=selected_term_id,
        start_date=start_str,
        end_date=end_str,
        selected_channels=tuple(selected_channels),
        reference_date=ref_date,
    )
    aux = load_funnel_auxiliary_cached(str(db_path), selected_term_id, ref_date)
    progress_df, _ = load_progress_analysis_cached(str(db_path), ref_date)
    prog_matches = progress_df[progress_df["term_id"] == selected_term_id]
    progress_row = prog_matches.iloc[0] if not prog_matches.empty else None

    # 選択期間の GA4 稼働日数（常に全チャネル合計の日付集合から算出：チャネル絞り込みの影響を受けない）
    daily_sess_df: pd.DataFrame = aux["term_all_ch_daily_sessions"]  # type: ignore[assignment]
    sel_ga4_days = int(res.overall.ga4_active_days)

    volume_ctx = compute_funnel_volume_context(
        term_id=selected_term_id,
        selected_period_total_sessions=res.overall.total_sessions,
        selected_period_ga4_days=sel_ga4_days,
        term_all_ch_daily_sessions_df=daily_sess_df,
        term_overall_actual_cvr=aux["term_overall_actual_cvr"],  # type: ignore[arg-type]
        progress_row=progress_row,
        completed_overall_summaries_df=aux["completed_overall_summaries"],  # type: ignore[arg-type]
        reference_date=ref_date,
        term_recruitment_end=rec_end,
    )

    period_label = f"{start_str}〜{end_str}"

    # --- 冒頭「いまの結論サマリー」（第 3 層と除外条件を一致させ、判定不能時に偽の緑を出さない） ---
    banner_hide_unassigned = bool(st.session_state.get("funnel_hide_unassigned", True))
    worst_summary = find_lowest_completion_7d_window(
        channel_daily_df=res.channel_daily_df,
        display_start_date=res.overall.start_date,
        display_end_date=res.overall.end_date,
        hide_unassigned=banner_hide_unassigned,
        min_form_start=FUNNEL_MIN_BENCHMARK_DENOMINATOR,
    )
    vol_judged = (
        volume_ctx.is_active_term
        and volume_ctx.daily_session_sufficiency_ratio is not None
    )
    comp_judged = worst_summary.available and (worst_summary.diff_pt is not None)
    ch_scope_txt = (
        f"選択 {len(selected_channels)} チャネル"
        + ("・Unassigned 除外" if banner_hide_unassigned else "・Unassigned 含む")
    )

    with conclusion_slot.container():
        if not res.overall.has_ga4_data:
            render_conclusion_banner(
                level="info",
                headline=f"⬜ {course_name}（{selected_term_id}）：選択期間の GA4 データが未取得です",
                detail=f"対象期間：{period_label}。集計期間を見直すか、データ取り込み画面から GA4 CSV を投入してください。",
            )
        elif len(selected_channels) == 0:
            render_conclusion_banner(
                level="info",
                headline=f"⬜ {course_name}（{selected_term_id}）：流入チャネルが未選択のため判定できません",
                detail="下の「③ 流入チャネルで絞り込み」から 1 つ以上のチャネルを選択してください。",
            )
        elif vol_judged and volume_ctx.daily_session_sufficiency_ratio < 0.85:  # type: ignore[operator]
            render_conclusion_banner(
                level="danger",
                headline=(
                    f"🔴 {course_name}（{selected_term_id}）：集客人数（セッション）が大幅に不足しています"
                    f"（充足率 {volume_ctx.daily_session_sufficiency_ratio * 100:.1f}%）"
                ),
                detail=(
                    f"終点 {volume_ctx.recent_7d_window_end} の直近 7 日平均（取得 {volume_ctx.recent_7d_days}/7 日）："
                    f"{fmt_float(volume_ctx.recent_7d_daily_sessions, 0, ' /日')} vs 必要目安 "
                    f"{fmt_float(volume_ctx.required_daily_sessions_estimate, 0, ' /日')}【推定値】。"
                    "申込率が平常水準であれば、LP 改修より集客量・広告投下の拡大が最優先です。"
                ),
            )
        elif comp_judged and worst_summary.diff_pt <= -0.03:  # type: ignore[operator]
            render_conclusion_banner(
                level="warning",
                headline=(
                    f"🟡 {course_name}（{selected_term_id}）：{worst_summary.window_start}〜{worst_summary.window_end} に"
                    f"フォーム後の申込完了率（②）が大きく低下しています（{worst_summary.completion_rate * 100:.1f}%｜期間平均比 {worst_summary.diff_pt * 100:+.1f}pt）"
                ),
                detail=(
                    f"対象：{period_label}（{ch_scope_txt}）。"
                    "下の「3. 時期別の変化」で、全チャネル一斉の低下（フォーム障害疑い）か特定チャネルのみの低下かを確認してください。"
                ),
            )
        elif not vol_judged and not comp_judged:
            render_conclusion_banner(
                level="info",
                headline=f"⬜ {course_name}（{selected_term_id}）：判定材料が不足しているため自動判定を行っていません",
                detail=(
                    f"対象：{period_label}（{ch_scope_txt}）。"
                    f"{worst_summary.note}（入口ボリューム判定は募集中かつ直近 7 日データ・実申込 CVR 取得時のみ対象）"
                ),
            )
        else:
            judged_items: list[str] = []
            unjudged_items: list[str] = []
            if vol_judged:
                judged_items.append(
                    f"入口ボリューム（終点 {volume_ctx.recent_7d_window_end}・充足率 {volume_ctx.daily_session_sufficiency_ratio * 100:.1f}%）"
                )
            elif volume_ctx.is_active_term:
                unjudged_items.append("入口ボリューム（データ不足）")
            if comp_judged:
                judged_items.append(f"②申込完了率 7 日合算（{period_label}・{ch_scope_txt}）")
            else:
                unjudged_items.append("②申込完了率 7 日合算（期間/母数不足）")
            unjudged_txt = f" ／ 未判定：{'・'.join(unjudged_items)}" if unjudged_items else ""
            render_conclusion_banner(
                level="ok",
                headline=f"🟢 {course_name}（{selected_term_id}）：判定可能な指標で大きな悪化サインは検知されていません",
                detail=f"判定済み：{'、'.join(judged_items)}{unjudged_txt}。下の「2. チャネル別の特徴」で効率差を確認できます。",
            )

    # --- 第 1 層描画 ---
    with layer1_container:
        if res.overall.includes_out_of_period:
            st.warning(
                f"選択期間（{period_label}）に**募集期間外（{rec_start}〜{rec_end} の外）**が含まれています。"
                "募集期間外はフォーム閉鎖中のため転換率が低く表示されます。"
            )
        _render_layer1_overall_funnel(
            res=res,
            volume_ctx=volume_ctx,
            course_name=course_name,
            period_label=period_label,
            excluded_overlap_days=int(aux.get("excluded_overlap_days", 0)),
        )

    # --- 第 2 層描画 ---
    with st.container(border=True, key="card_funnel_layer2"):
        _render_layer2_channel_structure_fragment(
            channel_summary_df=res.channel_summary_df,
            master_df=master_df,
            term_channel_summaries_df=aux["term_channel_summaries"],  # type: ignore[arg-type]
            term_id=selected_term_id,
            course_name=course_name,
            period_label=period_label,
            reference_date=ref_date,
        )

    # --- 第 3 層描画 ---
    with st.container(border=True, key="card_funnel_layer3"):
        ch_src_df = (
            res.rolling_channel_daily_df
            if granularity == GRANULARITY_ROLLING_7D and not res.rolling_channel_daily_df.empty
            else res.channel_daily_df
        )
        _render_layer3_dual_timeseries_fragment(
            channel_daily_df=ch_src_df,
            granularity=granularity,
            display_start_date=res.overall.start_date,
            display_end_date=res.overall.end_date,
            gap_dates=res.calendar_gap_dates,
            course_name=course_name,
            period_label=period_label,
        )

    # --- 診断ガイド・指標定義・本番導入フォールバック説明 ---
    with st.expander("📖 ファネル分析の見方（3 軸診断ガイド）・指標定義・本番導入時の設計", expanded=False):
        st.markdown(
            """
            #### 原因を切り分ける 3 つの軸
            1. **段階（上段 ① vs 下段 ②）**: LP→フォーム遷移（①）の悪化か、フォーム→本申込（②）の悪化かを確認します。
            2. **広がり（全チャネル共通 vs 単一チャネル）**: 個別チャネル線を重ねて、全チャネル一斉に悪化した障害（例：`A-2026A` の 8/12〜16）か、特定チャネル固有の事象＋構成比変化（例：`C-2026` の 6/20〜21 Organic Social）かを切り分けます。
            3. **量の変化（入口ボリューム）**: 転換率 ①・② が平常水準でも、第 1 層の「必要日次セッション数【推定値】」を大きく下回っている場合（例：`D-2026A`）は、LP 改修ではなく集客量・広告投下の拡大が優先課題となります。

            #### 本番環境で GA4 本申込イベントが無い場合の設計方針
            - 本アプリは提供ダミーデータ仕様に従い、チャネル別 3 段階（`sessions → form_start → application_submit`）を表示しつつ、全体ファネル第 3 段に申込システム実数【実測】を並置しています。
            - 本番環境で外部遷移先（Omnicampus）の本申込が GA4 で計測できない場合は、チャネル別は **2 段階（LP到達 → フォーム遷移）** に切り替え、本申込は **講座全体の申込システム実数【実測】** で突合する構成へそのまま移行できます。
            """
        )
