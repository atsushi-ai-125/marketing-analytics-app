"""画面 3（R-1）第 2 層：チャネル別の特徴（2 軸散布図・ファネル比較表・過去ベンチマーク）の描画。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics.constants import (
    BADGE_GA4,
    BADGE_REFERENCE_BENCHMARK,
    CHANNEL_COLOR_MAP,
    FUNNEL_BENCHMARK_FLAT_THRESHOLD_PT,
    FUNNEL_MIN_BENCHMARK_DENOMINATOR,
    LABEL_NOT_CALCULABLE,
)
from src.analytics.funnel import (
    FunnelBenchmarkResult,
    build_channel_funnel_table,
    build_funnel_benchmark,
    find_previous_term,
)
from src.ui.components import (
    fmt_int,
    fmt_pct,
    fmt_signed_pct_pt,
    render_badge_html,
    render_section_footer,
    render_section_header,
)


def _format_bench_diff_cell(diff_pt: object, level: str) -> str:
    if level in ("—", "母数不足"):
        return level
    if diff_pt is None or pd.isna(diff_pt):
        return "—"
    return f"{fmt_signed_pct_pt(diff_pt, 1)}（{level}）"


def _add_bubble_avg_lines(
    fig_bubble: go.Figure,
    avg_form_pct: float | None,
    avg_submit_pct: float | None,
) -> None:
    """2 軸散布図に全体平均（①・②）の破線およびラベル注釈を追加する。"""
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


def _build_channel_bubble_figure(
    plot_df: pd.DataFrame,
    avg_form_pct: float | None,
    avg_submit_pct: float | None,
) -> tuple[go.Figure, float, float]:
    """チャネル別 ①フォーム遷移率 × ②申込完了率の 2 軸バブル散布図を構築する。"""
    max_sess = max(float(plot_df["sessions"].max()), 1.0)
    sizes = [14.0 + 32.0 * float(np.sqrt(max(float(s), 0.0) / max_sess)) for s in plot_df["sessions"]]
    text_positions = ["top center" if idx % 2 == 0 else "bottom center" for idx in range(len(plot_df))]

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

    _add_bubble_avg_lines(fig_bubble, avg_form_pct, avg_submit_pct)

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
    return fig_bubble, x_max_val, y_max_val


def _render_channel_funnel_table(
    funnel_tbl: pd.DataFrame,
    benchmark: FunnelBenchmarkResult,
) -> None:
    """チャネル別ファネル件数・構成比・過去比較テーブルを描画する。"""
    st.markdown(
        f"**チャネル別 ファネル件数・構成比・過去比較表** {render_badge_html(BADGE_GA4)}",
        unsafe_allow_html=True,
    )

    def _fmt_ga4_count(val: object, has_data: bool) -> str:
        return fmt_int(val) if has_data else "未取得（—）"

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
        "流入比": funnel_tbl["sessions_share"].map(lambda v: fmt_pct(v, 1, LABEL_NOT_CALCULABLE)),
        "申込比": funnel_tbl["submit_share"].map(lambda v: fmt_pct(v, 1, LABEL_NOT_CALCULABLE)),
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


def _render_benchmark_mode_selector(
    master_df: pd.DataFrame,
    term_id: str,
    course_name: str,
) -> str:
    """期間合計ベンチマーク比較基準のラジオボタンを描画して選択モードを返す。"""
    prev_row = find_previous_term(master_df, term_id)
    if prev_row is not None:
        prev_tid = str(prev_row["term_id"])
        bench_options = ["previous_term", "completed_all", "none"]
        bench_labels = {
            "previous_term": f"前回募集回（{prev_tid}）",
            "completed_all": "完了済み他募集回の合算平均【参考基準】",
            "none": "比較基準なし",
        }
    else:
        st.info(
            f"ℹ️ {course_name}（{term_id}）には同一講座の前回募集データがありません。"
            "必要に応じて「完了済み他募集回の合算平均【参考基準】」を比較基準に選択できます。"
        )
        bench_options = ["none", "completed_all"]
        bench_labels = {
            "none": "比較基準なし（前回募集なし）",
            "completed_all": "完了済み他募集回の合算平均【参考基準】",
        }

    return st.radio(
        "期間合計ベンチマーク（構造の平常確認用）",
        options=bench_options,
        format_func=lambda m: bench_labels[m],
        horizontal=True,
        index=0,
        key=f"funnel_bench_mode_{term_id}",
    )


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

    selected_bench_mode = _render_benchmark_mode_selector(master_df, term_id, course_name)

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

    ga4_tbl = funnel_tbl[funnel_tbl["has_ga4_data"].astype(bool)]
    tot_s = float(ga4_tbl["sessions"].sum()) if not ga4_tbl.empty else 0.0
    tot_f = float(ga4_tbl["form_start"].sum()) if not ga4_tbl.empty else 0.0
    tot_a = float(ga4_tbl["application_submit"].sum()) if not ga4_tbl.empty else 0.0
    avg_form_pct = (tot_f / tot_s * 100.0) if tot_s > 0 else None
    avg_submit_pct = (tot_a / tot_f * 100.0) if tot_f > 0 else None

    plot_df = funnel_tbl[
        funnel_tbl["form_start_rate"].notna() & funnel_tbl["submit_completion_rate"].notna()
    ].copy()
    if not plot_df.empty:
        st.markdown(
            f"**チャネル別 ①フォーム遷移率 × ②申込完了率マップ**（円の大きさ＝セッション数） {render_badge_html(BADGE_GA4)}",
            unsafe_allow_html=True,
        )
        fig_bubble, x_max_val, y_max_val = _build_channel_bubble_figure(
            plot_df, avg_form_pct, avg_submit_pct
        )
        st.plotly_chart(fig_bubble, width="stretch", config={"displaylogo": False})
        if x_max_val > 100.0 or y_max_val > 100.0:
            st.warning(
                "⚠️ GA4 のイベント件数逆転（例：`form_start > sessions` や `application_submit > form_start`）により、"
                "100% を超える転換率のチャネルが含まれています（丸め・切り捨てせずそのまま描画しています）。"
            )

    _render_channel_funnel_table(funnel_tbl, benchmark)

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
