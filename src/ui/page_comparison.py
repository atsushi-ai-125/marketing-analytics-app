"""画面 4：前回の募集回との比較（R-3）。

設計方針（2026-12-06 合意・docs/ui_ux_guidelines.md 準拠）:
- 3 層・結論ファースト構成:
  1. 勝敗と全体像: 同経過時点（および募集日数差がある終了回の最終実績）で実申込・達成率・セッション・広告費を比較
  2. いつ差がついたか: 経過日数（デフォルト）⇔ 経過割合（切替）の累積カーブ＋累積差（今期 − 前回）の 2 段連動グラフ
  3. なぜ差がついたか: 集客（累積セッション）・申込効率（全体実申込 CVR）・広告費（予算消化）の 3 要因並置＋詳細画面導線
- 前回募集回が存在しない講座（例: C-2026 / D-2026A / E-2027S）:
  - 同一講座の前回データが無いことを明示したうえで、完了済み他講座の中央達成率カーブ＋レンジ【参考値：他講座】を
    経過割合揃え（達成率のみ）で表示し、初動遅れ／途中失速を軌跡で把握できるようにする。
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.analytics.constants import (
    BADGE_ACTUAL,
    BADGE_ACTUAL_X_GA4,
    BADGE_AD_ACTUAL,
    BADGE_GA4,
    BADGE_REFERENCE_CROSS_COURSE,
    COMPARE_AXIS_DAYS,
    COMPARE_AXIS_LABELS,
    COMPARE_AXIS_RATIO,
    COMPARE_METRIC_ACHIEVEMENT,
    COMPARE_METRIC_APPS,
    COMPARE_METRIC_LABELS,
    LABEL_MISSING,
    LABEL_NOT_CALCULABLE,
)
from src.analytics.term_comparison import (
    ComparisonSnapshotPair,
    TermComparisonResult,
    list_previous_terms,
    pick_default_comparison_term_id,
)
from src.ui.components import (
    fmt_int,
    fmt_jpy,
    fmt_pct,
    fmt_signed_int,
    fmt_signed_pct_pt,
    get_active_db_path,
    load_sidebar_context_cached,
    load_term_comparison_cached,
    render_conclusion_banner,
    render_empty_db_guide,
    render_missing_reference_date_guide,
    render_page_guide,
    render_section_footer,
    render_section_header,
)

PAGE_ID_COMPARISON = "comparison"


def _fmt_signed_jpy(value: int | None, missing: str = "—") -> str:
    if value is None or pd.isna(value):
        return missing
    v = int(round(float(value)))
    sign = "+" if v > 0 else ("-" if v < 0 else "")
    return f"{sign}¥{abs(v):,}"


def _fmt_signed_pct(value: float | None, digits: int = 1, missing: str = "—") -> str:
    if value is None or pd.isna(value):
        return missing
    v = float(value) * 100.0
    sign = "+" if v > 0 else ""
    return f"{sign}{v:.{digits}f}%"


def _fmt_missing_suffix(missing_days: int) -> str:
    return f" (欠損{missing_days}日)" if missing_days > 0 else ""


def _build_factor_comparison_table(
    pair: ComparisonSnapshotPair,
    cur_label: str,
    prev_label: str,
) -> pd.DataFrame:
    """要因の一次切り分け比較表（実申込・達成率・セッション・全体実申込 CVR・広告費・予算消化率）を生成する。"""
    c = pair.cur
    p = pair.prev

    rows = [
        {
            "指標（区分）": "累積申込数【申込システム実測】",
            cur_label: (
                "未取得（—）"
                if c.cum_apps is None
                else f"{fmt_int(c.cum_apps)} 件{_fmt_missing_suffix(c.apps_missing_days)}"
            ),
            prev_label: (
                "未取得（—）"
                if p.cum_apps is None
                else f"{fmt_int(p.cum_apps)} 件{_fmt_missing_suffix(p.apps_missing_days)}"
            ),
            "前回差": f"{fmt_signed_int(pair.diff_apps)} 件" if pair.diff_apps is not None else "—",
            "前回比": _fmt_signed_pct(pair.apps_change_rate, 1),
        },
        {
            "指標（区分）": "目標達成率【申込システム実測】",
            cur_label: fmt_pct(c.achievement_rate, 1, "未取得（—）"),
            prev_label: fmt_pct(p.achievement_rate, 1, "未取得（—）"),
            "前回差": fmt_signed_pct_pt(pair.diff_achievement_pt, 1),
            "前回比": "—",
        },
        {
            "指標（区分）": "累積セッション数【GA4計測値】",
            cur_label: (
                "未取得（—）"
                if c.cum_sessions is None
                else f"{fmt_int(c.cum_sessions)}{_fmt_missing_suffix(c.ga4_missing_days)}"
            ),
            prev_label: (
                "未取得（—）"
                if p.cum_sessions is None
                else f"{fmt_int(p.cum_sessions)}{_fmt_missing_suffix(p.ga4_missing_days)}"
            ),
            "前回差": fmt_signed_int(pair.diff_sessions) if pair.diff_sessions is not None else "—",
            "前回比": _fmt_signed_pct(pair.sessions_change_rate, 1),
        },
        {
            "指標（区分）": "全体実申込 CVR【実測×GA4複合】",
            cur_label: fmt_pct(c.overall_actual_cvr, 2, LABEL_NOT_CALCULABLE),
            prev_label: fmt_pct(p.overall_actual_cvr, 2, LABEL_NOT_CALCULABLE),
            "前回差": fmt_signed_pct_pt(pair.diff_cvr_pt, 2),
            "前回比": "—",
        },
        {
            "指標（区分）": "累積広告費【広告実測】",
            cur_label: (
                LABEL_MISSING
                if c.ad_cost_is_missing or c.cum_ad_cost is None
                else f"{fmt_jpy(c.cum_ad_cost)}{_fmt_missing_suffix(c.ad_missing_days)}"
            ),
            prev_label: (
                LABEL_MISSING
                if p.ad_cost_is_missing or p.cum_ad_cost is None
                else f"{fmt_jpy(p.cum_ad_cost)}{_fmt_missing_suffix(p.ad_missing_days)}"
            ),
            "前回差": _fmt_signed_jpy(pair.diff_ad_cost),
            "前回比": _fmt_signed_pct(pair.ad_cost_change_rate, 1),
        },
        {
            "指標（区分）": "広告予算消化率【広告実測】",
            cur_label: (
                LABEL_MISSING
                if c.ad_cost_is_missing
                else f"{fmt_pct(c.budget_utilization, 1)}{_fmt_missing_suffix(c.ad_missing_days)}"
            ),
            prev_label: (
                LABEL_MISSING
                if p.ad_cost_is_missing
                else f"{fmt_pct(p.budget_utilization, 1)}{_fmt_missing_suffix(p.ad_missing_days)}"
            ),
            "前回差": fmt_signed_pct_pt(pair.diff_budget_util_pt, 1),
            "前回比": "—",
        },
    ]
    return pd.DataFrame(rows)


def _render_section1_scorecard(res: TermComparisonResult) -> None:
    """セクション 1：いまの勝敗（同経過時点の 4 KPI ＋ 募集日数差がある終了回の最終実績併記）。"""
    cur = res.current
    prev = res.previous
    assert prev is not None

    render_section_header(
        title=f"1. いまの勝敗：前回と比べて勝っているか？（{cur.course_name}｜{cur.term_id} vs 前回 {prev.term_id}）",
        badges=[BADGE_ACTUAL, BADGE_GA4, BADGE_AD_ACTUAL],
        box_variant="actual",
    )

    pair = res.common_snapshot
    if pair is None:
        st.info(
            f"選択中の募集回（{cur.term_id}）は募集開始前（開始予定：{cur.recruitment_start}）のため、"
            "同経過時点の実績比較はまだありません。"
        )
        return

    c, p = pair.cur, pair.prev
    st.caption(
        f"**比較基準：同経過時点 Day {c.day}**（今期 {c.date}［経過 {c.elapsed_ratio * 100:.1f}%］"
        f" vs 前回 {p.date}［経過 {p.elapsed_ratio * 100:.1f}%］）"
        f" ｜ 目標申込数：{prev.target_applications:,} → **{cur.target_applications:,} 件**"
        f" ｜ 広告予算：{fmt_jpy(prev.ad_budget_jpy)} → **{fmt_jpy(cur.ad_budget_jpy)}**"
    )

    k1, k2, k3, k4 = st.columns(4)
    apps_delta = (
        f"{fmt_signed_int(pair.diff_apps)} 件"
        if pair.diff_apps is not None
        else None
    )
    k1.metric(
        "累積申込数",
        "未取得（—）" if c.cum_apps is None else f"{fmt_int(c.cum_apps)} 件",
        delta=apps_delta,
        help=(
            f"申込システム実測値（Day {c.day} 時点）。前回 {prev.term_id}：{fmt_int(p.cum_apps)} 件"
            f"（前回比 {_fmt_signed_pct(pair.apps_change_rate, 1)}）。"
        ),
    )

    ach_delta = (
        fmt_signed_pct_pt(pair.diff_achievement_pt, 1)
        if pair.diff_achievement_pt is not None
        else None
    )
    k2.metric(
        "目標達成率",
        fmt_pct(c.achievement_rate, 1, "未取得（—）"),
        delta=ach_delta,
        help=(
            f"今期目標 {cur.target_applications:,} 件に対する達成率（Day {c.day} 時点）。"
            f"前回 {prev.term_id}（目標 {prev.target_applications:,} 件）：{fmt_pct(p.achievement_rate, 1)}。"
        ),
    )

    sess_delta = (
        _fmt_signed_pct(pair.sessions_change_rate, 1)
        if pair.sessions_change_rate is not None
        else (fmt_signed_int(pair.diff_sessions) if pair.diff_sessions is not None else None)
    )
    k3.metric(
        "累積セッション",
        "未取得（—）" if c.cum_sessions is None else fmt_int(c.cum_sessions),
        delta=sess_delta,
        help=(
            f"GA4 全チャネル合計セッション（Day {c.day} 時点）。前回 {prev.term_id}：{fmt_int(p.cum_sessions)}"
            f"（前回差 {fmt_signed_int(pair.diff_sessions)}）。"
        ),
    )

    ad_val = (
        LABEL_MISSING
        if c.ad_cost_is_missing or c.cum_ad_cost is None
        else fmt_jpy(c.cum_ad_cost)
    )
    ad_delta = (
        _fmt_signed_pct(pair.ad_cost_change_rate, 1)
        if pair.ad_cost_change_rate is not None
        else (_fmt_signed_jpy(pair.diff_ad_cost) if pair.diff_ad_cost is not None else None)
    )
    k4.metric(
        "累積広告費",
        ad_val,
        delta=ad_delta,
        delta_color="inverse",
        help=(
            f"広告実測費（Day {c.day} 時点・欠損 {c.ad_missing_days} 日）。前回 {prev.term_id}：{fmt_jpy(p.cum_ad_cost)}"
            f"（前回差 {_fmt_signed_jpy(pair.diff_ad_cost)}）。"
            f"予算消化率：今期 {fmt_pct(c.budget_utilization, 1)} vs 前回 {fmt_pct(p.budget_utilization, 1)}。"
        ),
    )

    # 募集日数が異なる終了回では、終盤ラッシュのズレによる誤読を防ぐため最終実績も並記する
    if res.final_snapshot is not None:
        fin = res.final_snapshot
        fc, fp = fin.cur, fin.prev
        days_diff_txt = f"{abs(res.total_days_diff)} 日{'短い' if res.total_days_diff < 0 else '長い'}"
        st.info(
            f"**募集日数差の補足（今期 {cur.total_days} 日 vs 前回 {prev.total_days} 日：今期が {days_diff_txt}）**  \n"
            f"締切時の **最終実績** 同士で比べると、実申込数は **{fmt_int(fc.cum_apps)} 件 vs {fmt_int(fp.cum_apps)} 件（{fmt_signed_int(fin.diff_apps)} 件 / {_fmt_signed_pct(fin.apps_change_rate, 1)}）**、"
            f"達成率は **{fmt_pct(fc.achievement_rate, 1)} vs {fmt_pct(fp.achievement_rate, 1)}（{fmt_signed_pct_pt(fin.diff_achievement_pt, 1)}）**、"
            f"広告費は **{fmt_jpy(fc.cum_ad_cost)}（予算 {fmt_pct(fc.budget_utilization, 1)}） vs {fmt_jpy(fp.cum_ad_cost)}（予算 {fmt_pct(fp.budget_utilization, 1)}）** です。"
        )

    missing_notes: list[str] = []
    if c.ad_missing_days > 0:
        missing_notes.append(f"今期の広告欠損 {c.ad_missing_days} 日（未計上分あり）")
    if p.ad_missing_days > 0:
        missing_notes.append(f"前回の広告欠損 {p.ad_missing_days} 日（未計上分あり）")
    if c.apps_missing_days > 0 or p.apps_missing_days > 0:
        missing_notes.append(
            f"申込欠損（今期 {c.apps_missing_days} 日／前回 {p.apps_missing_days} 日）"
        )
    if missing_notes:
        st.warning(f"⚠️ 欠損日は 0 補完せずそのまま扱っています：{' ／ '.join(missing_notes)}")

    render_section_footer(
        short_note=(
            f"同経過時点＝Day {c.day}（min(今期経過 {cur.elapsed_days}日, 前回経過 {prev.elapsed_days}日)）までの累計比較。"
            "申込＝確定実数、セッション＝GA4、広告費＝広告実測。"
        ),
        popover_label="❓ 補足",
        popover_md=(
            "- **同経過時点の定義**：募集開始日を Day 1 とし、両回が共通して到達した `Day min(今期経過日数, 前回経過日数)` 時点の累計を並べます。\n"
            "- **目標値が変わった回の読み方**：同じ獲得数でも目標を引き上げると達成率は下がります。**実申込数（獲得力そのもの）** と **目標達成率（目標に対する過不足）**、さらに投入量（セッション・広告費）を必ずセットで確認してください。\n"
            "- **広告費の増減色**：広告費は増加がコスト負担増（逆向き）のため、増加を赤・減少を緑で示します。\n"
            "- **募集日数差への注意**：総募集日数が異なると、同経過時点でも片方だけ締切直前ラッシュを含む場合があります。終了済み回では上部の最終実績補足と、セクション 2 の「経過割合（0%〜100%）」切替を併せてご覧ください。"
        ),
    )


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
    df = res.aligned_by_ratio_df if is_ratio else res.aligned_by_day_df

    x_vals = df["ratio_pct"] if is_ratio else df["day"]
    x_title = "募集期間の経過割合（%）" if is_ratio else "募集開始からの経過日数（Day）"

    if is_ach:
        y_cur = df["cur_ach"] * 100.0
        y_prev = df["prev_ach"] * 100.0
        y_diff = df["diff_ach_pt"] * 100.0
        y1_title = "目標達成率（%）"
        y2_title = "前回差（pt）"
        val_fmt_hover = "%{y:.1f}%"
        diff_fmt_hover = "%{y:+.1f}pt"
    else:
        y_cur = df["cur_cum_apps"]
        y_prev = df["prev_cum_apps"]
        y_diff = df["diff_cum_apps"]
        y1_title = "累積申込数（件）"
        y2_title = "累積差（件）"
        val_fmt_hover = "%{y:,.0f} 件"
        diff_fmt_hover = "%{y:+,.0f} 件"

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
            hovertemplate=(
                f"前回 {prev.term_id}<br>"
                + ("経過 %{x:.0f}%" if is_ratio else "Day %{x}")
                + f"<br>{val_fmt_hover}<extra></extra>"
            ),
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
            hovertemplate=(
                f"今期 {cur.term_id}<br>"
                + ("経過 %{x:.0f}%" if is_ratio else "Day %{x}")
                + f"<br>{val_fmt_hover}<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )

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

    # 下段：累積差（プラス＝落ち着いた青、マイナス＝赤）
    diff_colors = [
        "#dc2626" if (pd.notna(v) and float(v) < 0) else "#2563eb" for v in y_diff
    ]
    fig.add_trace(
        go.Bar(
            x=x_vals,
            y=y_diff,
            name="今期 − 前回",
            marker_color=diff_colors,
            opacity=0.82,
            showlegend=False,
            hovertemplate=(
                ("経過 %{x:.0f}%" if is_ratio else "Day %{x}")
                + f"<br>前回差: {diff_fmt_hover}<extra></extra>"
            ),
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0, line_color="#475569", line_width=1.0, row=2, col=1)

    # 経過日数モードかつ顕著な悪化 5 日間があればハイライト帯を表示
    drop = res.largest_drop
    show_drop_band = (
        not is_ratio
        and drop.available
        and drop.delta_diff_apps is not None
        and drop.delta_diff_apps <= -150
        and res.common_snapshot is not None
        and res.common_snapshot.prev.cum_apps
        and abs(drop.delta_diff_apps) / res.common_snapshot.prev.cum_apps >= 0.02
    )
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

    fig.update_yaxes(title_text=y1_title, gridcolor="#e2e8f0", row=1, col=1)
    fig.update_yaxes(title_text=y2_title, gridcolor="#e2e8f0", zeroline=True, row=2, col=1)
    fig.update_xaxes(title_text=x_title, gridcolor="#e2e8f0", row=2, col=1)
    fig.update_layout(
        height=520,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.13, xanchor="center", x=0.5),
        margin=dict(t=42, b=66, l=56, r=24),
    )
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})

    # 最大悪化区間の事実 1 行メモ（PDF 静止画でも変化点を明示）
    if show_drop_band and drop.start_day is not None and drop.end_day is not None:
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
            fig_s = go.Figure()
            fig_s.add_trace(
                go.Scatter(
                    x=df_day["day"],
                    y=df_day["prev_cum_sessions"],
                    mode="lines",
                    name=f"前回：{prev.term_id}",
                    line=dict(color="#64748b", width=2.0, dash="dash"),
                    connectgaps=False,
                    hovertemplate=f"前回 {prev.term_id}<br>Day %{{x}}<br>%{{y:,.0f}}<extra></extra>",
                )
            )
            fig_s.add_trace(
                go.Scatter(
                    x=df_day["day"],
                    y=df_day["cur_cum_sessions"],
                    mode="lines",
                    name=f"今期：{cur.term_id}",
                    line=dict(color="#0f172a", width=2.8),
                    connectgaps=False,
                    hovertemplate=f"今期 {cur.term_id}<br>Day %{{x}}<br>%{{y:,.0f}}<extra></extra>",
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
            st.plotly_chart(fig_s, width="stretch", config={"displaylogo": False})

        with col_ad:
            fig_a = go.Figure()
            fig_a.add_trace(
                go.Scatter(
                    x=df_day["day"],
                    y=df_day["prev_cum_ad_cost"],
                    mode="lines",
                    name=f"前回：{prev.term_id}",
                    line=dict(color="#64748b", width=2.0, dash="dash"),
                    connectgaps=False,
                    hovertemplate=f"前回 {prev.term_id}<br>Day %{{x}}<br>¥%{{y:,.0f}}<extra></extra>",
                )
            )
            fig_a.add_trace(
                go.Scatter(
                    x=df_day["day"],
                    y=df_day["cur_cum_ad_cost"],
                    mode="lines",
                    name=f"今期：{cur.term_id}",
                    line=dict(color="#0f172a", width=2.8),
                    connectgaps=False,
                    hovertemplate=f"今期 {cur.term_id}<br>Day %{{x}}<br>¥%{{y:,.0f}}<extra></extra>",
                )
            )
            # 広告欠損日がある場合は細い灰色点線で明示（0 補完しない）
            for idx_m, m_day in enumerate(cur.ad_missing_day_numbers[:3]):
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
            st.plotly_chart(fig_a, width="stretch", config={"displaylogo": False})

    # 要因比較サマリー表（同経過時点／最終実績）
    if res.common_snapshot is not None:
        if res.final_snapshot is not None:
            t_common, t_final = st.tabs(
                [
                    f"同経過時点（Day {res.common_day}）で比較",
                    f"最終実績（締切時：今期 {cur.total_days}日 vs 前回 {prev.total_days}日）で比較",
                ]
            )
            with t_common:
                st.dataframe(
                    _build_factor_comparison_table(
                        res.common_snapshot,
                        cur_label=f"今期 ({cur.term_id})",
                        prev_label=f"前回 ({prev.term_id})",
                    ),
                    width="stretch",
                    hide_index=True,
                )
            with t_final:
                st.dataframe(
                    _build_factor_comparison_table(
                        res.final_snapshot,
                        cur_label=f"今期 ({cur.term_id})",
                        prev_label=f"前回 ({prev.term_id})",
                    ),
                    width="stretch",
                    hide_index=True,
                )
        else:
            st.dataframe(
                _build_factor_comparison_table(
                    res.common_snapshot,
                    cur_label=f"今期 ({cur.term_id})",
                    prev_label=f"前回 ({prev.term_id})",
                ),
                width="stretch",
                hide_index=True,
            )

    # 次のアクション導線（チャネル別／ファネル分析）
    st.markdown("")
    b1, b2 = st.columns(2)
    with b1:
        if st.button(
            f"📈 {cur.term_id} チャネル別・広告 CPA →",
            key=f"r3_go_dash_{cur.term_id}",
            width="stretch",
        ):
            on_open_dashboard(cur.term_id)
            st.rerun()
    with b2:
        if st.button(
            f"🔍 {cur.term_id} ファネル分析（申込率） →",
            key=f"r3_go_funnel_{cur.term_id}",
            width="stretch",
        ):
            on_open_funnel(cur.term_id)
            st.rerun()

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


def _render_cross_course_reference_view(
    res: TermComparisonResult,
    on_open_dashboard: Callable[[str], None],
    on_open_funnel: Callable[[str], None],
) -> None:
    """前回回なし講座（C-2026 / D-2026A / E-2027S 等）向けの他講座参考カーブ比較ビュー。"""
    cur = res.current
    cref = res.cross_course_ref
    assert cref is not None and cref.available

    # --- セクション 1：現在実績と他講座参考との立ち位置 ---
    with st.container(border=True, key="card_r3_cross_summary"):
        render_section_header(
            title=f"1. いまの立ち位置：他講座の標準ペースと比べてどうか？（{cur.course_name} / {cur.term_id}）",
            badges=[BADGE_ACTUAL, BADGE_REFERENCE_CROSS_COURSE, BADGE_GA4, BADGE_AD_ACTUAL],
            box_variant="actual",
        )
        st.info(
            f"**同一講座（{cur.course_name}）の前回の募集回はありません。**  \n"
            f"代わりに、完了済み他講座 **{len(cref.reference_term_ids)} 回**（`{', '.join(cref.reference_term_ids)}`）の"
            "**標準進捗カーブ S(p)（各回の最終実申込数を 100% として正規化した時間配分中央値・目標進捗一覧と同一基準）**を "
            "**【参考値：他講座】** として経過割合揃えで表示しています。"
            "他講座の目標設定の甘辛さに左右されず「今期目標 100% に対する標準ペース」と比較できます（実申込数・セッション・広告費の他講座比較は行いません）。"
        )

        # 現在実績（最新経過時点スナップショット：欠損日・媒体一部欠損日もロジック層で統一集計）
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
            "標準ペース S(p)【参考】",
            fmt_pct(cref.ref_median_rate, 1),
            delta=f"経過 {cur.elapsed_ratio * 100:.1f}%",
            delta_color="off",
            help=(
                f"完了済み他講座 {len(cref.reference_term_ids)} 回について、各回の最終実申込数を 100% として正規化した"
                "累積申込シェアの中央値（目標進捗一覧と同一基準）【参考値：他講座】。"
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
            LABEL_MISSING
            if cur_ad_is_missing or cur_ad_cost_val is None
            else fmt_jpy(cur_ad_cost_val),
            delta=(
                None
                if cur_ad_is_missing or cur_budget_util is None
                else f"予算消化 {fmt_pct(cur_budget_util, 1)}"
            ),
            delta_color="off",
            help=f"広告予算 {fmt_jpy(cur.ad_budget_jpy)} に対する累計実績。欠損 {cur_ad_missing_days} 日。",
        )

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

    # --- セクション 2：経過割合揃え達成率軌跡 vs 標準進捗カーブ S(p) ＆レンジ ---
    with st.container(border=True, key="card_r3_cross_chart"):
        render_section_header(
            title=f"2. 初動から遅れていたか、途中から失速したか？（経過割合揃え｜{cur.term_id} vs 標準ペース S(p)）",
            badges=[BADGE_ACTUAL, BADGE_REFERENCE_CROSS_COURSE],
            box_variant="ga4",
        )

        cdf = cref.curve_df
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.11,
            row_heights=[0.66, 0.34],
            subplot_titles=(
                "今期の目標達成率【実測】 vs 標準進捗カーブ S(p)（他講座・最終100%正規化）【参考値】",
                "標準進捗カーブ S(p) との差（pt：プラス＝標準ペース超え／マイナス＝標準ペース未満）",
            ),
        )

        # 最小〜最大レンジ帯（薄グレー）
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
                name="標準進捗カーブ S(p)（最終100%正規化）【参考値：他講座】",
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


def render_page_comparison(
    on_go_import: Callable[[], None],
    on_open_dashboard: Callable[[str], None],
    on_open_funnel: Callable[[str], None],
) -> None:
    """画面 4：前回の募集回との比較（R-3）を描画する。"""
    st.title("🔁 前回の募集回との比較")

    db_path = get_active_db_path()
    ctx = load_sidebar_context_cached(str(db_path))
    summary: dict[str, object] = ctx["summary"]  # type: ignore[assignment]
    if not summary.get("has_core_data"):
        render_empty_db_guide(on_go_import)
        return
    if not summary.get("reference_date"):
        render_missing_reference_date_guide(on_go_import, summary)
        return

    master_df: pd.DataFrame = ctx["master"]  # type: ignore[assignment]
    if master_df.empty:
        render_empty_db_guide(on_go_import)
        return

    ref_date = str(summary["reference_date"])

    render_page_guide(
        summary="同じ講座の前回の募集回と経過をそろえ、勝敗・差が開いた時期・要因（集客・申込率・広告費）をひと目で把握する画面です。",
        steps=[
            ("1. いまの勝敗", "同経過時点の申込・達成率・集客・広告費"),
            ("2. いつ差がついたか", "経過揃え累積カーブと累積差の推移"),
            ("3. なぜ差がついたか", "集客量・申込率・広告費の要因比較と詳細移動"),
        ],
    )

    # ページ進入・他画面からの遷移を検知して選択講座を同期
    just_entered = st.session_state.get("last_rendered_page") != PAGE_ID_COMPARISON
    st.session_state["last_rendered_page"] = PAGE_ID_COMPARISON

    term_ids = [str(t) for t in master_df["term_id"].tolist()]
    term_labels = {
        str(r.term_id): (
            f"{r.course_name} ({r.term_id}) [{r.recruitment_start}〜{r.recruitment_end}]"
            + (" ★前回あり" if not list_previous_terms(master_df, str(r.term_id)).empty else "（前回なし）")
        )
        for r in master_df.itertuples(index=False)
    }

    pending_tid = st.session_state.pop("pending_term_id", None)
    if pending_tid and pending_tid in term_ids:
        st.session_state["selected_term_id"] = pending_tid
        st.session_state["r3_term_select"] = pending_tid
    elif just_entered or st.session_state.get("r3_term_select") not in term_ids:
        shared_tid = st.session_state.get("selected_term_id")
        if shared_tid in term_ids:
            st.session_state["r3_term_select"] = shared_tid
        else:
            default_tid = pick_default_comparison_term_id(master_df) or term_ids[0]
            st.session_state["selected_term_id"] = default_tid
            st.session_state["r3_term_select"] = default_tid

    # フィルタカード
    with st.container(border=True, key="card_r3_filter"):
        col_cur, col_prev = st.columns([3, 2])
        with col_cur:
            selected_term_id = st.selectbox(
                "① 比較する講座・募集回を選択",
                options=term_ids,
                format_func=lambda tid: term_labels[tid],
                key="r3_term_select",
            )
            st.session_state["selected_term_id"] = selected_term_id

        prev_candidates = list_previous_terms(master_df, selected_term_id)
        compare_term_id: str | None = None
        with col_prev:
            if not prev_candidates.empty:
                prev_ids = [str(t) for t in prev_candidates["term_id"].tolist()]
                prev_labels = {
                    str(r.term_id): (
                        f"{r.term_id} ({str(r.recruitment_start)[2:]}〜{str(r.recruitment_end)[5:]})"
                    )
                    for r in prev_candidates.itertuples(index=False)
                }
                prev_key = f"r3_compare_select_{selected_term_id}"
                if st.session_state.get(prev_key) not in prev_ids:
                    st.session_state[prev_key] = prev_ids[0]
                compare_term_id = st.selectbox(
                    "② 比較対象の過去回（同一講座）",
                    options=prev_ids,
                    format_func=lambda tid: prev_labels[tid],
                    key=prev_key,
                )
            else:
                st.selectbox(
                    "② 比較対象の過去回（同一講座）",
                    options=["同一講座の前回募集データなし（他講座参考比較を表示）"],
                    index=0,
                    disabled=True,
                    key=f"r3_compare_none_{selected_term_id}",
                )

    res = load_term_comparison_cached(
        str(db_path),
        term_id=selected_term_id,
        compare_term_id=compare_term_id,
        reference_date=ref_date,
    )

    # 冒頭「いまの結論サマリー」（セマンティックカラーをここに集中）
    render_conclusion_banner(
        level=res.conclusion_level,
        headline=res.conclusion_headline,
        detail=res.conclusion_detail,
    )

    if res.mode == "previous_term":
        with st.container(border=True, key="card_r3_sec1"):
            _render_section1_scorecard(res)
        with st.container(border=True, key="card_r3_sec2"):
            _render_section2_trajectory_fragment(res)
        with st.container(border=True, key="card_r3_sec3"):
            _render_section3_factor_breakdown(
                res,
                on_open_dashboard=on_open_dashboard,
                on_open_funnel=on_open_funnel,
            )
    elif res.mode == "cross_course_reference":
        _render_cross_course_reference_view(
            res,
            on_open_dashboard=on_open_dashboard,
            on_open_funnel=on_open_funnel,
        )
    else:
        with st.container(border=True, key="card_r3_no_comp"):
            cur = res.current
            st.info(
                f"**{cur.course_name}（{cur.term_id}）** には同一講座の前回募集回がなく、"
                "参考となる完了済み他講座データも現在登録されていないため、比較グラフは表示できません。"
                f"（募集期間：{cur.recruitment_start}〜{cur.recruitment_end}／目標 {cur.target_applications:,} 件）"
            )
