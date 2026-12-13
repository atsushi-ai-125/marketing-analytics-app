"""画面 4（R-3）セクション 1：いまの勝敗（同経過時点 4 KPI・最終実績補足）の描画。"""

from __future__ import annotations

import streamlit as st

from src.analytics.constants import (
    BADGE_ACTUAL,
    BADGE_AD_ACTUAL,
    BADGE_GA4,
    LABEL_MISSING,
)
from src.analytics.term_comparison import ComparisonSnapshotPair, TermComparisonResult
from src.ui.components import (
    fmt_int,
    fmt_jpy,
    fmt_pct,
    fmt_signed_int,
    fmt_signed_pct_pt,
    render_section_footer,
    render_section_header,
)
from src.ui.page_comparison.helpers import _fmt_signed_jpy, _fmt_signed_pct


def _render_scorecard_kpis(res: TermComparisonResult, pair: ComparisonSnapshotPair) -> None:
    """同経過時点の 4 つの主要 KPI メトリクスを描画する。"""
    cur = res.current
    prev = res.previous
    assert prev is not None
    c, p = pair.cur, pair.prev

    k1, k2, k3, k4 = st.columns(4)
    apps_delta = f"{fmt_signed_int(pair.diff_apps)} 件" if pair.diff_apps is not None else None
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


def _render_scorecard_notices(res: TermComparisonResult, pair: ComparisonSnapshotPair) -> None:
    """募集日数差の最終実績補足および欠損日警告を描画する。"""
    cur = res.current
    prev = res.previous
    assert prev is not None
    c, p = pair.cur, pair.prev

    # 募集日数が異なる終了回では、終盤ラッシュのズレによる誤読を防ぐため最終実績も並記する
    if res.final_snapshot is not None:
        fin = res.final_snapshot
        fc, fp = fin.cur, fin.prev
        days_diff_txt = f"{abs(res.total_days_diff)} 日{'短い' if res.total_days_diff < 0 else '長い'}"
        if (
            fc.cum_apps is None
            or fp.cum_apps is None
            or fc.apps_missing_days > 0
            or fp.apps_missing_days > 0
        ):
            st.info(
                f"**最終実績で比較（募集日数差の補足：今期 {cur.total_days} 日 vs 前回 {prev.total_days} 日・今期が {days_diff_txt}）**  \n"
                f"締切時の **最終実績** は申込データに未取得・欠損（今期 {fc.apps_missing_days} 日／前回 {fp.apps_missing_days} 日）を含むため、"
                "最終申込数・達成率の比較は保留しています。"
            )
        else:
            cur_ad_txt = (
                LABEL_MISSING
                if fc.ad_cost_is_missing
                else f"{fmt_jpy(fc.cum_ad_cost)}（予算 {fmt_pct(fc.budget_utilization, 1)}）"
            )
            prev_ad_txt = (
                LABEL_MISSING
                if fp.ad_cost_is_missing
                else f"{fmt_jpy(fp.cum_ad_cost)}（予算 {fmt_pct(fp.budget_utilization, 1)}）"
            )
            st.info(
                f"**最終実績で比較（募集日数差の補足：今期 {cur.total_days} 日 vs 前回 {prev.total_days} 日・今期が {days_diff_txt}）**  \n"
                f"締切時の **最終実績** 同士で比べると、実申込数は **{fmt_int(fc.cum_apps)} 件 vs {fmt_int(fp.cum_apps)} 件（{fmt_signed_int(fin.diff_apps)} 件 / {_fmt_signed_pct(fin.apps_change_rate, 1)}）**、"
                f"達成率は **{fmt_pct(fc.achievement_rate, 1)} vs {fmt_pct(fp.achievement_rate, 1)}（{fmt_signed_pct_pt(fin.diff_achievement_pt, 1)}）**、"
                f"広告費は **{cur_ad_txt} vs {prev_ad_txt}** です。"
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


def _render_section1_scorecard(res: TermComparisonResult) -> None:
    """セクション 1：いまの勝敗（同経過時点の 4 KPI ＋ 募集日数差がある終了回の最終実績併記）。"""
    cur = res.current
    prev = res.previous
    assert prev is not None

    pair = res.common_snapshot
    day_tag = f"Day {pair.cur.day} 時点で比較" if pair is not None else "募集開始前"
    render_section_header(
        title=f"1. いまの勝敗（{day_tag}）：前回と比べて勝っているか？（{cur.course_name}｜{cur.term_id} vs 前回 {prev.term_id}）",
        badges=[BADGE_ACTUAL, BADGE_GA4, BADGE_AD_ACTUAL],
        box_variant="actual",
    )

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

    _render_scorecard_kpis(res, pair)
    _render_scorecard_notices(res, pair)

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
