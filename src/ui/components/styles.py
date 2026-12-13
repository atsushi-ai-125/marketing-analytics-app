"""共通カスタム CSS・データ種別バッジ・ページ地図・結論バナー・セクション枠の描画。"""

from __future__ import annotations

import html

import streamlit as st

from src.analytics.constants import (
    BADGE_ACTUAL,
    BADGE_ACTUAL_X_GA4,
    BADGE_AD_ACTUAL,
    BADGE_CPA_GA4,
    BADGE_CPA_PLATFORM,
    BADGE_ESTIMATE,
    BADGE_GA4,
    BADGE_MEASUREMENT_RATE,
    BADGE_REFERENCE_BENCHMARK,
    BADGE_REFERENCE_CROSS_COURSE,
    BADGE_REFERENCE_CURVE,
    BADGE_REFERENCE_LINEAR,
    BADGE_VERIFICATION,
    STATUS_ACHIEVED,
    STATUS_DELAYED,
    STATUS_INDETERMINATE,
    STATUS_MISSED,
    STATUS_NO_DATA,
    STATUS_NOT_STARTED,
    STATUS_ON_TRACK,
    STATUS_WARNING,
)

# データ種別バッジ（docs/ui_ux_guidelines.md 準拠）:
# 強い色（赤・黄・緑）は「遅れ・要注意・順調」の状態表現専用とし、
# データ種別は落ち着いたモノトーン＋枠線スタイル（実線＝実測／淡灰＝計測／点線＝推定・参考）で区別する。
# タプル構造: (文字色, 背景色, 枠線 CSS)
BADGE_STYLES: dict[str, tuple[str, str, str]] = {
    BADGE_ACTUAL: ("#0f172a", "#ffffff", "1px solid #334155"),
    BADGE_AD_ACTUAL: ("#0f172a", "#ffffff", "1px solid #334155"),
    BADGE_GA4: ("#334155", "#f1f5f9", "1px solid #cbd5e1"),
    BADGE_ACTUAL_X_GA4: ("#334155", "#f1f5f9", "1px solid #94a3b8"),
    BADGE_CPA_GA4: ("#334155", "#f1f5f9", "1px solid #cbd5e1"),
    BADGE_CPA_PLATFORM: ("#334155", "#f1f5f9", "1px solid #cbd5e1"),
    BADGE_MEASUREMENT_RATE: ("#475569", "#f8fafc", "1px solid #cbd5e1"),
    BADGE_REFERENCE_CURVE: ("#475569", "#ffffff", "1px dashed #64748b"),
    BADGE_REFERENCE_LINEAR: ("#475569", "#ffffff", "1px dashed #64748b"),
    BADGE_REFERENCE_BENCHMARK: ("#475569", "#ffffff", "1px dashed #64748b"),
    BADGE_REFERENCE_CROSS_COURSE: ("#475569", "#ffffff", "1px dashed #64748b"),
    BADGE_ESTIMATE: ("#475569", "#ffffff", "1px dashed #475569"),
    BADGE_VERIFICATION: ("#334155", "#f8fafc", "1px solid #94a3b8"),
}

STATUS_BADGE_MAP: dict[str, str] = {
    STATUS_DELAYED: "🔴 遅れ",
    STATUS_WARNING: "🟡 要注意",
    STATUS_ON_TRACK: "🟢 順調",
    STATUS_INDETERMINATE: "⬜ 判定不可",
    STATUS_NO_DATA: "⬜ データ未取得",
    STATUS_NOT_STARTED: "⚪ 募集前",
    STATUS_ACHIEVED: "🔵 終了（達成）",
    STATUS_MISSED: "⚫ 終了（未達）",
}

_CUSTOM_CSS = """
        <style>
        /* サイドバーとメイン領域の境界を明確化 */
        [data-testid="stSidebar"] {
            border-right: 1px solid #e2e8f0;
        }
        /* st.container(border=True, key="card_...") を白カードとして浮き上がらせる */
        [class*="st-key-card_"] {
            background-color: #ffffff !important;
            border: 1px solid #cbd5e1 !important;
            border-radius: 12px !important;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06) !important;
            margin-bottom: 12px !important;
        }
        /* 折りたたみパネルも薄いグレー背景上で白地にする */
        [data-testid="stExpander"] {
            background-color: #ffffff;
            border-radius: 10px;
        }
        /* KPI メトリクスに軽い背景枠を付け、1366px 5列でも数値切れを防ぐ */
        [data-testid="stMetric"] {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 8px 10px;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.55rem;
        }
        .metric-badge {
            display: inline-block;
            white-space: nowrap;
            padding: 1px 8px;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.01em;
            vertical-align: middle;
            margin-left: 6px;
        }
        .section-box {
            border-bottom: 1px solid #e2e8f0;
            padding: 2px 4px 8px 10px;
            margin-bottom: 12px;
            background-color: transparent;
        }
        .section-box-actual {
            border-left: 4px solid #1e293b;
        }
        .section-box-ga4 {
            border-left: 4px solid #64748b;
        }
        .section-box-cpa {
            border-left: 4px solid #475569;
        }
        .section-title {
            font-size: 1.12rem;
            font-weight: 700;
            margin-bottom: 2px;
            color: #0f172a;
        }
        .section-note {
            font-size: 0.84rem;
            color: #475569;
            margin-top: 3px;
            margin-bottom: 0;
        }
        /* ページ冒頭の案内（このページの地図） */
        .page-guide-box {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 10px 14px;
            margin-bottom: 10px;
        }
        .page-guide-summary {
            font-size: 0.90rem;
            color: #334155;
            margin-bottom: 6px;
        }
        .page-guide-steps {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }
        .page-guide-step {
            font-size: 0.80rem;
            color: #1e293b;
            background-color: #ffffff;
            border: 1px solid #cbd5e1;
            border-radius: 6px;
            padding: 3px 9px;
        }
        /* いまの結論バナー（セマンティックカラーをここに集中させる） */
        .conclusion-banner {
            border-radius: 10px;
            padding: 12px 16px;
            margin-bottom: 12px;
            border: 1px solid transparent;
        }
        .conclusion-danger {
            background-color: #fef2f2;
            border-color: #fecaca;
            border-left: 5px solid #dc2626;
            color: #7f1d1d;
        }
        .conclusion-warning {
            background-color: #fffbeb;
            border-color: #fde68a;
            border-left: 5px solid #d97706;
            color: #78350f;
        }
        .conclusion-ok {
            background-color: #f0fdf4;
            border-color: #bbf7d0;
            border-left: 5px solid #16a34a;
            color: #14532d;
        }
        .conclusion-info {
            background-color: #f8fafc;
            border-color: #cbd5e1;
            border-left: 5px solid #64748b;
            color: #334155;
        }
        .conclusion-headline {
            font-size: 0.98rem;
            font-weight: 700;
            margin-bottom: 2px;
        }
        .conclusion-detail {
            font-size: 0.86rem;
            opacity: 0.92;
        }
        </style>
        """


def inject_custom_css() -> None:
    """見やすさ・数値区分バッジ・カード型セクション境界を整える最小限のカスタム CSS を適用する。"""
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)


def render_badge_html(badge_text: str) -> str:
    """数値区分バッジの HTML スパンを返す（モノトーン＋枠線スタイルで状態色と競合させない）。"""
    fg, bg, border = BADGE_STYLES.get(badge_text, ("#334155", "#f8fafc", "1px solid #cbd5e1"))
    safe_text = html.escape(badge_text)
    return (
        f'<span class="metric-badge" style="color:{fg};background-color:{bg};border:{border};">'
        f"{safe_text}</span>"
    )


def render_section_header(
    title: str,
    badges: list[str],
    note: str = "",
    box_variant: str = "actual",
) -> None:
    """セクション見出し・数値区分バッジを統一スタイルで表示する（結論ファーストのため note は原則省略・下部へ）。"""
    badges_html = "".join(render_badge_html(b) for b in badges)
    safe_title = html.escape(title)
    note_html = f'<div class="section-note">{html.escape(note)}</div>' if note.strip() else ""
    st.markdown(
        f"""
        <div class="section-box section-box-{box_variant}">
            <div class="section-title">{safe_title} {badges_html}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_guide(summary: str, steps: list[tuple[str, str]]) -> None:
    """ページ冒頭の案内（「このページで何がわかるか」の地図）をコンパクトに表示する。"""
    step_chips = "".join(
        f'<span class="page-guide-step"><strong>{html.escape(num)}</strong> {html.escape(desc)}</span>'
        for num, desc in steps
    )
    st.markdown(
        f"""
        <div class="page-guide-box">
            <div class="page-guide-summary">{html.escape(summary)}</div>
            <div class="page-guide-steps">{step_chips}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_conclusion_banner(level: str, headline: str, detail: str = "") -> None:
    """ページ冒頭の「いまの結論サマリー」をセマンティックカラー（danger/warning/ok/info）で表示する。"""
    variant = level if level in ("danger", "warning", "ok", "info") else "info"
    detail_html = f'<div class="conclusion-detail">{html.escape(detail)}</div>' if detail.strip() else ""
    st.markdown(
        f"""
        <div class="conclusion-banner conclusion-{variant}">
            <div class="conclusion-headline">{html.escape(headline)}</div>
            {detail_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_footer(
    short_note: str,
    popover_label: str = "❓ 補足・定義",
    popover_md: str | None = None,
) -> None:
    """各セクション下部に「PDF 静止画用の 1 行最小注記」と「詳細ポップオーバー（必要時のみ展開）」を並べて表示する。"""
    if popover_md:
        c_note, c_pop = st.columns([3, 1])
        with c_note:
            st.caption(short_note)
        with c_pop:
            with st.popover(popover_label, width="stretch"):
                st.markdown(popover_md)
    else:
        st.caption(short_note)
