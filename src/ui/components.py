"""共通 UI コンポーネント・数値フォーマッタ・キャッシュ読込・バッジ描画。

数値区分（実測値／GA4計測値／媒体計測値／参考基準）を視覚的に明示し、混同を防ぐ。
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Callable

import pandas as pd
import streamlit as st

from src.analytics.constants import (
    BADGE_ACTUAL,
    BADGE_ACTUAL_X_GA4,
    BADGE_AD_ACTUAL,
    BADGE_CPA_GA4,
    BADGE_CPA_PLATFORM,
    BADGE_GA4,
    BADGE_MEASUREMENT_RATE,
    BADGE_REFERENCE_CURVE,
    BADGE_REFERENCE_LINEAR,
    STATUS_ACHIEVED,
    STATUS_DELAYED,
    STATUS_INDETERMINATE,
    STATUS_MISSED,
    STATUS_NO_DATA,
    STATUS_NOT_STARTED,
    STATUS_ON_TRACK,
    STATUS_WARNING,
)
from src.db.repository import (
    get_database_summary,
    load_ads_daily,
    load_applications_daily,
    load_course_master,
    load_ga4_daily,
)
from src.db.schema import DEFAULT_DB_PATH

BADGE_STYLES: dict[str, tuple[str, str]] = {
    BADGE_ACTUAL: ("#1d4ed8", "#dbeafe"),
    BADGE_GA4: ("#0f766e", "#ccfbf1"),
    BADGE_ACTUAL_X_GA4: ("#6d28d9", "#ede9fe"),
    BADGE_AD_ACTUAL: ("#9a3412", "#ffedd5"),
    BADGE_CPA_GA4: ("#b45309", "#fef3c7"),
    BADGE_CPA_PLATFORM: ("#334155", "#e2e8f0"),
    BADGE_REFERENCE_CURVE: ("#475569", "#f1f5f9"),
    BADGE_REFERENCE_LINEAR: ("#64748b", "#f1f5f9"),
    BADGE_MEASUREMENT_RATE: ("#0369a1", "#e0f2fe"),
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


def inject_custom_css() -> None:
    """見やすさ・数値区分バッジ・カード型セクション境界を整える最小限のカスタム CSS を適用する。"""
    st.markdown(
        """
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
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.01em;
            vertical-align: middle;
            margin-left: 6px;
        }
        .section-box {
            border-bottom: 1px solid #e2e8f0;
            padding: 2px 4px 10px 12px;
            margin-bottom: 14px;
            background-color: transparent;
        }
        .section-box-actual {
            border-left: 5px solid #1d4ed8;
        }
        .section-box-ga4 {
            border-left: 5px solid #0f766e;
        }
        .section-box-cpa {
            border-left: 5px solid #b45309;
        }
        .section-title {
            font-size: 1.15rem;
            font-weight: 700;
            margin-bottom: 4px;
            color: #0f172a;
        }
        .section-note {
            font-size: 0.88rem;
            color: #334155;
            margin-bottom: 2px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_badge_html(badge_text: str) -> str:
    """数値区分バッジの HTML スパンを返す。"""
    fg, bg = BADGE_STYLES.get(badge_text, ("#334155", "#f1f5f9"))
    safe_text = html.escape(badge_text)
    return (
        f'<span class="metric-badge" style="color:{fg};background-color:{bg};">'
        f"{safe_text}</span>"
    )


def render_section_header(
    title: str,
    badges: list[str],
    note: str,
    box_variant: str = "actual",
) -> None:
    """セクション見出し・数値区分バッジ・誤読防止注記を統一スタイルで表示する。"""
    badges_html = "".join(render_badge_html(b) for b in badges)
    safe_title = html.escape(title)
    safe_note = html.escape(note)
    st.markdown(
        f"""
        <div class="section-box section-box-{box_variant}">
            <div class="section-title">{safe_title} {badges_html}</div>
            <div class="section-note">{safe_note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def fmt_int(value: object, missing: str = "—") -> str:
    if value is None or pd.isna(value):
        return missing
    return f"{int(round(float(value))):,}"


def fmt_signed_int(value: object, missing: str = "—") -> str:
    if value is None or pd.isna(value):
        return missing
    v = int(round(float(value)))
    sign = "+" if v > 0 else ""
    return f"{sign}{v:,}"


def fmt_jpy(value: object, missing: str = "—") -> str:
    if value is None or pd.isna(value):
        return missing
    return f"¥{int(round(float(value))):,}"


def fmt_pct(value: object, digits: int = 1, missing: str = "—") -> str:
    if value is None or pd.isna(value):
        return missing
    return f"{float(value) * 100:.{digits}f}%"


def fmt_signed_pct_pt(value: object, digits: int = 1, missing: str = "—") -> str:
    if value is None or pd.isna(value):
        return missing
    v = float(value) * 100.0
    sign = "+" if v > 0 else ""
    return f"{sign}{v:.{digits}f}pt"


def fmt_float(value: object, digits: int = 1, suffix: str = "", missing: str = "—") -> str:
    if value is None or pd.isna(value):
        return missing
    return f"{float(value):,.{digits}f}{suffix}"


def fmt_status_badge(status: str) -> str:
    return STATUS_BADGE_MAP.get(status, status)


@st.cache_data(show_spinner=False)
def load_all_tables_cached(db_path_str: str) -> dict[str, object]:
    """SQLite の 4 テーブルとサマリーをキャッシュ読込する（切替 1 秒以内目標の要）。"""
    db_path = Path(db_path_str)
    return {
        "master": load_course_master(db_path),
        "ga4": load_ga4_daily(db_path),
        "ads": load_ads_daily(db_path),
        "apps": load_applications_daily(db_path),
        "summary": get_database_summary(db_path),
    }


def clear_data_cache() -> None:
    """CSV 取り込み完了後にキャッシュを破棄し、最新データを即時反映する。"""
    load_all_tables_cached.clear()


def render_empty_db_guide(on_go_import: Callable[[], None]) -> None:
    """DB が空の初期状態で表示する親切な案内画面。"""
    st.info(
        "まだデータが取り込まれていません。まずは **「📥 データ取り込み」** 画面から "
        "4 種類の CSV（`course_master.csv`, `ga4_daily.csv`, `ads_daily.csv`, `applications_daily.csv`）を"
        "アップロードしてください。"
    )
    if st.button("📥 データ取り込み画面へ移動する", type="primary"):
        on_go_import()
        st.rerun()


def get_active_db_path() -> Path:
    """セッションまたはデフォルトの DB パスを返す（テスト時に差し替え可能）。"""
    return Path(st.session_state.get("db_path", str(DEFAULT_DB_PATH)))
