"""共通 UI コンポーネント・数値フォーマッタ・キャッシュ読込・バッジ描画。

数値区分（実測値／GA4計測値／媒体計測値／参考基準）を視覚的に明示し、混同を防ぐ。
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
import html
from pathlib import Path
from typing import Callable

import pandas as pd
import streamlit as st

from src.analytics.channel_metrics import DashboardAnalysisResult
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
    GRANULARITY_ROLLING_7D,
    GRANULARITY_WEEKLY,
    STATUS_ACHIEVED,
    STATUS_DELAYED,
    STATUS_INDETERMINATE,
    STATUS_MISSED,
    STATUS_NO_DATA,
    STATUS_NOT_STARTED,
    STATUS_ON_TRACK,
    STATUS_WARNING,
)
from src.analytics.progress import ReferenceCurveModel
from src.analytics.service import (
    load_completed_funnel_benchmarks,
    load_term_filter_metadata,
    run_dashboard_analysis,
    run_funnel_auxiliary_analysis,
    run_progress_analysis,
    run_term_comparison_analysis,
)
from src.analytics.term_comparison import TermComparisonResult
from src.db.repository import (
    get_database_summary,
    get_term_actual_data_summary,
    load_ads_daily,
    load_applications_daily,
    load_course_master,
    load_ga4_daily,
)
from src.db.schema import get_default_db_path
from src.ingestion.loader import CrossTableCheckReport, run_post_import_checks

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
        """,
        unsafe_allow_html=True,
    )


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


def get_db_version_token(db_path: Path | str) -> tuple[int, int, int, int, int]:
    """DB ファイルの更新世代トークンを返す（外部経路の同サイズ更新も SQLite change counter で検知）。"""
    path = Path(db_path)
    if not path.exists():
        return (0, 0, 0, 0, 0)
    try:
        st_main = path.stat()
        change_counter = 0
        if st_main.st_size >= 28:
            with path.open("rb") as fp:
                header = fp.read(28)
                if len(header) >= 28:
                    change_counter = int.from_bytes(header[24:28], "big")
        wal_path = Path(f"{path}-wal")
        if wal_path.exists():
            st_wal = wal_path.stat()
            wal_mtime, wal_size = st_wal.st_mtime_ns, st_wal.st_size
        else:
            wal_mtime, wal_size = 0, 0
        return (st_main.st_mtime_ns, st_main.st_size, change_counter, wal_mtime, wal_size)
    except OSError:
        return (0, 0, 0, 0, 0)


@st.cache_data(show_spinner=False, max_entries=16)
def _load_sidebar_context_impl(
    db_path_str: str,
    db_version: tuple[int, int, int, int, int],
) -> dict[str, object]:
    _ = db_version
    db_path = Path(db_path_str)
    return {
        "master": load_course_master(db_path),
        "summary": get_database_summary(db_path),
    }


def load_sidebar_context_cached(db_path_str: str) -> dict[str, object]:
    """サイドバー・マスタ選択に必要な軽量データ（course_master と DB サマリー）のみを世代付きキャッシュ読込する。"""
    return _load_sidebar_context_impl(db_path_str, get_db_version_token(db_path_str))


@st.cache_data(show_spinner=False, max_entries=16)
def _load_master_management_context_impl(
    db_path_str: str,
    db_version: tuple[int, int, int, int, int],
) -> dict[str, object]:
    _ = db_version
    db_path = Path(db_path_str)
    return {
        "master": load_course_master(db_path),
        "actuals": get_term_actual_data_summary(db_path),
        "summary": get_database_summary(db_path),
    }


def load_master_management_context_cached(db_path_str: str) -> dict[str, object]:
    """画面 R-2（講座・目標管理）向けにマスタ全件・実績紐づきサマリー・DB サマリーを世代付きキャッシュ取得する。"""
    return _load_master_management_context_impl(
        db_path_str, get_db_version_token(db_path_str)
    )


@st.cache_data(show_spinner=False, max_entries=16)
def _load_progress_analysis_impl(
    db_path_str: str,
    reference_date: str,
    db_version: tuple[int, int, int, int, int],
) -> tuple[pd.DataFrame, ReferenceCurveModel]:
    _ = db_version
    return run_progress_analysis(db_path=Path(db_path_str), reference_date=reference_date)


def load_progress_analysis_cached(
    db_path_str: str,
    reference_date: str,
) -> tuple[pd.DataFrame, ReferenceCurveModel]:
    """画面 1（目標進捗一覧）向けに SQL 軽量集約でデータ取得し、進捗テーブルと U 字カーブ基準を世代付きキャッシュ算出する。"""
    return _load_progress_analysis_impl(
        db_path_str, reference_date, get_db_version_token(db_path_str)
    )


@st.cache_data(show_spinner=False, max_entries=64)
def _load_term_filter_meta_impl(
    db_path_str: str,
    course_id: str,
    term_id: str,
    landing_page: str,
    rec_start: str,
    eff_rec_end: str,
    db_version: tuple[int, int, int, int, int],
) -> dict[str, object]:
    _ = db_version
    return load_term_filter_metadata(
        db_path=Path(db_path_str),
        course_id=course_id,
        term_id=term_id,
        landing_page=landing_page,
        rec_start=rec_start,
        eff_rec_end=eff_rec_end,
    )


def load_term_filter_meta_cached(
    db_path_str: str,
    course_id: str,
    term_id: str,
    landing_page: str,
    rec_start: str,
    eff_rec_end: str,
) -> dict[str, object]:
    """画面 2・3 の期間・チャネルフィルタ初期化に必要なメタ情報のみをインデックス検索・世代付きキャッシュで取得する。"""
    return _load_term_filter_meta_impl(
        db_path_str,
        course_id,
        term_id,
        landing_page,
        rec_start,
        eff_rec_end,
        get_db_version_token(db_path_str),
    )


@st.cache_data(show_spinner=False, max_entries=64)
def _load_dashboard_analysis_impl(
    db_path_str: str,
    term_id: str,
    start_date: str,
    end_date: str,
    selected_channels: tuple[str, ...] | None,
    reference_date: str,
    db_version: tuple[int, int, int, int, int],
) -> DashboardAnalysisResult:
    _ = db_version
    return run_dashboard_analysis(
        db_path=Path(db_path_str),
        term_id=term_id,
        start_date=start_date,
        end_date=end_date,
        selected_channels=selected_channels,
        reference_date=reference_date,
    )


def load_dashboard_analysis_cached(
    db_path_str: str,
    term_id: str,
    start_date: str,
    end_date: str,
    selected_channels: tuple[str, ...] | None,
    reference_date: str,
) -> DashboardAnalysisResult:
    """画面 2（M-2）および画面 3（R-1）向けに選択講座・選択期間（＋先行6日）のみ SQL 取得し、世代＋上限付きでキャッシュする。"""
    return _load_dashboard_analysis_impl(
        db_path_str,
        term_id,
        start_date,
        end_date,
        selected_channels,
        reference_date,
        get_db_version_token(db_path_str),
    )


@st.cache_data(show_spinner=False, max_entries=16)
def _load_completed_funnel_benchmarks_impl(
    db_path_str: str,
    reference_date: str,
    db_version: tuple[int, int, int, int, int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    _ = db_version
    return load_completed_funnel_benchmarks(
        db_path=Path(db_path_str),
        reference_date=reference_date,
    )


@st.cache_data(show_spinner=False, max_entries=32)
def _load_funnel_auxiliary_impl(
    db_path_str: str,
    term_id: str,
    reference_date: str,
    db_version: tuple[int, int, int, int, int],
) -> dict[str, object]:
    comp_ch, comp_ov = _load_completed_funnel_benchmarks_impl(
        db_path_str, reference_date, db_version
    )
    return run_funnel_auxiliary_analysis(
        db_path=Path(db_path_str),
        term_id=term_id,
        reference_date=reference_date,
        completed_channel_summaries=comp_ch,
        completed_overall_summaries=comp_ov,
    )


def load_funnel_auxiliary_cached(
    db_path_str: str,
    term_id: str,
    reference_date: str,
) -> dict[str, object]:
    """画面 3（R-1 ファネル分析）の過去ベンチマーク・量の視点用データをインデックス検索・世代付きキャッシュで取得する。"""
    return _load_funnel_auxiliary_impl(
        db_path_str,
        term_id,
        reference_date,
        get_db_version_token(db_path_str),
    )


@st.cache_data(show_spinner=False, max_entries=32)
def _load_term_comparison_impl(
    db_path_str: str,
    term_id: str,
    compare_term_id: str | None,
    reference_date: str,
    db_version: tuple[int, int, int, int, int],
) -> TermComparisonResult:
    _ = db_version
    _, curve_model = load_progress_analysis_cached(db_path_str, reference_date)
    return run_term_comparison_analysis(
        db_path=Path(db_path_str),
        term_id=term_id,
        compare_term_id=compare_term_id,
        reference_date=reference_date,
        curve_model=curve_model,
    )


def load_term_comparison_cached(
    db_path_str: str,
    term_id: str,
    compare_term_id: str | None,
    reference_date: str,
) -> TermComparisonResult:
    """画面 4（R-3 前回募集比較）向けに対象 1〜2 募集回のみ SQL 取得し、世代付きキャッシュ算出する。"""
    return _load_term_comparison_impl(
        db_path_str,
        term_id,
        compare_term_id,
        reference_date,
        get_db_version_token(db_path_str),
    )


@st.cache_data(show_spinner=False, max_entries=16)
def _load_post_import_checks_impl(
    db_path_str: str,
    db_version: tuple[int, int, int, int, int],
) -> CrossTableCheckReport:
    _ = db_version
    return run_post_import_checks(db_path=Path(db_path_str))


def load_post_import_checks_cached(db_path_str: str) -> CrossTableCheckReport:
    """画面 3 の現在データ横断検証結果を世代付きキャッシュ取得する。"""
    return _load_post_import_checks_impl(db_path_str, get_db_version_token(db_path_str))


@st.cache_data(show_spinner=False, max_entries=8)
def _load_all_tables_impl(
    db_path_str: str,
    db_version: tuple[int, int, int, int, int],
) -> dict[str, object]:
    _ = db_version
    db_path = Path(db_path_str)
    return {
        "master": load_course_master(db_path),
        "ga4": load_ga4_daily(db_path),
        "ads": load_ads_daily(db_path),
        "apps": load_applications_daily(db_path),
        "summary": get_database_summary(db_path),
    }


def load_all_tables_cached(db_path_str: str) -> dict[str, object]:
    """後方互換用：SQLite の 4 テーブルとサマリーを世代付きキャッシュ読込する。"""
    return _load_all_tables_impl(db_path_str, get_db_version_token(db_path_str))


def clear_data_cache() -> None:
    """CSV 取り込み完了後に全データキャッシュを破棄し、最新データを即時反映する。"""
    st.cache_data.clear()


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


def render_missing_reference_date_guide(
    on_go_import: Callable[[], None],
    summary: dict[str, object] | None = None,
) -> None:
    """マスタと実績テーブルに行はあるが、マスタ紐づきかつ募集期間内の有効実績が 0 件で基準日を確定できない際のガイド。"""
    tables_info: dict[str, dict[str, object]] = (
        summary.get("tables", {}) if isinstance(summary, dict) else {}  # type: ignore[assignment]
    )
    raw_counts = []
    for tbl, label in (
        ("applications_daily", "申込"),
        ("ga4_daily", "GA4"),
        ("ads_daily", "広告"),
    ):
        rows = int(tables_info.get(tbl, {}).get("rows", 0)) if tables_info else 0
        if rows > 0:
            raw_counts.append(f"{label} {rows:,} 行")
    raw_hint = (
        f"（DB には {', '.join(raw_counts)} が存在しますが、現在の講座マスタの LP・募集期間に一致するレコードがありません）"
        if raw_counts
        else ""
    )
    st.warning(
        "講座マスタに紐づく**募集期間内の有効な実績データ**がまだ登録されていないため、"
        f"分析の基準日を確定できません{raw_hint}。\n\n"
        "LP パス・募集期間の設定、または取り込み対象の CSV を確認のうえ、**「データ取り込み」**画面から有効データを取り込んでください。"
    )
    if st.button("📥 データ取り込み画面へ移動する", type="primary", key="btn_missing_ref_go_import"):
        on_go_import()
        st.rerun()


def get_active_db_path() -> Path:
    """セッションまたは環境変数／デフォルトの DB パスを返す（テスト時に差し替え可能）。"""
    return Path(st.session_state.get("db_path", str(get_default_db_path())))


def clear_shared_term_state(term_id: str) -> None:
    """R-2 で募集回の期間・LP・講座変更や削除を行った際、該当 term_id のみの共有フィルタ状態を完全一致で掃除する。"""
    tid = str(term_id)
    for store_key in ("shared_include_out", "shared_channels"):
        if store_key in st.session_state and isinstance(st.session_state[store_key], dict):
            updated = dict(st.session_state[store_key])
            updated.pop(tid, None)
            st.session_state[store_key] = updated
    if "shared_date_ranges" in st.session_state and isinstance(
        st.session_state["shared_date_ranges"], dict
    ):
        exact_range_keys = {f"{tid}_True", f"{tid}_False"}
        updated_ranges = {
            k: v
            for k, v in st.session_state["shared_date_ranges"].items()
            if str(k) not in exact_range_keys
        }
        st.session_state["shared_date_ranges"] = updated_ranges
    exact_widget_keys = {
        f"date_range_{tid}_True",
        f"date_range_{tid}_False",
        f"funnel_date_range_{tid}_True",
        f"funnel_date_range_{tid}_False",
        f"include_out_{tid}",
        f"funnel_include_out_{tid}",
        f"channels_{tid}",
        f"funnel_channels_{tid}",
        f"r3_compare_select_{tid}",
    }
    for k in exact_widget_keys:
        st.session_state.pop(k, None)


def render_source_date_sync_notice(
    apps_max_date: str | None,
    ga4_max_date: str | None,
    ads_max_date: str | None,
    common_max_date: str | None,
    selected_end_date: str | None,
) -> None:
    """データ源ごとの最終日差・未着がある場合、内訳と初期終了日の自動調整理由を明示する。"""
    sources = [("申込", apps_max_date), ("GA4", ga4_max_date), ("広告", ads_max_date)]
    present = {d for _, d in sources if d}
    missing_names = [name for name, d in sources if not d]
    if not present or (len(present) <= 1 and not missing_names):
        return
    parts = [f"{name}: `{d or '未登録'}`" for name, d in sources]
    if len(present) > 1 and missing_names:
        headline = f"データ源ごとの最新日に差があり、{'・'.join(missing_names)} データが未登録です"
    elif len(present) > 1:
        headline = "データ源ごとの最新日に差があります"
    else:
        headline = f"{'・'.join(missing_names)} データが未登録です"

    align_txt = ""
    if common_max_date and selected_end_date == common_max_date and apps_max_date and apps_max_date > common_max_date:
        align_txt = (
            f" 全体 CVR・GA4 計測率の対象日を揃えるため、初期表示の終了日を共通最新日 **`{common_max_date}`** に合わせています"
            "（目標進捗一覧では申込最新日までの累計を表示しています。上の「② 集計期間を選択」から手動変更可能です）。"
        )
    st.info(
        f"ℹ️ **{headline}**（{' ／ '.join(parts)}）。{align_txt}"
    )


# =============================================================================
# 画面 2（M-2）↔ 画面 3（R-1）共通：日付・粒度・フィルタ状態共有ヘルパー
# =============================================================================


def str_to_date(val: str) -> date:
    return datetime.strptime(val, "%Y-%m-%d").date()


def parse_date_range_selection(date_val: object) -> tuple[str | None, str | None]:
    """st.date_input の戻り値（2日タプル・1日タプル・単日・空タプル・None）を安全に解釈する。"""
    start_str: str | None = None
    end_str: str | None = None
    if isinstance(date_val, (tuple, list)):
        if len(date_val) == 2 and isinstance(date_val[0], date) and isinstance(date_val[1], date):
            start_str = date_val[0].strftime("%Y-%m-%d")
            end_str = date_val[1].strftime("%Y-%m-%d")
        elif len(date_val) == 1 and isinstance(date_val[0], date):
            start_str = end_str = date_val[0].strftime("%Y-%m-%d")
    elif isinstance(date_val, date):
        start_str = end_str = date_val.strftime("%Y-%m-%d")

    if start_str is not None and end_str is not None and start_str > end_str:
        start_str, end_str = end_str, start_str
    return start_str, end_str


def compute_safe_out_of_period_bounds(
    term_row: pd.Series,
    master_df: pd.DataFrame,
    lp_min_date: str | None,
    lp_max_date: str | None,
    eff_rec_end: str,
) -> tuple[str, str]:
    """同一 LP の別募集回と重ならない範囲で「募集期間外」の選択可能下限・上限日を算出する。"""
    rec_start = str(term_row["recruitment_start"])
    rec_end = str(term_row["recruitment_end"])
    term_id = str(term_row["term_id"])
    lp = str(term_row["landing_page"])

    min_avail = min(rec_start, lp_min_date) if lp_min_date else rec_start
    max_avail = max(eff_rec_end, lp_max_date) if lp_max_date else eff_rec_end

    others = master_df[(master_df["landing_page"] == lp) & (master_df["term_id"] != term_id)]
    if not others.empty:
        prev_ends = [
            str(r.recruitment_end)
            for r in others.itertuples(index=False)
            if str(r.recruitment_end) < rec_start
        ]
        if prev_ends:
            prev_limit = (str_to_date(max(prev_ends)) + timedelta(days=1)).strftime("%Y-%m-%d")
            min_avail = max(min_avail, min(prev_limit, rec_start))

        next_starts = [
            str(r.recruitment_start)
            for r in others.itertuples(index=False)
            if str(r.recruitment_start) > rec_end
        ]
        if next_starts:
            next_limit = (str_to_date(min(next_starts)) - timedelta(days=1)).strftime("%Y-%m-%d")
            max_avail = min(max_avail, max(next_limit, eff_rec_end))

    return min_avail, max(min_avail, max_avail)


def granularity_suffix(granularity: str, is_sessions: bool = False) -> str:
    if granularity == GRANULARITY_ROLLING_7D:
        return "（7日ローリング1日平均）" if is_sessions else "（7日ローリング合算）"
    if granularity == GRANULARITY_WEEKLY:
        return "（週次合計）" if is_sessions else "（週次合算）"
    return "（日次）"


def has_isolated_valid_point(y_series: pd.Series) -> bool:
    """有効値が 1 点のみ、または前後に欠損が挟まれた孤立点がある場合に True を返す。"""
    valid = pd.to_numeric(y_series, errors="coerce").notna().tolist()
    n = len(valid)
    for idx, is_ok in enumerate(valid):
        if not is_ok:
            continue
        prev_ok = idx > 0 and valid[idx - 1]
        next_ok = idx + 1 < n and valid[idx + 1]
        if not prev_ok and not next_ok:
            return True
    return False


def get_shared_date_range(
    term_id: str,
    include_out: bool,
    min_avail: str,
    max_avail: str,
    default_start: str,
    default_end: str,
) -> tuple[date, date]:
    """M-2 / R-1 間で共有されている選択期間を安全に取得する（範囲外はデフォルトへフォールバック）。"""
    store: dict[str, tuple[str, str]] = st.session_state.get("shared_date_ranges", {})
    key = f"{term_id}_{include_out}"
    saved = store.get(key)
    if saved and len(saved) == 2:
        s_str, e_str = saved
        if min_avail <= s_str <= max_avail and min_avail <= e_str <= max_avail and s_str <= e_str:
            return (str_to_date(s_str), str_to_date(e_str))
    return (str_to_date(default_start), str_to_date(default_end))


def sanitize_date_range_state(
    widget_key: str,
    min_avail: str,
    max_avail: str,
    fallback_range: tuple[date, date],
    force_reset: bool = False,
) -> None:
    """st.date_input 描画前にセッション値を現在の上下限で検証し、範囲外なら安全値へ再設定する（Streamlit 例外防止）。"""
    if force_reset or widget_key not in st.session_state:
        st.session_state[widget_key] = fallback_range
        return

    cur = st.session_state[widget_key]
    if cur is None or (isinstance(cur, (tuple, list)) and len(cur) == 0):
        # ユーザーが入力欄を意図的にクリアした状態はそのまま許可する
        return

    min_d = str_to_date(min_avail)
    max_d = str_to_date(max_avail)
    if isinstance(cur, date):
        if not (min_d <= cur <= max_d):
            st.session_state[widget_key] = fallback_range
        return
    if isinstance(cur, (tuple, list)):
        if all(isinstance(v, date) and (min_d <= v <= max_d) for v in cur):
            return
    st.session_state[widget_key] = fallback_range


def save_shared_date_range(term_id: str, include_out: bool, start_str: str | None, end_str: str | None) -> None:
    if start_str is None or end_str is None:
        return
    store: dict[str, tuple[str, str]] = dict(st.session_state.get("shared_date_ranges", {}))
    store[f"{term_id}_{include_out}"] = (start_str, end_str)
    st.session_state["shared_date_ranges"] = store


def get_shared_include_out(term_id: str) -> bool:
    store: dict[str, bool] = st.session_state.get("shared_include_out", {})
    return bool(store.get(term_id, False))


def save_shared_include_out(term_id: str, value: bool) -> None:
    store: dict[str, bool] = dict(st.session_state.get("shared_include_out", {}))
    store[term_id] = bool(value)
    st.session_state["shared_include_out"] = store


def get_shared_channels(term_id: str, available_channels: list[str]) -> list[str]:
    store: dict[str, list[str]] = st.session_state.get("shared_channels", {})
    if term_id in store:
        return [c for c in store[term_id] if c in available_channels]
    return list(available_channels)


def save_shared_channels(term_id: str, selected_channels: list[str]) -> None:
    store: dict[str, list[str]] = dict(st.session_state.get("shared_channels", {}))
    store[term_id] = list(selected_channels)
    st.session_state["shared_channels"] = store


def get_shared_granularity() -> str:
    return str(st.session_state.get("shared_granularity", GRANULARITY_ROLLING_7D))


def save_shared_granularity(granularity: str) -> None:
    st.session_state["shared_granularity"] = str(granularity)
