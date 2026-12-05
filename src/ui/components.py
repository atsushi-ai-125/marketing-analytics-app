"""共通 UI コンポーネント・数値フォーマッタ・キャッシュ読込・バッジ描画。

数値区分（実測値／GA4計測値／媒体計測値／参考基準）を視覚的に明示し、混同を防ぐ。
"""

from __future__ import annotations

from datetime import datetime, timedelta
import html
from pathlib import Path
from typing import Callable

import pandas as pd
import streamlit as st

from src.analytics.channel_metrics import DashboardAnalysisResult, analyze_term_dashboard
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
from src.analytics.progress import ReferenceCurveModel, compute_term_progress_table
from src.db.repository import (
    get_database_summary,
    load_ads_daily,
    load_ads_daily_for_progress,
    load_applications_daily,
    load_course_master,
    load_ga4_daily,
    load_ga4_daily_presence_summary,
    load_lp_ga4_channels,
    load_lp_ga4_date_bounds,
    load_term_common_max_date,
)
from src.db.schema import DEFAULT_DB_PATH
from src.ingestion.loader import CrossTableCheckReport, run_post_import_checks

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
def _load_progress_analysis_impl(
    db_path_str: str,
    reference_date: str,
    db_version: tuple[int, int, int, int, int],
) -> tuple[pd.DataFrame, ReferenceCurveModel]:
    _ = db_version
    db_path = Path(db_path_str)
    master_df = load_course_master(db_path)
    apps_df = load_applications_daily(db_path)
    ads_df = load_ads_daily_for_progress(db_path)
    ga4_presence_df = load_ga4_daily_presence_summary(db_path)
    return compute_term_progress_table(
        master_df=master_df,
        apps_df=apps_df,
        ads_df=ads_df,
        reference_date=reference_date,
        ga4_df=ga4_presence_df,
    )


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
    db_path = Path(db_path_str)
    lp_min_date, lp_max_date = load_lp_ga4_date_bounds(db_path, landing_page=landing_page)
    lp_channels = load_lp_ga4_channels(db_path, landing_page=landing_page)
    common_max_date = load_term_common_max_date(
        db_path,
        course_id=course_id,
        term_id=term_id,
        landing_page=landing_page,
        start_date=rec_start,
        end_date=eff_rec_end,
    )
    return {
        "lp_min_date": lp_min_date,
        "lp_max_date": lp_max_date,
        "lp_channels": lp_channels,
        "common_max_date": common_max_date,
    }


def load_term_filter_meta_cached(
    db_path_str: str,
    course_id: str,
    term_id: str,
    landing_page: str,
    rec_start: str,
    eff_rec_end: str,
) -> dict[str, object]:
    """画面 2 の期間・チャネルフィルタ初期化に必要なメタ情報のみをインデックス検索・世代付きキャッシュで取得する。"""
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
    db_path = Path(db_path_str)
    master_df = load_course_master(db_path)
    term_row = master_df[master_df["term_id"] == term_id].iloc[0]
    lp = str(term_row["landing_page"])
    rec_start = str(term_row["recruitment_start"])

    # 7 日ローリング合算の先頭 6 日間を正確に算出するため、募集開始日境界を守りつつ最大 6 日前から先行取得する
    start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
    minus_6d = (start_dt - timedelta(days=6)).strftime("%Y-%m-%d")
    lookback_start = max(rec_start, minus_6d) if start_date >= rec_start else minus_6d

    ga4_df = load_ga4_daily(
        db_path,
        landing_page=lp,
        start_date=lookback_start,
        end_date=end_date,
    )
    apps_df = load_applications_daily(
        db_path,
        term_id=term_id,
        start_date=lookback_start,
        end_date=end_date,
    )
    # 媒体中抜け欠損の正確な判定（first_d < d < last_d）のため、選択講座のみ募集回全期間の広告行を取得する
    ads_df = load_ads_daily(db_path, term_id=term_id)

    return analyze_term_dashboard(
        term_row=term_row,
        ga4_full_df=ga4_df,
        ads_full_df=ads_df,
        apps_full_df=apps_df,
        start_date=start_date,
        end_date=end_date,
        selected_channels=list(selected_channels) if selected_channels is not None else None,
        reference_date=reference_date,
        master_df=master_df,
    )


def load_dashboard_analysis_cached(
    db_path_str: str,
    term_id: str,
    start_date: str,
    end_date: str,
    selected_channels: tuple[str, ...] | None,
    reference_date: str,
) -> DashboardAnalysisResult:
    """画面 2（M-2）向けに選択講座・選択期間（＋先行6日）のみ SQL 取得し、世代＋上限付きでキャッシュする。"""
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


def get_active_db_path() -> Path:
    """セッションまたはデフォルトの DB パスを返す（テスト時に差し替え可能）。"""
    return Path(st.session_state.get("db_path", str(DEFAULT_DB_PATH)))
