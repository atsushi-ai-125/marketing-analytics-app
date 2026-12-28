r"""マーケ数値管理App（フェーズ 1：必須要件 M-1〜M-7）エントリーポイント。

起動コマンド:
    .\.venv\Scripts\python.exe -m streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from src.db.schema import init_db
from src.ui.components import (
    clear_shared_channels,
    get_active_db_path,
    inject_custom_css,
    load_sidebar_context_cached,
    save_shared_channels,
    save_shared_date_range,
    save_shared_include_out,
)
from src.ui.page_alerts import render_page_alerts
from src.ui.page_comparison import render_page_comparison
from src.ui.page_dashboard import render_page_dashboard
from src.ui.page_forecast import render_page_forecast
from src.ui.page_funnel import render_page_funnel
from src.ui.page_import import render_page_import
from src.ui.page_master import render_page_master
from src.ui.page_progress import render_page_progress

PAGE_PROGRESS = "📊 目標進捗一覧"
PAGE_DASHBOARD = "📈 チャネル別ダッシュボード"
PAGE_FUNNEL = "🔍 ファネル分析"
PAGE_COMPARISON = "🔁 前回募集比較"
PAGE_FORECAST = "🔮 着地予測"
PAGE_ALERTS = "🔔 アラート・通知"
PAGE_IMPORT = "📥 データ取り込み"
PAGE_MASTER = "⚙️ 講座・目標管理"

ANALYSIS_PAGES = [
    PAGE_PROGRESS,
    PAGE_ALERTS,
    PAGE_FORECAST,
    PAGE_FUNNEL,
    PAGE_DASHBOARD,
    PAGE_COMPARISON,
]
MANAGE_PAGES = [PAGE_IMPORT, PAGE_MASTER]
NAV_PAGES = ANALYSIS_PAGES + MANAGE_PAGES


def _sync_nav_state(target_page: str) -> None:
    """サイドバー 2 グループ（分析・確認 / データ・設定管理）の排他選択状態を同期する。"""
    st.session_state["active_page"] = target_page
    if target_page in ANALYSIS_PAGES:
        st.session_state["sidebar_nav_radio"] = target_page
        st.session_state["sidebar_nav_manage"] = None
    elif target_page in MANAGE_PAGES:
        st.session_state["sidebar_nav_radio"] = None
        st.session_state["sidebar_nav_manage"] = target_page
    else:
        st.session_state["active_page"] = PAGE_PROGRESS
        st.session_state["sidebar_nav_radio"] = PAGE_PROGRESS
        st.session_state["sidebar_nav_manage"] = None


def _on_select_analysis_nav() -> None:
    chosen = st.session_state.get("sidebar_nav_radio")
    if chosen is not None:
        st.session_state["sidebar_nav_manage"] = None
        st.session_state["active_page"] = chosen


def _on_select_manage_nav() -> None:
    chosen = st.session_state.get("sidebar_nav_manage")
    if chosen is not None:
        st.session_state["sidebar_nav_radio"] = None
        st.session_state["active_page"] = chosen


def _go_to_page(
    page_name: str,
    term_id: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    channels: list[str] | None = None,
) -> None:
    st.session_state["pending_nav_page"] = page_name
    if term_id is not None:
        tid = str(term_id)
        st.session_state["selected_term_id"] = tid
        st.session_state["pending_term_id"] = tid
        if start_date and end_date:
            save_shared_include_out(tid, False)
            save_shared_date_range(tid, False, str(start_date), str(end_date))
            for wk in (
                f"include_out_{tid}",
                f"funnel_include_out_{tid}",
                f"date_range_{tid}_False",
                f"funnel_date_range_{tid}_False",
            ):
                st.session_state.pop(wk, None)
        if channels is not None:
            if channels:
                save_shared_channels(tid, list(channels))
                for wk in (f"channels_{tid}", f"funnel_channels_{tid}"):
                    st.session_state.pop(wk, None)
            else:
                clear_shared_channels(tid)


_INSIGHT_PAGE_KEY_MAP: dict[str, str] = {
    "dashboard": PAGE_DASHBOARD,
    "funnel": PAGE_FUNNEL,
    "comparison": PAGE_COMPARISON,
    "forecast": PAGE_FORECAST,
    "alerts": PAGE_ALERTS,
    "import": PAGE_IMPORT,
}


def _go_to_insight_target(
    page_key: str,
    term_id: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    channels: list[str] | None = None,
) -> None:
    """インサイト要約の推奨遷移ボタンから対象画面へ期間・チャネルを引き継いで移動する。"""
    target_page = _INSIGHT_PAGE_KEY_MAP.get(page_key, PAGE_DASHBOARD)
    _go_to_page(
        target_page,
        term_id=term_id,
        start_date=start_date,
        end_date=end_date,
        channels=channels,
    )


def main() -> None:
    st.set_page_config(
        page_title="マーケ数値管理App",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    db_path = get_active_db_path()
    init_db(db_path)

    if "pending_nav_page" in st.session_state:
        _sync_nav_state(str(st.session_state.pop("pending_nav_page")))
    elif "active_page" not in st.session_state:
        _sync_nav_state(PAGE_PROGRESS)
    else:
        # 初期描画や外部からの状態設定時でも両ラジオキーが必ず存在するように補完
        if "sidebar_nav_radio" not in st.session_state or "sidebar_nav_manage" not in st.session_state:
            _sync_nav_state(str(st.session_state["active_page"]))

    data = load_sidebar_context_cached(str(db_path))
    summary: dict[str, object] = data["summary"]  # type: ignore[assignment]
    tables_info: dict[str, dict[str, object]] = summary["tables"]  # type: ignore[assignment]

    with st.sidebar:
        st.title("マーケ数値管理App")
        st.caption("講座 LP マーケティング数値 一元管理ダッシュボード")

        st.markdown("**📊 分析・確認**")
        st.caption("上 3 つ：気づく ／ 下 3 つ：原因を調べる")
        st.radio(
            "分析・確認メニュー",
            options=ANALYSIS_PAGES,
            key="sidebar_nav_radio",
            label_visibility="collapsed",
            on_change=_on_select_analysis_nav,
        )

        st.markdown("**🛠️ データ・設定管理**")
        st.radio(
            "データ・設定管理メニュー",
            options=MANAGE_PAGES,
            key="sidebar_nav_manage",
            label_visibility="collapsed",
            on_change=_on_select_manage_nav,
        )

        st.divider()
        st.markdown("**データ状態**")
        st.markdown(f"- 基準日（最新日）: `{summary.get('reference_date') or '未登録'}`")
        source_max: dict[str, str | None] = summary.get("source_max_dates", {})  # type: ignore[assignment]
        distinct_src_dates = {d for d in source_max.values() if d}
        has_missing_src = any(
            source_max.get(k) is None for k in ("applications_daily", "ga4_daily", "ads_daily")
        )
        if distinct_src_dates and (len(distinct_src_dates) > 1 or has_missing_src):
            st.caption(
                f"最終日内訳｜申込 `{source_max.get('applications_daily') or '未登録'}` / "
                f"GA4 `{source_max.get('ga4_daily') or '未登録'}` / "
                f"広告 `{source_max.get('ads_daily') or '未登録'}`"
            )
        st.markdown(f"- 登録募集回数: `{tables_info['course_master']['rows']} 件`")
        st.markdown(f"- 最終更新: `{summary.get('last_imported_at') or '未実行'}`")

    # 万一どちらも None になった場合は active_page をフォールバック維持
    active_page = (
        st.session_state.get("sidebar_nav_radio")
        or st.session_state.get("sidebar_nav_manage")
        or st.session_state.get("active_page")
        or PAGE_PROGRESS
    )
    st.session_state["active_page"] = active_page

    if active_page == PAGE_PROGRESS:
        st.session_state["last_rendered_page"] = "progress"
        render_page_progress(
            on_go_import=lambda: _go_to_page(PAGE_IMPORT),
            on_open_dashboard=lambda tid: _go_to_page(PAGE_DASHBOARD, term_id=tid),
            on_open_comparison=lambda tid: _go_to_page(PAGE_COMPARISON, term_id=tid),
            on_open_alerts=lambda: _go_to_page(PAGE_ALERTS),
            on_navigate_insight=_go_to_insight_target,
        )
    elif active_page == PAGE_DASHBOARD:
        render_page_dashboard(
            on_go_import=lambda: _go_to_page(PAGE_IMPORT),
            on_open_funnel=lambda tid: _go_to_page(PAGE_FUNNEL, term_id=tid),
        )
    elif active_page == PAGE_FUNNEL:
        render_page_funnel(
            on_go_import=lambda: _go_to_page(PAGE_IMPORT),
            on_open_dashboard=lambda tid: _go_to_page(PAGE_DASHBOARD, term_id=tid),
        )
    elif active_page == PAGE_COMPARISON:
        render_page_comparison(
            on_go_import=lambda: _go_to_page(PAGE_IMPORT),
            on_open_dashboard=lambda tid: _go_to_page(PAGE_DASHBOARD, term_id=tid),
            on_open_funnel=lambda tid: _go_to_page(PAGE_FUNNEL, term_id=tid),
        )
    elif active_page == PAGE_FORECAST:
        render_page_forecast(
            on_go_import=lambda: _go_to_page(PAGE_IMPORT),
            on_open_dashboard=lambda tid: _go_to_page(PAGE_DASHBOARD, term_id=tid),
            on_open_funnel=lambda tid: _go_to_page(PAGE_FUNNEL, term_id=tid),
        )
    elif active_page == PAGE_ALERTS:
        render_page_alerts(
            on_go_import=lambda: _go_to_page(PAGE_IMPORT),
            on_open_progress=lambda: _go_to_page(PAGE_PROGRESS),
            on_open_dashboard=lambda tid: _go_to_page(PAGE_DASHBOARD, term_id=tid),
            on_open_funnel=lambda tid: _go_to_page(PAGE_FUNNEL, term_id=tid),
            on_open_comparison=lambda tid: _go_to_page(PAGE_COMPARISON, term_id=tid),
        )
    elif active_page == PAGE_MASTER:
        render_page_master(
            on_go_progress=lambda: _go_to_page(PAGE_PROGRESS),
        )
    else:
        st.session_state["last_rendered_page"] = "import"
        render_page_import(
            on_go_master=lambda: _go_to_page(PAGE_MASTER),
            on_open_alerts=lambda: _go_to_page(PAGE_ALERTS),
        )


if __name__ == "__main__":
    main()
