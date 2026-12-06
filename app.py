r"""マーケ数値管理App（フェーズ 1：必須要件 M-1〜M-7）エントリーポイント。

起動コマンド:
    .\.venv\Scripts\python.exe -m streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from src.db.schema import init_db
from src.ui.components import (
    get_active_db_path,
    inject_custom_css,
    load_sidebar_context_cached,
)
from src.ui.page_comparison import render_page_comparison
from src.ui.page_dashboard import render_page_dashboard
from src.ui.page_funnel import render_page_funnel
from src.ui.page_import import render_page_import
from src.ui.page_progress import render_page_progress

PAGE_PROGRESS = "📊 目標進捗一覧"
PAGE_DASHBOARD = "📈 チャネル別ダッシュボード"
PAGE_FUNNEL = "🔍 ファネル分析"
PAGE_COMPARISON = "🔁 前回募集比較"
PAGE_IMPORT = "📥 データ取り込み"
NAV_PAGES = [PAGE_PROGRESS, PAGE_DASHBOARD, PAGE_FUNNEL, PAGE_COMPARISON, PAGE_IMPORT]


def _go_to_page(page_name: str, term_id: str | None = None) -> None:
    st.session_state["pending_nav_page"] = page_name
    if term_id is not None:
        st.session_state["selected_term_id"] = term_id
        st.session_state["pending_term_id"] = term_id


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
        st.session_state["sidebar_nav_radio"] = st.session_state.pop("pending_nav_page")
    if "sidebar_nav_radio" not in st.session_state:
        st.session_state["sidebar_nav_radio"] = PAGE_PROGRESS

    data = load_sidebar_context_cached(str(db_path))
    summary: dict[str, object] = data["summary"]  # type: ignore[assignment]
    tables_info: dict[str, dict[str, object]] = summary["tables"]  # type: ignore[assignment]

    with st.sidebar:
        st.title("マーケ数値管理App")
        st.caption("講座 LP マーケティング数値 一元管理ダッシュボード")

        chosen_page = st.radio(
            "メニュー",
            options=NAV_PAGES,
            key="sidebar_nav_radio",
        )
        st.session_state["active_page"] = chosen_page

        st.divider()
        st.markdown("**データ状態**")
        st.markdown(f"- 基準日（最新日）: `{summary.get('reference_date') or '未登録'}`")
        st.markdown(f"- 登録募集回数: `{tables_info['course_master']['rows']} 件`")
        st.markdown(f"- 最終更新: `{summary.get('last_imported_at') or '未実行'}`")

    active_page = st.session_state["active_page"]
    if active_page == PAGE_PROGRESS:
        st.session_state["last_rendered_page"] = "progress"
        render_page_progress(
            on_go_import=lambda: _go_to_page(PAGE_IMPORT),
            on_open_dashboard=lambda tid: _go_to_page(PAGE_DASHBOARD, term_id=tid),
            on_open_comparison=lambda tid: _go_to_page(PAGE_COMPARISON, term_id=tid),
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
    else:
        st.session_state["last_rendered_page"] = "import"
        render_page_import()


if __name__ == "__main__":
    main()
