r"""マーケ数値管理App（フェーズ 1：必須要件 M-1〜M-7）エントリーポイント。

起動コマンド:
    .\.venv\Scripts\streamlit.exe run app.py
"""

from __future__ import annotations

import streamlit as st

from src.db.schema import init_db
from src.ui.components import (
    get_active_db_path,
    inject_custom_css,
    load_all_tables_cached,
)
from src.ui.page_dashboard import render_page_dashboard
from src.ui.page_import import render_page_import
from src.ui.page_progress import render_page_progress

PAGE_PROGRESS = "📊 目標進捗一覧 (M-3)"
PAGE_DASHBOARD = "📈 チャネル別ダッシュボード (M-2)"
PAGE_IMPORT = "📥 データ取り込み (M-1)"
NAV_PAGES = [PAGE_PROGRESS, PAGE_DASHBOARD, PAGE_IMPORT]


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

    data = load_all_tables_cached(str(db_path))
    summary: dict[str, object] = data["summary"]  # type: ignore[assignment]
    tables_info: dict[str, dict[str, object]] = summary["tables"]  # type: ignore[assignment]

    with st.sidebar:
        st.title("マーケ数値管理App")
        st.caption("講座 LP マーケティング数値 一元管理ダッシュボード（Phase 1: 必須要件）")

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

        st.divider()
        st.caption(
            "📌 将来拡張予定（Phase 2 以降）:  \n"
            "・R-1 ファネル詳細分析  \n"
            "・R-2 講座・目標マスタ管理画面  \n"
            "・R-3 前回募集回との比較"
        )

    active_page = st.session_state["active_page"]
    if active_page == PAGE_PROGRESS:
        render_page_progress(
            on_go_import=lambda: _go_to_page(PAGE_IMPORT),
            on_open_dashboard=lambda tid: _go_to_page(PAGE_DASHBOARD, term_id=tid),
        )
    elif active_page == PAGE_DASHBOARD:
        render_page_dashboard(on_go_import=lambda: _go_to_page(PAGE_IMPORT))
    else:
        render_page_import()


if __name__ == "__main__":
    main()
