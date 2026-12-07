"""画面 4：前回の募集回との比較（R-3）のメイン描画エントリとフィルター制御。"""

from __future__ import annotations

from typing import Callable

import pandas as pd
import streamlit as st

from src.analytics.term_comparison import (
    list_previous_terms,
    pick_default_comparison_term_id,
)
from src.ui.components import (
    get_active_db_path,
    load_sidebar_context_cached,
    load_term_comparison_cached,
    render_conclusion_banner,
    render_empty_db_guide,
    render_missing_reference_date_guide,
    render_page_guide,
)
from src.ui.page_comparison.cross_course_view import _render_cross_course_reference_view
from src.ui.page_comparison.section1_scorecard import _render_section1_scorecard
from src.ui.page_comparison.section2_trajectory import _render_section2_trajectory_fragment
from src.ui.page_comparison.section3_factors import _render_section3_factor_breakdown

PAGE_ID_COMPARISON = "comparison"


def _sync_comparison_term_state(master_df: pd.DataFrame) -> tuple[list[str], dict[str, str]]:
    """ページ進入・他画面遷移時の募集回選択状態を同期し、選択肢とラベル辞書を返す。"""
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
    return term_ids, term_labels


def _render_comparison_filter_card(
    master_df: pd.DataFrame,
    term_ids: list[str],
    term_labels: dict[str, str],
) -> tuple[str, str | None]:
    """① 比較する募集回・② 比較対象の過去回セレクトボックスのカードを描画する。"""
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
    return selected_term_id, compare_term_id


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

    term_ids, term_labels = _sync_comparison_term_state(master_df)
    selected_term_id, compare_term_id = _render_comparison_filter_card(
        master_df, term_ids, term_labels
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
