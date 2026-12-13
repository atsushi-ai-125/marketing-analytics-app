"""画面 3（R-1）ファネル分析のフィルター状態管理およびフィルターカード描画。"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
import streamlit as st

from src.analytics.constants import (
    ALL_KNOWN_CHANNELS,
    GRANULARITY_LABELS,
    GRANULARITY_OPTIONS,
    GRANULARITY_ROLLING_7D,
)
from src.ui.components import (
    compute_safe_out_of_period_bounds,
    get_shared_channels,
    get_shared_date_range,
    get_shared_granularity,
    get_shared_include_out,
    load_term_filter_meta_cached,
    parse_date_range_selection,
    render_source_date_sync_notice,
    sanitize_date_range_state,
    save_shared_channels,
    save_shared_date_range,
    save_shared_granularity,
    save_shared_include_out,
    str_to_date,
)

PAGE_ID_FUNNEL = "funnel"


def _init_funnel_term_state(term_ids: list[str]) -> bool:
    """ページ遷移時の募集回選択状態を同期し、初回遷移フラグ（just_entered）を返す。"""
    just_entered = st.session_state.get("last_rendered_page") != PAGE_ID_FUNNEL
    st.session_state["last_rendered_page"] = PAGE_ID_FUNNEL

    if "pending_term_id" in st.session_state:
        pending_tid = st.session_state.pop("pending_term_id")
        if pending_tid in term_ids:
            st.session_state["funnel_term_select"] = pending_tid
            st.session_state["selected_term_id"] = pending_tid

    shared_tid = st.session_state.get("selected_term_id")
    if (
        just_entered
        or "funnel_term_select" not in st.session_state
        or st.session_state["funnel_term_select"] not in term_ids
    ):
        st.session_state["funnel_term_select"] = (
            shared_tid if shared_tid in term_ids else term_ids[0]
        )
    return just_entered


def _prepare_funnel_date_range(
    selected_term_id: str,
    term_row: pd.Series,
    master_df: pd.DataFrame,
    filter_meta: dict[str, object],
    rec_start: str,
    eff_rec_end: str,
    just_entered: bool,
) -> tuple[str, bool, str, str, str]:
    """期間外トグル状態・選択可能日付範囲・date_input 用キーを初期化して返す。"""
    lp_min_date: str | None = filter_meta["lp_min_date"]  # type: ignore[assignment]
    lp_max_date: str | None = filter_meta["lp_max_date"]  # type: ignore[assignment]
    common_max: str | None = filter_meta["common_max_date"]  # type: ignore[assignment]

    default_end = max(rec_start, eff_rec_end)
    if common_max and rec_start <= common_max <= default_end:
        default_end = common_max

    include_out_wkey = f"funnel_include_out_{selected_term_id}"
    if just_entered or include_out_wkey not in st.session_state:
        st.session_state[include_out_wkey] = get_shared_include_out(selected_term_id)
    include_out_current = bool(st.session_state.get(include_out_wkey, False))

    if include_out_current:
        min_avail, max_avail = compute_safe_out_of_period_bounds(
            term_row=term_row,
            master_df=master_df,
            lp_min_date=lp_min_date,
            lp_max_date=lp_max_date,
            eff_rec_end=max(rec_start, eff_rec_end),
        )
    else:
        min_avail = rec_start
        max_avail = max(rec_start, eff_rec_end)

    date_wkey = f"funnel_date_range_{selected_term_id}_{include_out_current}"
    shared_range = get_shared_date_range(
        term_id=selected_term_id,
        include_out=include_out_current,
        min_avail=min_avail,
        max_avail=max_avail,
        default_start=rec_start,
        default_end=default_end,
    )
    sanitize_date_range_state(
        widget_key=date_wkey,
        min_avail=min_avail,
        max_avail=max_avail,
        fallback_range=shared_range,
        force_reset=just_entered,
    )
    return include_out_wkey, include_out_current, date_wkey, min_avail, max_avail


def _render_top_filter_options_row(
    selected_term_id: str,
    include_out_wkey: str,
    filter_meta: dict[str, object],
    common_max: str | None,
    end_str: str | None,
    on_open_dashboard: Callable[[str], None] | None,
) -> None:
    """期間外チェックボックス・M-2 ダッシュボード遷移ボタン・データ基準日通知を描画する。"""
    opt_l, opt_r = st.columns([2, 1])
    with opt_l:
        new_include_out = st.checkbox(
            "募集期間外も含めて期間選択する（既定 OFF）",
            key=include_out_wkey,
            help="募集期間外は申込フォーム閉鎖中のため本申込 0 件です。同一 LP を使う別募集回の期間は自動除外されます。",
        )
        save_shared_include_out(selected_term_id, bool(new_include_out))
    with opt_r:
        if on_open_dashboard is not None:
            if st.button(
                "📈 チャネル別ダッシュボードへ",
                key="funnel_go_dashboard_btn",
                width="stretch",
            ):
                on_open_dashboard(selected_term_id)
                st.rerun()
    render_source_date_sync_notice(
        apps_max_date=filter_meta.get("apps_max_date"),  # type: ignore[arg-type]
        ga4_max_date=filter_meta.get("ga4_max_date"),  # type: ignore[arg-type]
        ads_max_date=filter_meta.get("ads_max_date"),  # type: ignore[arg-type]
        common_max_date=common_max,
        selected_end_date=end_str,
    )


def _render_funnel_top_filter_card(
    db_path: Path | str,
    master_df: pd.DataFrame,
    ref_date: str,
    just_entered: bool,
    on_open_dashboard: Callable[[str], None] | None,
) -> tuple[str, pd.Series, list[str], str | None, str | None]:
    """① 講座選択・② 集計期間・期間外トグル・M-2 遷移ボタンのカードを描画する。"""
    term_ids = list(master_df["term_id"])
    term_labels = {
        str(r.term_id): f"{r.course_name} ({r.term_id}｜{r.recruitment_start}〜{r.recruitment_end})"
        for r in master_df.itertuples(index=False)
    }

    with st.container(border=True, key="card_funnel_filter_top"):
        f_col1, f_col2 = st.columns([3, 2])
        with f_col1:
            selected_term_id = st.selectbox(
                "① 講座（募集回）を選択",
                options=term_ids,
                format_func=lambda tid: term_labels[tid],
                key="funnel_term_select",
            )
            st.session_state["selected_term_id"] = selected_term_id

        term_row = master_df[master_df["term_id"] == selected_term_id].iloc[0]
        rec_start = str(term_row["recruitment_start"])
        rec_end = str(term_row["recruitment_end"])
        eff_rec_end = min(rec_end, ref_date) if rec_start <= ref_date else rec_end

        filter_meta = load_term_filter_meta_cached(
            str(db_path),
            course_id=str(term_row["course_id"]),
            term_id=selected_term_id,
            landing_page=str(term_row["landing_page"]),
            rec_start=rec_start,
            eff_rec_end=eff_rec_end,
        )
        lp_channels: list[str] = filter_meta["lp_channels"]  # type: ignore[assignment]
        common_max: str | None = filter_meta["common_max_date"]  # type: ignore[assignment]

        include_out_wkey, include_out_current, date_wkey, min_avail, max_avail = (
            _prepare_funnel_date_range(
                selected_term_id=selected_term_id,
                term_row=term_row,
                master_df=master_df,
                filter_meta=filter_meta,
                rec_start=rec_start,
                eff_rec_end=eff_rec_end,
                just_entered=just_entered,
            )
        )

        with f_col2:
            date_val = st.date_input(
                "② 集計期間を選択",
                min_value=str_to_date(min_avail),
                max_value=str_to_date(max_avail),
                key=date_wkey,
            )
            start_str, end_str = parse_date_range_selection(date_val)
            save_shared_date_range(selected_term_id, include_out_current, start_str, end_str)

        _render_top_filter_options_row(
            selected_term_id=selected_term_id,
            include_out_wkey=include_out_wkey,
            filter_meta=filter_meta,
            common_max=common_max,
            end_str=end_str,
            on_open_dashboard=on_open_dashboard,
        )

    return selected_term_id, term_row, lp_channels, start_str, end_str


def _render_funnel_channel_granularity_card(
    selected_term_id: str,
    lp_channels: list[str],
    just_entered: bool,
) -> tuple[list[str], str]:
    """③ 流入チャネル絞り込み・④ 時系列粒度切替カードを描画する。"""
    available_channels = sorted(
        set(lp_channels).union(set(ALL_KNOWN_CHANNELS))
        if lp_channels
        else set(ALL_KNOWN_CHANNELS),
        key=lambda c: ALL_KNOWN_CHANNELS.index(c) if c in ALL_KNOWN_CHANNELS else 999,
    )
    ch_wkey = f"funnel_channels_{selected_term_id}"
    if just_entered or ch_wkey not in st.session_state:
        st.session_state[ch_wkey] = get_shared_channels(selected_term_id, available_channels)

    gran_wkey = "funnel_granularity_radio"
    if just_entered or gran_wkey not in st.session_state:
        shared_g = get_shared_granularity()
        st.session_state[gran_wkey] = (
            shared_g if shared_g in GRANULARITY_OPTIONS else GRANULARITY_ROLLING_7D
        )

    with st.container(border=True, key="card_funnel_filter_channel"):
        ch_col, gr_col = st.columns([3, 2])
        with ch_col:
            selected_channels = st.multiselect(
                "③ 流入チャネルで絞り込み（下の第 2 層・第 3 層に連動）",
                options=available_channels,
                key=ch_wkey,
            )
            save_shared_channels(selected_term_id, selected_channels)
        with gr_col:
            granularity = st.radio(
                "④ 時系列グラフの表示粒度（第 3 層に連動）",
                options=list(GRANULARITY_OPTIONS),
                format_func=lambda g: GRANULARITY_LABELS[g],
                horizontal=True,
                key=gran_wkey,
                help="7 日ローリング合算は単純な日次率の平均ではなく「直近 7 日合計分子 ÷ 直近 7 日合計分母」で算出します。",
            )
            save_shared_granularity(granularity)
    return selected_channels, granularity
