"""画面 2：流入チャネル別時系列ダッシュボード（M-2）のメイン描画とフィルター構成。"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
import streamlit as st

from src.analytics.channel_metrics import DashboardAnalysisResult
from src.analytics.constants import (
    ALL_KNOWN_CHANNELS,
    GRANULARITY_LABELS,
    GRANULARITY_OPTIONS,
    GRANULARITY_ROLLING_7D,
    GRANULARITY_WEEKLY,
)
from src.ui.components import (
    compute_safe_out_of_period_bounds,
    get_active_db_path,
    get_shared_channels,
    get_shared_date_range,
    get_shared_granularity,
    get_shared_include_out,
    load_dashboard_analysis_cached,
    load_sidebar_context_cached,
    load_term_filter_meta_cached,
    parse_date_range_selection,
    render_empty_db_guide,
    render_missing_reference_date_guide,
    render_page_guide,
    render_source_date_sync_notice,
    sanitize_date_range_state,
    save_shared_channels,
    save_shared_date_range,
    save_shared_granularity,
    save_shared_include_out,
    str_to_date,
)
from src.ui.page_dashboard.helpers import PAGE_ID_DASHBOARD
from src.ui.page_dashboard.highlights import _render_change_highlights
from src.ui.page_dashboard.section_a import _render_section_a
from src.ui.page_dashboard.section_b import _render_section_b
from src.ui.page_dashboard.section_c import _render_section_c_fragment


def _init_dashboard_term_state(term_ids: list[str]) -> bool:
    """画面遷移時のセッション状態を同期し、初回遷移フラグ（just_entered）を返す。"""
    just_entered = st.session_state.get("last_rendered_page") != PAGE_ID_DASHBOARD
    st.session_state["last_rendered_page"] = PAGE_ID_DASHBOARD

    if "pending_term_id" in st.session_state:
        pending_tid = st.session_state.pop("pending_term_id")
        if pending_tid in term_ids:
            st.session_state["dashboard_term_select"] = pending_tid
            st.session_state["selected_term_id"] = pending_tid

    default_term = st.session_state.get("selected_term_id")
    if (
        just_entered
        or "dashboard_term_select" not in st.session_state
        or st.session_state["dashboard_term_select"] not in term_ids
    ):
        st.session_state["dashboard_term_select"] = (
            default_term if default_term in term_ids else term_ids[0]
        )
    return just_entered


def _prepare_dashboard_date_range(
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

    include_out_key = f"include_out_{selected_term_id}"
    if just_entered or include_out_key not in st.session_state:
        st.session_state[include_out_key] = get_shared_include_out(selected_term_id)
    include_out_current = bool(st.session_state.get(include_out_key, False))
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

    date_key = f"date_range_{selected_term_id}_{include_out_current}"
    shared_range = get_shared_date_range(
        term_id=selected_term_id,
        include_out=include_out_current,
        min_avail=min_avail,
        max_avail=max_avail,
        default_start=rec_start,
        default_end=default_end,
    )
    sanitize_date_range_state(
        widget_key=date_key,
        min_avail=min_avail,
        max_avail=max_avail,
        fallback_range=shared_range,
        force_reset=just_entered,
    )
    return include_out_key, include_out_current, date_key, min_avail, max_avail


def _render_top_filter_card(
    db_path: Path | str,
    master_df: pd.DataFrame,
    ref_date: str,
    just_entered: bool,
) -> tuple[str, pd.Series, list[str], str | None, str | None]:
    """① 講座選択・② 集計期間選択・期間外トグルの共通フィルターカードを描画する。"""
    term_ids = list(master_df["term_id"])
    term_labels = {
        str(r.term_id): f"{r.course_name} ({r.term_id}｜{r.recruitment_start}〜{r.recruitment_end})"
        for r in master_df.itertuples(index=False)
    }

    with st.container(border=True, key="card_dash_filter_top"):
        f_col1, f_col2 = st.columns([3, 2])
        with f_col1:
            selected_term_id = st.selectbox(
                "① 講座（募集回）を選択",
                options=term_ids,
                format_func=lambda tid: term_labels[tid],
                key="dashboard_term_select",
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

        include_out_key, include_out_current, date_key, min_avail, max_avail = (
            _prepare_dashboard_date_range(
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
                key=date_key,
            )
            start_str, end_str = parse_date_range_selection(date_val)
            save_shared_date_range(selected_term_id, include_out_current, start_str, end_str)

        new_include_out = st.checkbox(
            "募集期間外のトラフィックも含めて期間選択可能にする（デフォルト OFF）",
            key=include_out_key,
            help="募集期間外は申込フォーム閉鎖中のため本申込 0 件です。同一 LP を使う別募集回の期間は混入防止のため自動で除外されます。",
        )
        save_shared_include_out(selected_term_id, bool(new_include_out))
        render_source_date_sync_notice(
            apps_max_date=filter_meta.get("apps_max_date"),  # type: ignore[arg-type]
            ga4_max_date=filter_meta.get("ga4_max_date"),  # type: ignore[arg-type]
            ads_max_date=filter_meta.get("ads_max_date"),  # type: ignore[arg-type]
            common_max_date=common_max,
            selected_end_date=end_str,
        )

    return selected_term_id, term_row, lp_channels, start_str, end_str


def _render_channel_and_granularity_card(
    selected_term_id: str,
    lp_channels: list[str],
    just_entered: bool,
) -> tuple[list[str], str, object]:
    """③ 流入チャネル絞り込み・④ 共通粒度切替カードを描画し、(selected_channels, granularity, caption_slot) を返す。"""
    available_channels = sorted(
        set(lp_channels).union(set(ALL_KNOWN_CHANNELS))
        if lp_channels
        else set(ALL_KNOWN_CHANNELS),
        key=lambda c: ALL_KNOWN_CHANNELS.index(c) if c in ALL_KNOWN_CHANNELS else 999,
    )
    ch_key = f"channels_{selected_term_id}"
    if just_entered or ch_key not in st.session_state:
        st.session_state[ch_key] = get_shared_channels(selected_term_id, available_channels)

    gran_key = "dashboard_granularity_radio"
    if just_entered or gran_key not in st.session_state:
        shared_g = get_shared_granularity()
        st.session_state[gran_key] = (
            shared_g if shared_g in GRANULARITY_OPTIONS else GRANULARITY_ROLLING_7D
        )

    with st.container(border=True, key="card_dash_filter_channel"):
        ch_col, gr_col = st.columns([3, 2])
        with ch_col:
            selected_channels = st.multiselect(
                "③ 流入チャネルで絞り込み（下の変化サマリー・セクション B・C に連動）",
                options=available_channels,
                key=ch_key,
            )
            save_shared_channels(selected_term_id, selected_channels)
        with gr_col:
            granularity = st.radio(
                "④ グラフの表示粒度（セクション B・C 共通）",
                options=list(GRANULARITY_OPTIONS),
                format_func=lambda g: GRANULARITY_LABELS[g],
                horizontal=True,
                key=gran_key,
                help=(
                    "7 日ローリング合算は単純な日次率の平均ではなく「直近 7 日合計分子 ÷ 直近 7 日合計分母」で算出します"
                    "（欠損日は両側除外・欠損当日は空白保持）。"
                ),
            )
            save_shared_granularity(granularity)
        gran_caption_slot = st.empty()

    return selected_channels, granularity, gran_caption_slot


def _update_granularity_caption(
    gran_caption_slot,
    granularity: str,
    res: DashboardAnalysisResult,
) -> None:
    """選択中の集計粒度に応じた説明キャプションを更新する。"""
    if granularity == GRANULARITY_ROLLING_7D:
        partial_note = (
            " ※先頭最大 6 日間は募集開始日以降の累積窓で算出しています。"
            if res.has_partial_rolling_head
            else " ※選択期間の開始日前（同募集回内・最大 6 日前）も含めて 7 日窓を算出しています。"
        )
        gran_caption_slot.caption(
            "表示中：**7 日ローリング合算** — CVR・CPA は「直近 7 日合計分子 ÷ 直近 7 日合計分母」（欠損日両側除外・欠損当日は空白保持）、"
            f"セッション数は共通稼働日基準の直近 7 日 1 日あたり平均で表示しています。{partial_note}"
        )
    elif granularity == GRANULARITY_WEEKLY:
        gran_caption_slot.caption(
            "表示中：**週次集計（月曜始まり）** — CVR・CPA は週合計分子 ÷ 週合計分母（欠損日両側除外）、セッション数は週合計で表示しています。"
        )
    else:
        gran_caption_slot.caption(
            "表示中：**日次（詳細）** — 各日の生値を表示しています（分母 0・欠損日は算出不可／欠損としてプロットしません）。"
        )


def render_page_dashboard(
    on_go_import: Callable[[], None],
    on_open_funnel: Callable[[str], None] | None = None,
) -> None:
    """画面 2：流入チャネル別時系列ダッシュボードを描画する。"""
    st.title("📈 チャネル別ダッシュボード（流入・申込率・広告費）")

    db_path = get_active_db_path()
    ctx = load_sidebar_context_cached(str(db_path))
    summary: dict[str, object] = ctx["summary"]  # type: ignore[assignment]
    if not summary.get("has_core_data"):
        render_empty_db_guide(on_go_import)
        return
    if not summary.get("reference_date"):
        render_missing_reference_date_guide(on_go_import, summary)
        return

    render_page_guide(
        summary="講座ごとの確定申込数・チャネル別推移・広告コスパ（CPA）を 1 画面で確認するダッシュボードです。",
        steps=[
            ("1. 講座全体の成績", "確定申込数と全体 CVR"),
            ("2. 直近の変化", "直近 7 日で悪化した指標の有無"),
            ("3. チャネル別の推移", "流入数と 3 段階申込率"),
            ("4. 広告コスパ (CPA)", "広告 1 件獲得あたりの費用"),
        ],
    )

    master_df: pd.DataFrame = ctx["master"]  # type: ignore[assignment]
    ref_date = str(summary["reference_date"])
    just_entered = _init_dashboard_term_state(list(master_df["term_id"]))

    selected_term_id, term_row, lp_channels, start_str, end_str = _render_top_filter_card(
        db_path=db_path,
        master_df=master_df,
        ref_date=ref_date,
        just_entered=just_entered,
    )
    if start_str is None or end_str is None:
        st.info("集計期間が未選択です。上の **「② 集計期間を選択」** から開始日・終了日を選択してください。")
        return

    # セクション A 用カード（③ チャネル絞り込みより上に配置し「動かない」誤認を防ぐ）
    sec_a_container = st.container(border=True, key="card_dash_sec_a")

    selected_channels, granularity, gran_caption_slot = _render_channel_and_granularity_card(
        selected_term_id=selected_term_id,
        lp_channels=lp_channels,
        just_entered=just_entered,
    )
    res = load_dashboard_analysis_cached(
        str(db_path),
        term_id=selected_term_id,
        start_date=start_str,
        end_date=end_str,
        selected_channels=tuple(selected_channels),
        reference_date=ref_date,
    )
    _update_granularity_caption(gran_caption_slot, granularity, res)

    course_name = str(term_row["course_name"])
    rec_start = str(term_row["recruitment_start"])
    rec_end = str(term_row["recruitment_end"])
    period_label = f"{start_str}〜{end_str}"

    with sec_a_container:
        _render_section_a(res, course_name, selected_term_id, period_label, rec_start, rec_end)

    with st.container(border=True, key="card_dash_highlights"):
        _render_change_highlights(res, course_name, start_str, end_str, selected_channels)

    with st.container(border=True, key="card_dash_sec_b"):
        _render_section_b(
            res,
            course_name,
            period_label,
            granularity,
            on_open_funnel=(
                (lambda: on_open_funnel(selected_term_id)) if on_open_funnel is not None else None
            ),
        )

    with st.container(border=True, key="card_dash_sec_c"):
        _render_section_c_fragment(res, course_name, period_label, selected_channels, granularity)
