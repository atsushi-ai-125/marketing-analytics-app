"""画面間（M-2 ↔ R-1 / R-2 / R-3）の日付・期間外・チャネル・粒度フィルタ共有状態ヘルパー。"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd
import streamlit as st

from src.analytics.constants import GRANULARITY_ROLLING_7D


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


def save_shared_date_range(
    term_id: str, include_out: bool, start_str: str | None, end_str: str | None
) -> None:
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


def clear_shared_channels(term_id: str) -> None:
    """該当 term_id の共有チャネル絞り込みと M-2/R-1 ウィジェット状態を削除し、全チャネル初期状態へ戻す。"""
    tid = str(term_id)
    if "shared_channels" in st.session_state and isinstance(st.session_state["shared_channels"], dict):
        updated = dict(st.session_state["shared_channels"])
        updated.pop(tid, None)
        st.session_state["shared_channels"] = updated
    for wk in (f"channels_{tid}", f"funnel_channels_{tid}"):
        st.session_state.pop(wk, None)


def get_shared_granularity() -> str:
    return str(st.session_state.get("shared_granularity", GRANULARITY_ROLLING_7D))


def save_shared_granularity(granularity: str) -> None:
    st.session_state["shared_granularity"] = str(granularity)
