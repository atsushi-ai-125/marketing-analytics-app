"""画面 R-2（講座・目標管理）の新規講座・新規募集回登録パネル。"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

from src.ingestion.master_service import (
    create_course_term,
    suggest_next_course_id,
    suggest_next_term_defaults,
    validate_new_term_input,
)
from src.ui.components import clear_data_cache
from src.ui.page_master.helpers import (
    ADD_SUBMODE_EXISTING,
    ADD_SUBMODE_NEW,
    MODE_EDIT,
    _format_budget_hint,
    _format_date_input,
    _to_date,
)


def _render_add_dates_and_targets(
    kp: str,
    default_rec_start: date,
    default_rec_end: date,
    default_course_start: date,
    default_target_apps: int,
    default_ad_budget: int,
) -> tuple[str, str, str, int, int]:
    """新規登録フォーム共通の募集期間・開講日・目標申込数・広告予算入力欄を描画して返す。"""
    d1, d2, d3 = st.columns(3)
    with d1:
        in_rec_start = st.date_input("募集開始日", value=default_rec_start, key=f"{kp}_rec_start")
    with d2:
        in_rec_end = st.date_input("募集終了日（当日含む）", value=default_rec_end, key=f"{kp}_rec_end")
    with d3:
        in_course_start = st.date_input("開講日", value=default_course_start, key=f"{kp}_course_start")

    n1, n2 = st.columns(2)
    with n1:
        in_target_apps = int(
            st.number_input(
                "目標申込数（件）",
                min_value=1,
                step=100,
                value=default_target_apps,
                key=f"{kp}_target_apps",
            )
        )
        st.caption(f"入力中: **{in_target_apps:,} 件**")
    with n2:
        in_ad_budget = int(
            st.number_input(
                "広告予算（円）",
                min_value=0,
                step=100000,
                value=default_ad_budget,
                key=f"{kp}_ad_budget",
            )
        )
        st.caption(_format_budget_hint(in_target_apps, in_ad_budget))

    return (
        _format_date_input(in_rec_start),
        _format_date_input(in_rec_end),
        _format_date_input(in_course_start),
        in_target_apps,
        in_ad_budget,
    )


def _render_existing_course_add_inputs(
    master_df: pd.DataFrame,
    form_rev: int,
) -> tuple[dict[str, object], str, str]:
    """既存講座の次回募集回追加フォームを描画し、(record, mode_key, kp) を返す。"""
    course_rows = (
        master_df.sort_values(by=["course_id", "recruitment_end"], ascending=[True, False])
        .drop_duplicates(subset=["course_id"], keep="first")
        .reset_index(drop=True)
    )
    course_ids = course_rows["course_id"].astype(str).tolist()
    course_labels = {
        str(r.course_id): f"{r.course_name}（{r.course_id} / {r.landing_page}）"
        for r in course_rows.itertuples(index=False)
    }
    chosen_cid = st.selectbox(
        "対象講座を選択（講座ID・講座名・LPパスを自動で引き継ぎます）",
        options=course_ids,
        format_func=lambda cid: course_labels.get(cid, cid),
        key="master_add_existing_course_select",
    )
    suggestion = suggest_next_term_defaults(master_df, chosen_cid)
    assert suggestion is not None

    st.info(
        f"前回募集回 **{suggestion.source_term_id}** の設定をもとに、募集回ID・期間・目標値の初期候補を入力済みです。"
        "必要に応じて調整してください。"
    )
    kp = f"add_ex_{chosen_cid}_{form_rev}"

    c1, c2, c3 = st.columns(3)
    with c1:
        st.text_input("講座ID（自動引き継ぎ）", value=suggestion.course_id, disabled=True, key=f"{kp}_course_id")
    with c2:
        st.text_input("講座名（自動引き継ぎ）", value=suggestion.course_name, disabled=True, key=f"{kp}_course_name")
    with c3:
        st.text_input("LPパス（自動引き継ぎ）", value=suggestion.landing_page, disabled=True, key=f"{kp}_landing_page")

    c4, c5 = st.columns(2)
    with c4:
        in_term_id = st.text_input(
            "新しい募集回ID",
            value=suggestion.suggested_term_id,
            help="広告・申込 CSV の term_id と完全一致させてください（例: A-2027S）。",
            key=f"{kp}_term_id",
        )
    with c5:
        in_term_name = st.text_input(
            "募集回名称",
            value=suggestion.suggested_term_name,
            help="例: 2027 Spring",
            key=f"{kp}_term_name",
        )

    rec_s, rec_e, c_s, t_apps, ad_b = _render_add_dates_and_targets(
        kp=kp,
        default_rec_start=suggestion.suggested_recruitment_start,
        default_rec_end=suggestion.suggested_recruitment_end,
        default_course_start=suggestion.suggested_course_start,
        default_target_apps=suggestion.suggested_target_applications,
        default_ad_budget=suggestion.suggested_ad_budget_jpy,
    )
    record: dict[str, object] = {
        "course_id": suggestion.course_id,
        "course_name": suggestion.course_name,
        "landing_page": suggestion.landing_page,
        "term_id": in_term_id,
        "term_name": in_term_name,
        "recruitment_start": rec_s,
        "recruitment_end": rec_e,
        "course_start": c_s,
        "target_applications": t_apps,
        "ad_budget_jpy": ad_b,
    }
    return record, "existing_course", kp


def _render_new_course_add_inputs(
    master_df: pd.DataFrame,
    reference_date: str | None,
    form_rev: int,
) -> tuple[dict[str, object], str, str]:
    """新しい講座の初回登録フォームを描画し、(record, mode_key, kp) を返す。"""
    suggested_cid = suggest_next_course_id(master_df)
    base_dt = _to_date(reference_date) if reference_date else date.today()
    default_start = base_dt + timedelta(days=1)
    default_end = default_start + timedelta(days=60)
    default_course_start = default_end + timedelta(days=20)
    kp = f"add_new_{form_rev}"

    c1, c2, c3 = st.columns(3)
    with c1:
        in_course_id = st.text_input(
            "新しい講座ID",
            value=suggested_cid,
            help="例: C006（既存講座と重複しない ID）",
            key=f"{kp}_course_id",
        )
    with c2:
        in_course_name = st.text_input("講座名", value="", placeholder="例: 講座F", key=f"{kp}_course_name")
    with c3:
        in_landing_page = st.text_input(
            "LPパス",
            value="",
            placeholder="例: /course-f/",
            help="前後スラッシュ付きパス形式。GA4 の landingPage と一致させてください。",
            key=f"{kp}_landing_page",
        )

    c4, c5 = st.columns(2)
    with c4:
        in_term_id = st.text_input(
            "募集回ID",
            value="",
            placeholder="例: F-2027S",
            help="広告・申込 CSV の term_id と完全一致させてください。",
            key=f"{kp}_term_id",
        )
    with c5:
        in_term_name = st.text_input("募集回名称", value="", placeholder="例: 2027 Spring", key=f"{kp}_term_name")

    rec_s, rec_e, c_s, t_apps, ad_b = _render_add_dates_and_targets(
        kp=kp,
        default_rec_start=default_start,
        default_rec_end=default_end,
        default_course_start=default_course_start,
        default_target_apps=5000,
        default_ad_budget=3000000,
    )
    record: dict[str, object] = {
        "course_id": in_course_id,
        "course_name": in_course_name,
        "landing_page": in_landing_page,
        "term_id": in_term_id,
        "term_name": in_term_name,
        "recruitment_start": rec_s,
        "recruitment_end": rec_e,
        "course_start": c_s,
        "target_applications": t_apps,
        "ad_budget_jpy": ad_b,
    }
    return record, "new_course", kp


def _render_add_panel(
    db_path: Path,
    master_df: pd.DataFrame,
    reference_date: str | None,
    form_rev: int,
) -> None:
    """新規講座・新規募集回の登録パネルを描画する。"""
    has_existing_courses = not master_df.empty
    if has_existing_courses:
        add_submode = st.radio(
            "登録パターンを選択",
            options=[ADD_SUBMODE_EXISTING, ADD_SUBMODE_NEW],
            horizontal=True,
            key="master_add_submode_radio",
        )
    else:
        add_submode = ADD_SUBMODE_NEW
        st.caption("現在はマスタが空のため、最初の講座を新規登録します。")

    if add_submode == ADD_SUBMODE_EXISTING and has_existing_courses:
        record, mode_key, kp = _render_existing_course_add_inputs(master_df, form_rev)
    else:
        record, mode_key, kp = _render_new_course_add_inputs(master_df, reference_date, form_rev)

    outcome = validate_new_term_input(record, master_df, mode=mode_key)
    st.divider()
    if outcome.errors:
        for err in outcome.errors:
            st.error(f"❌ {err}")
    elif outcome.normalized_record is not None:
        nr = outcome.normalized_record
        st.success(
            f"✅ 登録可能：**{nr['course_name']} / {nr['term_name']}（{nr['term_id']}）** ｜ "
            f"LP: `{nr['landing_page']}` ｜ 期間: `{nr['recruitment_start']} 〜 {nr['recruitment_end']}` ｜ "
            f"目標: **{int(nr['target_applications']):,} 件** ｜ 予算: **¥{int(nr['ad_budget_jpy']):,}**"
        )

    if st.button(
        "✅ この内容で登録する",
        type="primary",
        disabled=not outcome.is_valid,
        key=f"{kp}_create_btn",
    ):
        res = create_course_term(record, mode=mode_key, db_path=db_path)
        if res.success:
            clear_data_cache()
            st.session_state["master_form_rev"] = form_rev + 1
            st.session_state["pending_master_edit_term"] = res.term_id
            st.session_state["pending_master_mode"] = MODE_EDIT
            st.session_state["master_last_feedback"] = {
                "level": "success",
                "message": res.message,
                "term_id": res.term_id,
            }
            st.rerun(scope="app")
        else:
            for err in res.errors:
                st.error(err)
