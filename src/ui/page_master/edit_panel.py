"""画面 R-2（講座・目標管理）の既存募集回編集パネル。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.ingestion.master_service import (
    TermStatusInfo,
    validate_edit_term_input,
)
from src.ui.page_master.edit_actions import (
    _execute_edit_save,
    _render_delete_expander,
    _render_edit_diff_preview,
)
from src.ui.page_master.helpers import (
    _LIFECYCLE_BADGE,
    _build_warning_ack_signature,
    _format_budget_hint,
    _format_date_input,
    _to_date,
)


def _render_edit_lock_header(
    selected_tid: str,
    orig_row: dict[str, object],
    status_info: TermStatusInfo,
    form_rev: int,
) -> tuple[bool, bool, bool]:
    """選択回の状態サマリーと終了ロック・キー項目ロック状態を描画して返す。"""
    badge = _LIFECYCLE_BADGE.get(status_info.lifecycle_status, status_info.lifecycle_status)
    actual_txt = (
        f"申込 {status_info.apps_days} 日分（計 {status_info.total_applications:,} 件） / "
        f"広告 {status_info.ads_days} 日分 / 期間内 GA4 {status_info.ga4_days} 日分"
    )
    st.caption(
        f"対象: **{orig_row['course_name']}**（`{selected_tid}` / `{orig_row['landing_page']}`） ｜ "
        f"状態: **{badge}** ｜ 紐づくデータ: {actual_txt}"
    )

    unlock_completed = False
    is_locked_all = False
    if status_info.is_completed:
        st.warning(
            "この募集回は **募集終了済み** です。目標申込数や募集期間を変更すると、"
            "他講座の進捗判定に使う基準カーブ S(p) や前回募集比較（R-3）の結果に影響します。"
        )
        unlock_completed = st.checkbox(
            "終了済みの募集回を編集する（他講座の判定・比較へ影響する可能性を理解してロック解除）",
            value=False,
            key=f"unlock_completed_{selected_tid}_{form_rev}",
        )
        is_locked_all = not unlock_completed

    lock_key_fields = is_locked_all or status_info.lock_course_and_lp
    if not is_locked_all and status_info.lock_course_and_lp:
        st.caption(
            "🔒 実績データ（申込・広告・GA4）との紐づけを保護するため、`募集回ID`・`講座ID`・`LPパス` は固定されています。"
        )
    return unlock_completed, is_locked_all, lock_key_fields


def _render_edit_text_inputs(
    orig_row: dict[str, object],
    kp: str,
    is_locked_all: bool,
    lock_key_fields: bool,
) -> dict[str, object]:
    """編集フォームのテキスト入力欄（ID・LP・講座名・募集回名称）を描画して返す。"""
    c1, c2, c3 = st.columns(3)
    with c1:
        st.text_input(
            "募集回ID",
            value=str(orig_row["term_id"]),
            disabled=True,
            help="主キーのため変更できません。",
            key=f"{kp}_term_id",
        )
    with c2:
        new_course_id = st.text_input(
            "講座ID",
            value=str(orig_row["course_id"]),
            disabled=lock_key_fields,
            help="実績データがある回または終了済み回では変更できません。",
            key=f"{kp}_course_id",
        )
    with c3:
        new_landing_page = st.text_input(
            "LPパス",
            value=str(orig_row["landing_page"]),
            disabled=lock_key_fields,
            help="例: /course-a/（GA4 の landingPage と一致させてください）",
            key=f"{kp}_landing_page",
        )

    c4, c5 = st.columns(2)
    with c4:
        new_course_name = st.text_input(
            "講座名",
            value=str(orig_row["course_name"]),
            disabled=is_locked_all,
            help="講座名を変更すると、同じ講座IDのすべての募集回へ自動的に同期されます。",
            key=f"{kp}_course_name",
        )
    with c5:
        new_term_name = st.text_input(
            "募集回名称",
            value=str(orig_row["term_name"]),
            disabled=is_locked_all,
            help="例: 2026 Autumn",
            key=f"{kp}_term_name",
        )

    return {
        "term_id": str(orig_row["term_id"]),
        "course_id": new_course_id,
        "course_name": new_course_name,
        "landing_page": new_landing_page,
        "term_name": new_term_name,
    }


def _render_edit_date_and_number_inputs(
    orig_row: dict[str, object],
    kp: str,
    is_locked_all: bool,
) -> dict[str, object]:
    """編集フォームの日付（募集期間・開講日）と数値（目標申込数・広告予算）入力欄を描画する。"""
    d1, d2, d3 = st.columns(3)
    with d1:
        new_rec_start = st.date_input(
            "募集開始日",
            value=_to_date(str(orig_row["recruitment_start"])),
            disabled=is_locked_all,
            key=f"{kp}_rec_start",
        )
    with d2:
        new_rec_end = st.date_input(
            "募集終了日（当日含む）",
            value=_to_date(str(orig_row["recruitment_end"])),
            disabled=is_locked_all,
            key=f"{kp}_rec_end",
        )
    with d3:
        new_course_start = st.date_input(
            "開講日",
            value=_to_date(str(orig_row["course_start"])),
            disabled=is_locked_all,
            key=f"{kp}_course_start",
        )

    n1, n2 = st.columns(2)
    with n1:
        new_target_apps = int(
            st.number_input(
                "目標申込数（件）",
                min_value=1,
                step=100,
                value=int(orig_row["target_applications"]),  # type: ignore[arg-type]
                disabled=is_locked_all,
                key=f"{kp}_target_apps",
            )
        )
        st.caption(f"入力中: **{new_target_apps:,} 件**")
    with n2:
        new_ad_budget = int(
            st.number_input(
                "広告予算（円）",
                min_value=0,
                step=100000,
                value=int(orig_row["ad_budget_jpy"]),  # type: ignore[arg-type]
                disabled=is_locked_all,
                key=f"{kp}_ad_budget",
            )
        )
        st.caption(_format_budget_hint(new_target_apps, new_ad_budget))

    return {
        "recruitment_start": _format_date_input(new_rec_start),
        "recruitment_end": _format_date_input(new_rec_end),
        "course_start": _format_date_input(new_course_start),
        "target_applications": new_target_apps,
        "ad_budget_jpy": new_ad_budget,
    }


def _render_edit_validation_and_save(
    db_path: Path,
    master_df: pd.DataFrame,
    selected_tid: str,
    orig_row: dict[str, object],
    updated_record: dict[str, object],
    status_info: TermStatusInfo,
    unlock_completed: bool,
    expected_original: dict[str, object],
    snapshot_key: str,
    kp: str,
    form_rev: int,
) -> None:
    """リアルタイム検証・Before→After 差分プレビュー・警告確認・保存ボタンを描画する。"""
    outcome = validate_edit_term_input(
        original_row=orig_row,
        updated_record=updated_record,
        existing_master_df=master_df,
        status_info=status_info,
        unlock_completed=unlock_completed,
    )

    st.divider()
    if outcome.errors:
        for err in outcome.errors:
            st.error(f"❌ {err}")
    elif not outcome.diffs:
        st.caption("変更したい項目を編集すると、ここに変更前後の差分が表示されます。")
    else:
        _render_edit_diff_preview(outcome.diffs, outcome.sync_course_name_count, orig_row["course_id"])

    warning_ack = True
    if outcome.warnings:
        for w in outcome.warnings:
            st.warning(f"⚠️ {w}")
        if outcome.requires_warning_ack:
            ack_sig = _build_warning_ack_signature(outcome.diffs, outcome.warnings)
            warning_ack = st.checkbox(
                "上記の警告・影響範囲を確認したうえで保存する",
                value=False,
                key=f"{kp}_warn_ack_{ack_sig}",
            )

    can_save = (
        outcome.is_valid
        and bool(outcome.diffs)
        and (not outcome.requires_warning_ack or warning_ack)
    )
    if st.button(
        "💾 変更を保存する",
        type="primary",
        disabled=not can_save,
        key=f"{kp}_save_btn",
    ):
        _execute_edit_save(
            db_path=db_path,
            selected_tid=selected_tid,
            orig_row=orig_row,
            updated_record=updated_record,
            unlock_completed=unlock_completed,
            warning_ack=warning_ack,
            expected_original=expected_original,
            expected_warnings=outcome.warnings,
            snapshot_key=snapshot_key,
            form_rev=form_rev,
        )


def _render_edit_panel(
    db_path: Path,
    master_df: pd.DataFrame,
    overview_df: pd.DataFrame,
    status_map: dict[str, TermStatusInfo],
    form_rev: int,
) -> None:
    """既存募集回の編集・削除パネルを描画する。"""
    if overview_df.empty:
        st.info("まだ講座・募集回が登録されていません。「➕ 新しい講座・募集回を追加」から登録してください。")
        return

    term_options = overview_df["term_id"].astype(str).tolist()
    label_map = {
        str(r.term_id): (
            f"{_LIFECYCLE_BADGE.get(str(r.lifecycle_status), str(r.lifecycle_status))} "
            f"{r.course_name} / {r.term_name}（{r.term_id}）"
        )
        for r in overview_df.itertuples(index=False)
    }

    if (
        "master_edit_term_select" not in st.session_state
        or st.session_state["master_edit_term_select"] not in term_options
    ):
        st.session_state["master_edit_term_select"] = term_options[0]

    selected_tid = st.selectbox(
        "編集する募集回を選択（上の一覧テーブルの行クリックでも切り替えられます）",
        options=term_options,
        format_func=lambda tid: label_map.get(tid, tid),
        key="master_edit_term_select",
    )

    orig_row = master_df[master_df["term_id"] == selected_tid].iloc[0].to_dict()
    status_info = status_map[selected_tid]

    # フォーム表示時点の行スナップショットを保持（別セッション・CSV 取込による先行変更の検知用）
    snapshot_key = f"_edit_snapshot_{selected_tid}_{form_rev}"
    if snapshot_key not in st.session_state:
        st.session_state[snapshot_key] = dict(orig_row)
    expected_original: dict[str, object] = st.session_state[snapshot_key]

    unlock_completed, is_locked_all, lock_key_fields = _render_edit_lock_header(
        selected_tid, orig_row, status_info, form_rev
    )
    kp = f"edit_{selected_tid}_{form_rev}"
    updated_record = {
        **_render_edit_text_inputs(orig_row, kp, is_locked_all, lock_key_fields),
        **_render_edit_date_and_number_inputs(orig_row, kp, is_locked_all),
    }

    if not is_locked_all:
        _render_edit_validation_and_save(
            db_path=db_path,
            master_df=master_df,
            selected_tid=selected_tid,
            orig_row=orig_row,
            updated_record=updated_record,
            status_info=status_info,
            unlock_completed=unlock_completed,
            expected_original=expected_original,
            snapshot_key=snapshot_key,
            kp=kp,
            form_rev=form_rev,
        )

    _render_delete_expander(db_path, selected_tid, orig_row, status_info, kp, form_rev)
