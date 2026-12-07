"""画面 R-2（講座・目標管理）の編集保存・差分プレビュー・削除実行アクション。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.ingestion.master_service import (
    FieldDiff,
    TermStatusInfo,
    delete_course_term,
    update_course_term,
)
from src.ui.components import clear_data_cache, clear_shared_term_state


def _render_edit_diff_preview(
    diffs: list[FieldDiff],
    sync_course_name_count: int,
    course_id: object,
) -> None:
    """保存前の Before→After 変更差分テーブルおよび講座名同期案内を描画する。"""
    st.markdown("**変更内容の確認（保存前プレビュー）**")
    diff_df = pd.DataFrame(
        [
            {
                "変更項目": d.field_label,
                "変更前": d.before_display,
                "変更後": d.after_display,
            }
            for d in diffs
        ]
    )
    st.dataframe(diff_df, width="stretch", hide_index=True)

    if sync_course_name_count > 0:
        st.info(
            f"ℹ️ 講座名を変更するため、同じ講座（{course_id}）の他 "
            f"**{sync_course_name_count} 件** の募集回にも新しい講座名が自動反映されます。"
        )


def _execute_edit_save(
    db_path: Path,
    selected_tid: str,
    orig_row: dict[str, object],
    updated_record: dict[str, object],
    unlock_completed: bool,
    warning_ack: bool,
    expected_original: dict[str, object],
    expected_warnings: list[str],
    snapshot_key: str,
    form_rev: int,
) -> None:
    """更新を DB へ保存し、キャッシュ・共有状態・楽観ロック競合フィードバックを反映する。"""
    res = update_course_term(
        term_id=selected_tid,
        updated_record=updated_record,
        unlock_completed=unlock_completed,
        warning_acknowledged=warning_ack,
        expected_original=expected_original,
        expected_warnings=expected_warnings,
        db_path=db_path,
    )
    if res.success:
        clear_data_cache()
        # 期間・LP・講座の変更時のみ対象募集回のフィルタ状態をクリアし、目標値や名称のみの変更時は保持する
        filter_affecting_fields = {"course_id", "landing_page", "recruitment_start", "recruitment_end"}
        if any(str(orig_row[f]) != str(updated_record[f]) for f in filter_affecting_fields):
            clear_shared_term_state(selected_tid)
        st.session_state.pop(snapshot_key, None)
        st.session_state["master_form_rev"] = form_rev + 1
        st.session_state["master_last_feedback"] = {
            "level": "success",
            "message": res.message,
            "term_id": selected_tid,
        }
        st.rerun(scope="app")
    else:
        if res.conflict:
            clear_data_cache()
            st.session_state.pop(snapshot_key, None)
            st.session_state["master_form_rev"] = form_rev + 1
            st.session_state["master_last_feedback"] = {
                "level": "warning",
                "message": res.message,
                "term_id": selected_tid,
            }
            st.rerun(scope="app")
        for err in res.errors:
            st.error(err)


def _render_delete_expander(
    db_path: Path,
    selected_tid: str,
    orig_row: dict[str, object],
    status_info: TermStatusInfo,
    kp: str,
    form_rev: int,
) -> None:
    """募集回削除（誤登録取り消し用）の折りたたみパネルを描画する。"""
    with st.expander("🗑️ この募集回を削除する（誤登録の取り消し用）", expanded=False):
        if not status_info.can_delete:
            st.info(f"🔒 {status_info.delete_block_reason}")
        else:
            st.warning(
                f"募集回 **{selected_tid}（{orig_row['course_name']} / {orig_row['term_name']}）** をマスタから削除します。"
                "この操作は元に戻せません。"
            )
            if status_info.has_ga4_in_period:
                st.caption(
                    f"※ 対象 LP の募集期間内に GA4 流入データ（{status_info.ga4_days} 日分）が存在します。"
                    "マスタを削除しても GA4 データ自体は消えませんが、募集回としての集計対象から外れます。"
                )
            confirm_del = st.checkbox(
                f"「{selected_tid}」を削除することを確認しました",
                value=False,
                key=f"{kp}_confirm_delete",
            )
            if st.button(
                "🗑️ 削除を実行する",
                disabled=not confirm_del,
                key=f"{kp}_delete_btn",
            ):
                del_res = delete_course_term(selected_tid, db_path=db_path)
                if del_res.success:
                    clear_data_cache()
                    clear_shared_term_state(selected_tid)
                    st.session_state["master_form_rev"] = form_rev + 1
                    st.session_state["pending_master_edit_term"] = "__RESET__"
                    st.session_state["master_last_feedback"] = {
                        "level": "success",
                        "message": del_res.message,
                        "term_id": None,
                    }
                    st.rerun(scope="app")
                else:
                    for err in del_res.errors:
                        st.error(err)
