"""講座マスタの単一トランザクション CRUD（登録・更新・削除）と履歴記録。"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from src.analytics.constants import DATASET_MASTER_EDIT
from src.db.repository import (
    delete_course_master_in_conn,
    get_reference_date_in_conn,
    get_term_actual_data_summary_in_conn,
    insert_course_master_in_conn,
    load_course_master_in_conn,
    update_course_master_in_conn,
)
from src.db.schema import DEFAULT_DB_PATH, get_write_transaction, init_db
from src.ingestion.master_service.models import (
    MasterOperationResult,
    MasterValidationOutcome,
    compute_record_diffs,
)
from src.ingestion.master_service.overview import build_master_overview
from src.ingestion.master_service.validation import (
    validate_edit_term_input,
    validate_new_term_input,
)


def create_course_term(
    record: dict[str, object],
    mode: Literal["existing_course", "new_course"] = "existing_course",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> MasterOperationResult:
    """新規募集回を単一トランザクション内で検証・DB 登録・import_logs 記録する。"""
    import src.ingestion.master_service as ms_pkg

    init_db(db_path)
    tid = str(record.get("term_id", "")).strip()

    with get_write_transaction(db_path) as conn:
        master_df = load_course_master_in_conn(conn)
        outcome = validate_new_term_input(record, master_df, mode=mode)
        if not outcome.is_valid or outcome.normalized_record is None:
            return MasterOperationResult(
                success=False,
                action="create",
                term_id=tid,
                message="入力内容にエラーがあるため登録できませんでした。",
                errors=outcome.errors,
            )

        norm = outcome.normalized_record
        insert_course_master_in_conn(conn, norm)

        detail_lines = [
            f"講座: {norm['course_name']} ({norm['course_id']} / {norm['landing_page']})",
            f"募集期間: {norm['recruitment_start']} 〜 {norm['recruitment_end']}（開講: {norm['course_start']}）",
            f"目標申込数: {int(norm['target_applications']):,} 件 / 広告予算: ¥{int(norm['ad_budget_jpy']):,}",
        ]
        ms_pkg.insert_import_log_in_conn(
            conn=conn,
            dataset_type=DATASET_MASTER_EDIT,
            file_name=f"[新規追加] {norm['term_id']}（{norm['course_name']} / {norm['term_name']}）",
            rows_processed=1,
            status="success",
            warnings=detail_lines,
            warning_count=0,
        )

    return MasterOperationResult(
        success=True,
        action="create",
        term_id=str(norm["term_id"]),
        message=f"募集回 {norm['term_id']}（{norm['course_name']} / {norm['term_name']}）を登録しました。",
    )


def _check_update_preconditions(
    term_id: str,
    outcome: MasterValidationOutcome,
    warning_acknowledged: bool,
    expected_warnings: list[str] | None,
) -> MasterOperationResult | None:
    """更新実行前の検証エラー・差分なし・未確認警告をチェックし、中断すべき結果を返す。"""
    if not outcome.is_valid or outcome.normalized_record is None:
        return MasterOperationResult(
            success=False,
            action="update",
            term_id=term_id,
            message="入力内容にエラーがあるため保存できませんでした。",
            errors=outcome.errors,
            warnings=outcome.warnings,
            diffs=outcome.diffs,
        )
    if not outcome.diffs:
        return MasterOperationResult(
            success=False,
            action="update",
            term_id=term_id,
            message="変更された項目がありません。",
            errors=["変更された項目がありません。"],
        )
    if outcome.requires_warning_ack:
        unseen_warnings = (
            [w for w in outcome.warnings if w not in set(expected_warnings)]
            if expected_warnings is not None
            else []
        )
        if not warning_acknowledged or unseen_warnings:
            err_msg = (
                "最新のデータ状態で新たな影響警告が検出されました。警告内容を確認して再度チェックを入れてから保存してください。"
                if unseen_warnings
                else "影響警告の確認チェックが未選択です。"
            )
            return MasterOperationResult(
                success=False,
                action="update",
                term_id=term_id,
                message=err_msg,
                errors=[err_msg],
                warnings=outcome.warnings,
                diffs=outcome.diffs,
                conflict=bool(unseen_warnings),
            )
    return None


def _check_optimistic_lock(
    term_id: str,
    original_row: dict[str, object],
    expected_original: dict[str, object] | None,
) -> MasterOperationResult | None:
    """フォーム表示時から他操作／CSV 取込で値が変わっていたら競合エラーを返す。"""
    if expected_original is None:
        return None
    stale_diffs = compute_record_diffs(expected_original, original_row)
    if not stale_diffs:
        return None
    changed_labels = "・".join(d.field_label for d in stale_diffs)
    err_msg = (
        f"他の操作または CSV 取り込みにより、この募集回の内容が先に更新されています"
        f"（変更済み項目: {changed_labels}）。最新の内容を確認してから再度保存してください。"
    )
    return MasterOperationResult(
        success=False,
        action="update",
        term_id=term_id,
        message=err_msg,
        errors=[err_msg],
        conflict=True,
    )


def _format_update_audit_lines(
    norm: dict[str, object],
    outcome: MasterValidationOutcome,
    synced_others: int,
) -> tuple[list[str], str]:
    """編集履歴の差分行とユーザー向け完了メッセージを組み立てる。"""
    diff_lines = [
        f"{d.field_label}: {d.before_display} → {d.after_display}" for d in outcome.diffs
    ]
    if synced_others > 0:
        diff_lines.append(
            f"同一講座（{norm['course_id']}）の他 {synced_others} 募集回の講座名も同期更新"
        )
    msg = f"募集回 {norm['term_id']} の変更（{len(outcome.diffs)} 項目）を保存しました。"
    if synced_others > 0:
        msg += f"（同一講座の他 {synced_others} 回にも講座名を反映）"
    return diff_lines, msg


def update_course_term(
    term_id: str,
    updated_record: dict[str, object],
    unlock_completed: bool = False,
    warning_acknowledged: bool = False,
    expected_original: dict[str, object] | None = None,
    expected_warnings: list[str] | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> MasterOperationResult:
    """既存募集回を単一トランザクション内で楽観ロック照合・再検証・更新・履歴記録する。"""
    import src.ingestion.master_service as ms_pkg

    init_db(db_path)

    with get_write_transaction(db_path) as conn:
        master_df = load_course_master_in_conn(conn)
        target_rows = master_df[master_df["term_id"] == term_id]
        if target_rows.empty:
            return MasterOperationResult(
                success=False,
                action="update",
                term_id=term_id,
                message=f"対象の募集回 '{term_id}' が見つかりません（他操作により削除された可能性があります）。",
                errors=[f"対象の募集回 '{term_id}' が見つかりません。"],
                conflict=True,
            )

        original_row = target_rows.iloc[0].to_dict()
        lock_conflict = _check_optimistic_lock(term_id, original_row, expected_original)
        if lock_conflict is not None:
            return lock_conflict

        actuals = get_term_actual_data_summary_in_conn(conn)
        ref_date = get_reference_date_in_conn(conn)
        _, status_map = build_master_overview(master_df, actuals, ref_date)
        status_info = status_map[term_id]

        outcome = validate_edit_term_input(
            original_row=original_row,
            updated_record=updated_record,
            existing_master_df=master_df,
            status_info=status_info,
            unlock_completed=unlock_completed,
        )
        blocked = _check_update_preconditions(
            term_id=term_id,
            outcome=outcome,
            warning_acknowledged=warning_acknowledged,
            expected_warnings=expected_warnings,
        )
        if blocked is not None:
            return blocked

        norm = outcome.normalized_record
        assert norm is not None
        name_changed = str(norm["course_name"]) != str(original_row["course_name"])
        updated, synced_others = update_course_master_in_conn(
            conn, norm, sync_course_name=name_changed
        )
        if not updated:
            return MasterOperationResult(
                success=False,
                action="update",
                term_id=term_id,
                message=f"募集回 '{term_id}' の更新対象が見つかりませんでした。",
                errors=[f"募集回 '{term_id}' の更新対象が見つかりませんでした。"],
                conflict=True,
            )

        diff_lines, msg = _format_update_audit_lines(norm, outcome, synced_others)
        ms_pkg.insert_import_log_in_conn(
            conn=conn,
            dataset_type=DATASET_MASTER_EDIT,
            file_name=f"[編集] {norm['term_id']}（{norm['course_name']} / {norm['term_name']}）",
            rows_processed=1 + synced_others,
            status="warning" if outcome.warnings else "success",
            warnings=diff_lines,
            warning_count=len(outcome.warnings),
        )

    return MasterOperationResult(
        success=True,
        action="update",
        term_id=term_id,
        message=msg,
        warnings=outcome.warnings,
        diffs=outcome.diffs,
        synced_other_terms=synced_others,
    )


def delete_course_term(
    term_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> MasterOperationResult:
    """単一トランザクション内で削除保護条件を再確認し、安全な場合のみ削除＋履歴記録する。"""
    import src.ingestion.master_service as ms_pkg

    init_db(db_path)

    with get_write_transaction(db_path) as conn:
        master_df = load_course_master_in_conn(conn)
        target_rows = master_df[master_df["term_id"] == term_id]
        if target_rows.empty:
            return MasterOperationResult(
                success=False,
                action="delete",
                term_id=term_id,
                message=f"対象の募集回 '{term_id}' が見つかりません。",
                errors=[f"対象の募集回 '{term_id}' が見つかりません。"],
            )

        actuals = get_term_actual_data_summary_in_conn(conn)
        ref_date = get_reference_date_in_conn(conn)
        _, status_map = build_master_overview(master_df, actuals, ref_date)
        status_info = status_map[term_id]

        if not status_info.can_delete:
            return MasterOperationResult(
                success=False,
                action="delete",
                term_id=term_id,
                message=status_info.delete_block_reason,
                errors=[status_info.delete_block_reason],
            )

        row = target_rows.iloc[0]
        deleted = delete_course_master_in_conn(conn, term_id)
        if not deleted:
            return MasterOperationResult(
                success=False,
                action="delete",
                term_id=term_id,
                message=f"募集回 '{term_id}' の削除に失敗しました。",
                errors=[f"募集回 '{term_id}' の削除に失敗しました。"],
            )

        detail_lines = [
            f"削除対象: {row['course_name']} ({row['course_id']} / {row['landing_page']})",
            f"募集期間: {row['recruitment_start']} 〜 {row['recruitment_end']}",
        ]
        ms_pkg.insert_import_log_in_conn(
            conn=conn,
            dataset_type=DATASET_MASTER_EDIT,
            file_name=f"[削除] {row['term_id']}（{row['course_name']} / {row['term_name']}）",
            rows_processed=1,
            status="success",
            warnings=detail_lines,
            warning_count=0,
        )

    return MasterOperationResult(
        success=True,
        action="delete",
        term_id=term_id,
        message=f"募集回 {row['term_id']}（{row['course_name']} / {row['term_name']}）を削除しました。",
    )
