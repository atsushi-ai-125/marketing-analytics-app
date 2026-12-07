"""新規募集回登録・既存募集回編集の入力検証・期間重複チェック・影響警告算出。"""

from __future__ import annotations

from typing import Literal

import pandas as pd

from src.ingestion.master_service.models import (
    FieldDiff,
    MasterValidationOutcome,
    RE_LP_VALID,
    TermStatusInfo,
    compute_record_diffs,
)
from src.ingestion.validators import validate_course_master_record


def normalize_and_validate_lp_path(raw_lp: str) -> tuple[str, list[str]]:
    """LP パスの形式を検証する（前後スラッシュ付きパス形式 `/course-x/` を必須とする）。"""
    lp = str(raw_lp).strip()
    if not lp:
        return "", ["LP パスを入力してください（例: /course-f/）。"]

    errors: list[str] = []
    lower = lp.lower()
    if lower.startswith("http://") or lower.startswith("https://"):
        errors.append(
            "LP パスはドメインを含めないパス形式で入力してください（例: /course-f/）。"
        )
    if any(ch.isspace() for ch in lp) or "　" in lp:
        errors.append("LP パスに空白は含められません。")
    if "?" in lp or "#" in lp:
        errors.append("LP パスにクエリパラメータ（?）やハッシュ（#）は含められません。")
    if "//" in lp:
        errors.append("LP パスに連続するスラッシュ（//）は含められません。")

    if not errors:
        if not lp.startswith("/") or not lp.endswith("/") or len(lp) < 3:
            suggestion = "/" + lp.strip("/") + "/" if lp.strip("/") else "/course-f/"
            errors.append(
                f"LP パスは先頭と末尾にスラッシュ（/）を付けて入力してください（例: {suggestion}）。"
            )
        elif not RE_LP_VALID.match(lp):
            errors.append(
                "LP パスは半角英数字・ハイフン・アンダースコア・スラッシュで入力してください（例: /course-f/）。"
            )

    return lp, errors


def _find_lp_period_overlaps(
    landing_page: str,
    rec_start: str,
    rec_end: str,
    existing_master_df: pd.DataFrame,
    exclude_term_id: str | None = None,
) -> list[str]:
    """同一 LP で募集期間が重複する既存募集回のエラーメッセージ一覧を返す。"""
    if existing_master_df.empty:
        return []
    same_lp = existing_master_df[existing_master_df["landing_page"] == landing_page]
    if exclude_term_id is not None:
        same_lp = same_lp[same_lp["term_id"] != exclude_term_id]
    errors: list[str] = []
    for other in same_lp.itertuples(index=False):
        o_start = str(other.recruitment_start)
        o_end = str(other.recruitment_end)
        if rec_start <= o_end and rec_end >= o_start:
            errors.append(
                f"同一 LP ({landing_page}) の既存募集回 {other.term_id} "
                f"（{o_start}〜{o_end}）と募集期間が重複しているため保存できません。"
            )
    return errors


def validate_new_term_input(
    record: dict[str, object],
    existing_master_df: pd.DataFrame,
    mode: Literal["existing_course", "new_course"] = "existing_course",
) -> MasterValidationOutcome:
    """新規募集回（既存講座の次回追加／新規講座の初回登録）の入力を検証する。"""
    normalized, base_errors = validate_course_master_record(record)
    errors = list(base_errors)

    raw_lp = str(record.get("landing_page", "") or "")
    _, lp_errors = normalize_and_validate_lp_path(raw_lp)
    for e in lp_errors:
        if e not in errors:
            errors.append(e)

    if errors or normalized is None:
        return MasterValidationOutcome(is_valid=False, errors=errors)

    tid = str(normalized["term_id"])
    cid = str(normalized["course_id"])
    cname = str(normalized["course_name"])
    lp = str(normalized["landing_page"])
    rec_start = str(normalized["recruitment_start"])
    rec_end = str(normalized["recruitment_end"])

    if not existing_master_df.empty:
        existing_terms = set(existing_master_df["term_id"].astype(str))
        if tid in existing_terms:
            errors.append(
                f"募集回ID '{tid}' はすでに登録されています。別の募集回IDを指定してください。"
            )

        same_course = existing_master_df[existing_master_df["course_id"] == cid]
        same_lp_other_course = existing_master_df[
            (existing_master_df["landing_page"] == lp)
            & (existing_master_df["course_id"] != cid)
        ]

        if mode == "existing_course":
            if same_course.empty:
                errors.append(f"選択された講座ID '{cid}' がマスタに見つかりません。")
            else:
                expected_lp = str(same_course.iloc[0]["landing_page"])
                expected_name = str(same_course.iloc[0]["course_name"])
                if lp != expected_lp:
                    errors.append(
                        f"既存講座 '{cid}' の LP パスは '{expected_lp}' で統一する必要があります。"
                    )
                if cname != expected_name:
                    errors.append(
                        f"既存講座 '{cid}' の講座名は '{expected_name}' と一致させてください（名称変更は編集画面から全回一括で行えます）。"
                    )
        else:
            if not same_course.empty:
                errors.append(
                    f"講座ID '{cid}' はすでに登録済みです（{same_course.iloc[0]['course_name']}）。"
                    "既存講座の次の募集回を追加する場合は「既存講座の次回を追加」を選んでください。"
                )
            if not same_lp_other_course.empty:
                used_by = same_lp_other_course.iloc[0]
                errors.append(
                    f"LP パス '{lp}' はすでに別講座（{used_by['course_name']} / {used_by['course_id']}）で使用されています。"
                )

        errors.extend(
            _find_lp_period_overlaps(
                landing_page=lp,
                rec_start=rec_start,
                rec_end=rec_end,
                existing_master_df=existing_master_df,
                exclude_term_id=None,
            )
        )

    if errors:
        return MasterValidationOutcome(is_valid=False, normalized_record=normalized, errors=errors)

    return MasterValidationOutcome(
        is_valid=True,
        normalized_record=normalized,
        errors=[],
        warnings=[],
        diffs=[],
    )


def _validate_edit_course_and_lp_rules(
    orig_tid: str,
    orig_cid: str,
    orig_lp: str,
    new_cid: str,
    new_lp: str,
    existing_master_df: pd.DataFrame,
    status_info: TermStatusInfo,
) -> list[str]:
    """編集時の講座ID・LPパス保護および 1 講座 = 1 LP 整合性を検証する。"""
    errors: list[str] = []
    if status_info.lock_course_and_lp:
        if new_cid != orig_cid:
            errors.append(
                f"実績データが存在する、または終了済みの募集回のため、講座ID（{orig_cid}）は変更できません。"
            )
        if new_lp != orig_lp:
            errors.append(
                f"実績データ（GA4/申込/広告）が存在する、または終了済みの募集回のため、LP パス（{orig_lp}）は変更できません。"
            )
        return errors

    other_rows = existing_master_df[existing_master_df["term_id"] != orig_tid]
    if other_rows.empty:
        return errors

    if new_cid != orig_cid:
        existing_target_cid = other_rows[other_rows["course_id"] == new_cid]
        if not existing_target_cid.empty:
            used_course = existing_target_cid.iloc[0]
            errors.append(
                f"講座ID '{new_cid}' はすでに別講座（{used_course['course_name']}）で使用されているため付け替えできません。"
            )
        orig_cid_others = other_rows[other_rows["course_id"] == orig_cid]
        if not orig_cid_others.empty:
            errors.append(
                f"元の講座ID '{orig_cid}' には他の募集回が存在するため、この回だけ講座IDを変更できません。"
            )
    same_new_cid = other_rows[other_rows["course_id"] == new_cid]
    if not same_new_cid.empty and new_lp != orig_lp:
        expected_lp = str(same_new_cid.iloc[0]["landing_page"])
        if new_lp != expected_lp:
            errors.append(
                f"同一講座ID（{new_cid}）の他募集回は LP パス '{expected_lp}' を使用しているため、LP パスだけ個別に変更できません。"
            )
    if new_lp != orig_lp or new_cid != orig_cid:
        same_lp_other_cid = other_rows[
            (other_rows["landing_page"] == new_lp)
            & (other_rows["course_id"] != new_cid)
        ]
        if not same_lp_other_cid.empty:
            used = same_lp_other_cid.iloc[0]
            errors.append(
                f"LP パス '{new_lp}' はすでに別講座（{used['course_name']} / {used['course_id']}）で使用されています。"
            )
    return errors


def _collect_edit_impact_warnings(
    status_info: TermStatusInfo,
    diffs: list[FieldDiff],
    period_changed: bool,
    target_changed: bool,
    new_start: str,
    new_end: str,
) -> tuple[list[str], bool]:
    """編集に伴う実績はみ出し警告・終了済み回変更警告と確認必須フラグを返す。"""
    warnings: list[str] = []
    requires_ack = False

    if period_changed and status_info.has_apps_or_ads:
        out_of_range_parts: list[str] = []
        if status_info.min_actual_date and status_info.min_actual_date < new_start:
            out_of_range_parts.append(f"最古実績日 {status_info.min_actual_date} < 新開始日 {new_start}")
        if status_info.max_actual_date and status_info.max_actual_date > new_end:
            out_of_range_parts.append(f"最新実績日 {status_info.max_actual_date} > 新終了日 {new_end}")
        if out_of_range_parts:
            warnings.append(
                "募集期間の変更により、既存の申込・広告実績の一部が期間外になり集計対象から外れます"
                f"（{' / '.join(out_of_range_parts)}）。"
            )
        else:
            warnings.append(
                "実績データが存在する募集回の募集期間を変更します。GA4 流入データおよび日次進捗の集計対象期間が変動します。"
            )
        requires_ack = True
    elif period_changed and status_info.has_ga4_in_period:
        warnings.append(
            "期間内に GA4 流入データが存在するため、募集期間の変更により集計対象期間が変動します。"
        )
        requires_ack = True

    if status_info.is_completed and diffs:
        if period_changed or target_changed:
            warnings.append(
                "終了済みの募集回の募集期間または目標申込数を変更すると、他講座の進捗判定に使う基準カーブ S(p) や前回募集比較（R-3）の結果に影響します。"
            )
        else:
            warnings.append(
                "終了済みの募集回の登録内容を変更します。過去実績レポートの表示内容が更新されます。"
            )
        requires_ack = True

    return warnings, requires_ack


def _count_course_name_sync_targets(
    existing_master_df: pd.DataFrame,
    orig_tid: str,
    new_cid: str,
    orig_cname: str,
    new_cname: str,
) -> int:
    """講座名変更時に同期更新対象となる同一講座の他募集回件数を返す。"""
    if new_cname == orig_cname or existing_master_df.empty:
        return 0
    same_course_others = existing_master_df[
        (existing_master_df["course_id"] == new_cid)
        & (existing_master_df["term_id"] != orig_tid)
        & (existing_master_df["course_name"] != new_cname)
    ]
    return int(len(same_course_others))


def validate_edit_term_input(
    original_row: dict[str, object],
    updated_record: dict[str, object],
    existing_master_df: pd.DataFrame,
    status_info: TermStatusInfo,
    unlock_completed: bool = False,
) -> MasterValidationOutcome:
    """既存募集回の編集入力を検証し、差分・同期件数・影響警告を算出する。"""
    orig_tid = str(original_row["term_id"])
    orig_cid = str(original_row["course_id"])
    orig_cname = str(original_row["course_name"])
    orig_lp = str(original_row["landing_page"])
    orig_start = str(original_row["recruitment_start"])
    orig_end = str(original_row["recruitment_end"])

    if status_info.is_completed and not unlock_completed:
        return MasterValidationOutcome(
            is_valid=False,
            errors=[
                "終了済みの募集回は初期状態でロックされています。編集するにはロック解除チェックを ON にしてください。"
            ],
        )

    normalized, base_errors = validate_course_master_record(updated_record)
    errors = list(base_errors)
    raw_lp = str(updated_record.get("landing_page", "") or "").strip()
    if raw_lp != orig_lp:
        _, lp_errors = normalize_and_validate_lp_path(raw_lp)
        errors.extend(e for e in lp_errors if e not in errors)

    if errors or normalized is None:
        return MasterValidationOutcome(is_valid=False, errors=errors)

    new_tid = str(normalized["term_id"])
    new_cid = str(normalized["course_id"])
    new_cname = str(normalized["course_name"])
    new_lp = str(normalized["landing_page"])
    new_start = str(normalized["recruitment_start"])
    new_end = str(normalized["recruitment_end"])

    if new_tid != orig_tid:
        errors.append(f"募集回ID（{orig_tid}）は主キーのため変更できません。")

    errors.extend(
        _validate_edit_course_and_lp_rules(
            orig_tid, orig_cid, orig_lp, new_cid, new_lp, existing_master_df, status_info
        )
    )
    if (new_lp != orig_lp) or (new_start != orig_start) or (new_end != orig_end):
        errors.extend(
            _find_lp_period_overlaps(new_lp, new_start, new_end, existing_master_df, orig_tid)
        )

    diffs = compute_record_diffs(original_row, normalized)
    if errors:
        return MasterValidationOutcome(
            is_valid=False, normalized_record=normalized, errors=errors, diffs=diffs
        )

    sync_count = _count_course_name_sync_targets(
        existing_master_df, orig_tid, new_cid, orig_cname, new_cname
    )
    period_changed = (new_start != orig_start) or (new_end != orig_end)
    target_changed = int(normalized["target_applications"]) != int(original_row["target_applications"])
    warnings, requires_ack = _collect_edit_impact_warnings(
        status_info, diffs, period_changed, target_changed, new_start, new_end
    )

    return MasterValidationOutcome(
        is_valid=True,
        normalized_record=normalized,
        errors=[],
        warnings=warnings,
        diffs=diffs,
        sync_course_name_count=sync_count,
        requires_warning_ack=requires_ack,
    )
