"""講座・目標マスタ管理（R-2）のビジネスロジック層。

UI 非依存の純粋関数として、状態・ロック判定、CSV 取込と同一基準の検証、
Before/After 差分生成、影響警告、次期サジェスト、安全な CRUD＋履歴記録、
最新マスタ CSV 出力、および CSV 再取込時の上書き差分検知を担う。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
import io
from pathlib import Path
import re
from typing import Literal

import pandas as pd

from src.analytics.constants import DATASET_COURSE_MASTER, DATASET_MASTER_EDIT
from src.db.repository import (
    delete_course_master_in_conn,
    get_reference_date_in_conn,
    get_term_actual_data_summary_in_conn,
    insert_course_master_in_conn,
    insert_import_log_in_conn,
    load_course_master_in_conn,
    update_course_master_in_conn,
)
from src.db.schema import DEFAULT_DB_PATH, get_write_transaction, init_db
from src.ingestion.validators import (
    REQUIRED_COLUMNS,
    _check_null_cells,
    validate_course_master_frame,
    validate_course_master_record,
)

LIFECYCLE_ACTIVE = "募集中"
LIFECYCLE_UPCOMING = "募集前"
LIFECYCLE_COMPLETED = "終了"

LIFECYCLE_SORT_ORDER: dict[str, int] = {
    LIFECYCLE_ACTIVE: 0,
    LIFECYCLE_UPCOMING: 1,
    LIFECYCLE_COMPLETED: 2,
}

MASTER_FIELD_ORDER: tuple[str, ...] = REQUIRED_COLUMNS[DATASET_COURSE_MASTER]

FIELD_LABELS: dict[str, str] = {
    "course_id": "講座ID",
    "course_name": "講座名",
    "landing_page": "LPパス",
    "term_id": "募集回ID",
    "term_name": "募集回名称",
    "recruitment_start": "募集開始日",
    "recruitment_end": "募集終了日",
    "course_start": "開講日",
    "target_applications": "目標申込数",
    "ad_budget_jpy": "広告予算",
}

RE_LP_VALID = re.compile(r"^/[A-Za-z0-9._~/%-]+/$")
RE_COURSE_ID_NUM = re.compile(r"^C(\d+)$", re.IGNORECASE)
RE_TERM_SEASON = re.compile(r"^(.+)-(\d{4})([SA])$")
RE_TERM_YEAR = re.compile(r"^(.+)-(\d{4})$")


@dataclass(frozen=True)
class TermStatusInfo:
    """1 募集回の状態・実績紐づき・編集／削除保護情報。"""

    term_id: str
    lifecycle_status: str
    apps_days: int
    ads_days: int
    ga4_days: int
    total_applications: int
    min_actual_date: str | None
    max_actual_date: str | None
    has_apps_or_ads: bool
    has_ga4_in_period: bool
    has_any_actual_data: bool
    is_completed: bool
    lock_course_and_lp: bool
    can_delete: bool
    delete_block_reason: str


@dataclass(frozen=True)
class FieldDiff:
    """編集前後の単一項目差分。"""

    field_key: str
    field_label: str
    before_display: str
    after_display: str


@dataclass
class MasterValidationOutcome:
    """新規登録／編集に対する検証・差分・影響警告の結果。"""

    is_valid: bool
    normalized_record: dict[str, object] | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    diffs: list[FieldDiff] = field(default_factory=list)
    sync_course_name_count: int = 0
    requires_warning_ack: bool = False


@dataclass(frozen=True)
class MasterOperationResult:
    """登録・更新・削除の実行結果。"""

    success: bool
    action: Literal["create", "update", "delete"]
    term_id: str
    message: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    diffs: list[FieldDiff] = field(default_factory=list)
    synced_other_terms: int = 0
    conflict: bool = False


@dataclass(frozen=True)
class NextTermSuggestion:
    """既存講座の次回募集回追加時の初期値サジェスト。"""

    course_id: str
    course_name: str
    landing_page: str
    suggested_term_id: str
    suggested_term_name: str
    suggested_recruitment_start: date
    suggested_recruitment_end: date
    suggested_course_start: date
    suggested_target_applications: int
    suggested_ad_budget_jpy: int
    source_term_id: str


@dataclass(frozen=True)
class CsvOverwriteDiff:
    """CSV 再取込時に現在 DB のマスタ値を上書き変更する募集回の差分。"""

    term_id: str
    course_name: str
    changed_fields: list[FieldDiff]


def format_field_value(field_key: str, value: object) -> str:
    """差分・ログ表示向けに項目値を整形する。"""
    if field_key == "target_applications":
        return f"{int(value):,} 件"
    if field_key == "ad_budget_jpy":
        return f"¥{int(value):,}"
    return str(value)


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


def build_master_overview(
    master_df: pd.DataFrame,
    actuals_summary: dict[str, dict[str, object]],
    reference_date: str | None,
) -> tuple[pd.DataFrame, dict[str, TermStatusInfo]]:
    """一覧表示用 DataFrame（募集中→募集前→終了の優先順）と各回の状態・ロック情報を構築する。"""
    if master_df.empty:
        return master_df.copy(), {}

    status_map: dict[str, TermStatusInfo] = {}
    records: list[dict[str, object]] = []

    for r in master_df.itertuples(index=False):
        tid = str(r.term_id)
        rec_start = str(r.recruitment_start)
        rec_end = str(r.recruitment_end)
        act = actuals_summary.get(tid, {})

        apps_days = int(act.get("apps_days", 0) or 0)
        ads_days = int(act.get("ads_days", 0) or 0)
        ga4_days = int(act.get("ga4_days", 0) or 0)
        total_apps = int(act.get("total_applications", 0) or 0)
        raw_apps_rows = int(act.get("raw_apps_rows", 0) or 0)
        raw_ads_rows = int(act.get("raw_ads_rows", 0) or 0)

        actual_mins = [
            str(d) for d in (act.get("apps_min_date"), act.get("ads_min_date")) if d
        ]
        actual_maxs = [
            str(d) for d in (act.get("apps_max_date"), act.get("ads_max_date")) if d
        ]
        min_actual = min(actual_mins) if actual_mins else None
        max_actual = max(actual_maxs) if actual_maxs else None

        has_apps_or_ads = (
            (apps_days > 0)
            or (ads_days > 0)
            or (raw_apps_rows > 0)
            or (raw_ads_rows > 0)
        )
        has_ga4_in_period = ga4_days > 0
        has_any_actual_data = has_apps_or_ads or has_ga4_in_period

        if reference_date is None:
            lifecycle = LIFECYCLE_UPCOMING
        elif rec_end <= reference_date:
            lifecycle = LIFECYCLE_COMPLETED
        elif rec_start > reference_date:
            lifecycle = LIFECYCLE_UPCOMING
        else:
            lifecycle = LIFECYCLE_ACTIVE

        is_completed = lifecycle == LIFECYCLE_COMPLETED
        lock_course_and_lp = has_any_actual_data or is_completed

        if is_completed:
            can_delete = False
            delete_block_reason = "終了済みの募集回は、過去比較・基準カーブ保護のため削除できません。"
        elif has_apps_or_ads:
            can_delete = False
            if apps_days == 0 and ads_days == 0 and (raw_apps_rows > 0 or raw_ads_rows > 0):
                delete_block_reason = (
                    f"この募集回ID（{tid}）に紐づく申込・広告実績行（申込 {raw_apps_rows} 行 / 広告 {raw_ads_rows} 行）が"
                    "残存しているため削除できません。"
                )
            else:
                delete_block_reason = (
                    f"申込実績（{apps_days} 日分）または広告実績（{ads_days} 日分）が紐づいているため削除できません。"
                )
        else:
            can_delete = True
            delete_block_reason = ""

        info = TermStatusInfo(
            term_id=tid,
            lifecycle_status=lifecycle,
            apps_days=apps_days,
            ads_days=ads_days,
            ga4_days=ga4_days,
            total_applications=total_apps,
            min_actual_date=min_actual,
            max_actual_date=max_actual,
            has_apps_or_ads=has_apps_or_ads,
            has_ga4_in_period=has_ga4_in_period,
            has_any_actual_data=has_any_actual_data,
            is_completed=is_completed,
            lock_course_and_lp=lock_course_and_lp,
            can_delete=can_delete,
            delete_block_reason=delete_block_reason,
        )
        status_map[tid] = info

        if has_apps_or_ads:
            actual_label = f"実績あり（申込{apps_days}日 / 広告{ads_days}日）"
        elif has_ga4_in_period:
            actual_label = f"GA4のみ（{ga4_days}日）"
        else:
            actual_label = "未登録"

        records.append(
            {
                "term_id": tid,
                "course_id": str(r.course_id),
                "course_name": str(r.course_name),
                "landing_page": str(r.landing_page),
                "term_name": str(r.term_name),
                "recruitment_start": rec_start,
                "recruitment_end": rec_end,
                "course_start": str(r.course_start),
                "target_applications": int(r.target_applications),
                "ad_budget_jpy": int(r.ad_budget_jpy),
                "lifecycle_status": lifecycle,
                "_sort_priority": LIFECYCLE_SORT_ORDER[lifecycle],
                "actual_data_label": actual_label,
                "has_any_actual_data": has_any_actual_data,
            }
        )

    overview_df = pd.DataFrame(records)
    overview_df = overview_df.sort_values(
        by=["_sort_priority", "recruitment_start", "term_id"],
        ascending=[True, False, True],
    ).reset_index(drop=True)
    return overview_df, status_map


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


def compute_record_diffs(
    before_row: dict[str, object],
    after_row: dict[str, object],
) -> list[FieldDiff]:
    """2 つの course_master レコード間の変更項目一覧を返す。"""
    diffs: list[FieldDiff] = []
    for key in MASTER_FIELD_ORDER:
        b_raw = before_row.get(key)
        a_raw = after_row.get(key)
        if key in ("target_applications", "ad_budget_jpy"):
            changed = int(b_raw) != int(a_raw)
        else:
            changed = str(b_raw).strip() != str(a_raw).strip()
        if changed:
            diffs.append(
                FieldDiff(
                    field_key=key,
                    field_label=FIELD_LABELS[key],
                    before_display=format_field_value(key, b_raw),
                    after_display=format_field_value(key, a_raw),
                )
            )
    return diffs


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
                errors.append(
                    f"選択された講座ID '{cid}' がマスタに見つかりません。"
                )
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
        else:  # new_course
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

        # 画面入力では同一 LP の期間重複をエラーとして確実にブロック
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


def validate_edit_term_input(
    original_row: dict[str, object],
    updated_record: dict[str, object],
    existing_master_df: pd.DataFrame,
    status_info: TermStatusInfo,
    unlock_completed: bool = False,
) -> MasterValidationOutcome:
    """既存募集回の編集入力を検証し、差分・同期件数・影響警告を算出する。"""
    errors: list[str] = []
    warnings: list[str] = []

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
    errors.extend(base_errors)

    raw_lp = str(updated_record.get("landing_page", "") or "").strip()
    # LP 形式検証は LP を変更しようとした場合のみ必須（CSV 由来の既存 LP を持つ回の目標編集を阻害しない）
    if raw_lp != orig_lp:
        _, lp_errors = normalize_and_validate_lp_path(raw_lp)
        for e in lp_errors:
            if e not in errors:
                errors.append(e)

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

    if status_info.lock_course_and_lp:
        if new_cid != orig_cid:
            errors.append(
                f"実績データが存在する、または終了済みの募集回のため、講座ID（{orig_cid}）は変更できません。"
            )
        if new_lp != orig_lp:
            errors.append(
                f"実績データ（GA4/申込/広告）が存在する、または終了済みの募集回のため、LP パス（{orig_lp}）は変更できません。"
            )
    else:
        # 実績なし回であっても 1 講座 = 1 LP と他講座への誤付け替え防止を守る
        other_rows = existing_master_df[existing_master_df["term_id"] != orig_tid]
        if not other_rows.empty:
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

    # 同一 LP の募集期間重複チェックは LP または募集期間を変更する場合のみエラーとしてブロック
    # （CSV 取り込み時に警告付きで登録された既存重複回の目標・予算編集を阻害しない）
    if (new_lp != orig_lp) or (new_start != orig_start) or (new_end != orig_end):
        errors.extend(
            _find_lp_period_overlaps(
                landing_page=new_lp,
                rec_start=new_start,
                rec_end=new_end,
                existing_master_df=existing_master_df,
                exclude_term_id=orig_tid,
            )
        )

    diffs = compute_record_diffs(original_row, normalized)
    if errors:
        return MasterValidationOutcome(
            is_valid=False,
            normalized_record=normalized,
            errors=errors,
            diffs=diffs,
        )

    # 同一 course_id の他募集回の講座名同期件数
    sync_count = 0
    if new_cname != orig_cname and not existing_master_df.empty:
        same_course_others = existing_master_df[
            (existing_master_df["course_id"] == new_cid)
            & (existing_master_df["term_id"] != orig_tid)
            & (existing_master_df["course_name"] != new_cname)
        ]
        sync_count = int(len(same_course_others))

    period_changed = (new_start != orig_start) or (new_end != orig_end)
    target_changed = int(normalized["target_applications"]) != int(
        original_row["target_applications"]
    )
    requires_ack = False

    # 実績はみ出し警告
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
            requires_ack = True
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

    # 終了済み回の変更影響警告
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

    return MasterValidationOutcome(
        is_valid=True,
        normalized_record=normalized,
        errors=[],
        warnings=warnings,
        diffs=diffs,
        sync_course_name_count=sync_count,
        requires_warning_ack=requires_ack,
    )


def suggest_next_course_id(master_df: pd.DataFrame) -> str:
    """新規講座登録向けに次の講座ID候補（例: C006）を提案する。"""
    if master_df.empty:
        return "C001"
    max_num = 0
    for cid in master_df["course_id"].astype(str):
        m = RE_COURSE_ID_NUM.match(cid.strip())
        if m:
            max_num = max(max_num, int(m.group(1)))
    return f"C{max_num + 1:03d}"


def _propose_next_term_id_and_name(
    latest_term_id: str,
    latest_term_name: str,
    existing_term_ids: set[str],
) -> tuple[str, str]:
    """直近の term_id / term_name から次期候補を生成し、既存重複を避ける。"""
    m_season = RE_TERM_SEASON.match(latest_term_id.strip())
    m_year = RE_TERM_YEAR.match(latest_term_id.strip())

    if m_season:
        prefix, year_s, season = m_season.group(1), int(m_season.group(2)), m_season.group(3)
        for _ in range(10):
            if season == "S":
                season = "A"
                cand_name = f"{year_s} Autumn"
            else:
                year_s += 1
                season = "S"
                cand_name = f"{year_s} Spring"
            cand_id = f"{prefix}-{year_s}{season}"
            if cand_id not in existing_term_ids:
                return cand_id, cand_name
    elif m_year:
        prefix, year_s = m_year.group(1), int(m_year.group(2))
        for _ in range(10):
            year_s += 1
            cand_id = f"{prefix}-{year_s}"
            cand_name = str(year_s)
            if cand_id not in existing_term_ids:
                return cand_id, cand_name

    seq = 2
    while True:
        cand_id = f"{latest_term_id}-R{seq}"
        if cand_id not in existing_term_ids:
            return cand_id, f"{latest_term_name} (次期{seq})"
        seq += 1


def suggest_next_term_defaults(
    master_df: pd.DataFrame,
    course_id: str,
) -> NextTermSuggestion | None:
    """既存講座の直近募集回から、次回募集回の初期値候補を安全に生成する。"""
    if master_df.empty:
        return None
    sub = master_df[master_df["course_id"] == course_id]
    if sub.empty:
        return None

    ordered = sub.sort_values(
        by=["recruitment_end", "term_id"], ascending=[False, False]
    ).reset_index(drop=True)
    latest = ordered.iloc[0]

    existing_ids = set(master_df["term_id"].astype(str))
    sug_tid, sug_tname = _propose_next_term_id_and_name(
        str(latest["term_id"]),
        str(latest["term_name"]),
        existing_ids,
    )

    latest_start = datetime.strptime(str(latest["recruitment_start"]), "%Y-%m-%d").date()
    latest_end = datetime.strptime(str(latest["recruitment_end"]), "%Y-%m-%d").date()
    latest_course_start = datetime.strptime(str(latest["course_start"]), "%Y-%m-%d").date()

    rec_span_days = max((latest_end - latest_start).days, 30)
    course_gap_days = max((latest_course_start - latest_end).days, 7)

    # 同一 LP の最大終了日以降に配置して初期状態での期間重複を避ける
    same_lp = master_df[master_df["landing_page"] == str(latest["landing_page"])]
    max_lp_end = max(
        datetime.strptime(str(d), "%Y-%m-%d").date()
        for d in same_lp["recruitment_end"].tolist()
    )
    # 翌月 1 日（または最大終了日+15日以降）をすっきりした開始日候補にする
    base_next = max_lp_end + timedelta(days=15)
    next_month_year = base_next.year + (1 if base_next.month == 12 else 0)
    next_month = 1 if base_next.month == 12 else base_next.month + 1
    sug_start = date(next_month_year, next_month, 1)
    if sug_start <= max_lp_end:
        sug_start = max_lp_end + timedelta(days=1)
    sug_end = sug_start + timedelta(days=rec_span_days)
    sug_course_start = sug_end + timedelta(days=course_gap_days)

    return NextTermSuggestion(
        course_id=str(latest["course_id"]),
        course_name=str(latest["course_name"]),
        landing_page=str(latest["landing_page"]),
        suggested_term_id=sug_tid,
        suggested_term_name=sug_tname,
        suggested_recruitment_start=sug_start,
        suggested_recruitment_end=sug_end,
        suggested_course_start=sug_course_start,
        suggested_target_applications=int(latest["target_applications"]),
        suggested_ad_budget_jpy=int(latest["ad_budget_jpy"]),
        source_term_id=str(latest["term_id"]),
    )


def create_course_term(
    record: dict[str, object],
    mode: Literal["existing_course", "new_course"] = "existing_course",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> MasterOperationResult:
    """新規募集回を単一トランザクション内で検証・DB 登録・import_logs 記録する。"""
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
        insert_import_log_in_conn(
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

        # 楽観ロック：フォーム表示時から他セッション／CSV 取込で値が変わっていたら先勝ち上書きを防ぐ
        if expected_original is not None:
            stale_diffs = compute_record_diffs(expected_original, original_row)
            if stale_diffs:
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

        norm = outcome.normalized_record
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

        diff_lines = [
            f"{d.field_label}: {d.before_display} → {d.after_display}" for d in outcome.diffs
        ]
        if synced_others > 0:
            diff_lines.append(
                f"同一講座（{norm['course_id']}）の他 {synced_others} 募集回の講座名も同期更新"
            )

        insert_import_log_in_conn(
            conn=conn,
            dataset_type=DATASET_MASTER_EDIT,
            file_name=f"[編集] {norm['term_id']}（{norm['course_name']} / {norm['term_name']}）",
            rows_processed=1 + synced_others,
            status="warning" if outcome.warnings else "success",
            warnings=diff_lines,
            warning_count=len(outcome.warnings),
        )

    msg = f"募集回 {norm['term_id']} の変更（{len(outcome.diffs)} 項目）を保存しました。"
    if synced_others > 0:
        msg += f"（同一講座の他 {synced_others} 回にも講座名を反映）"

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
        insert_import_log_in_conn(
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


def export_course_master_csv_bytes(master_df: pd.DataFrame) -> bytes:
    """現在の course_master を M-1 でそのまま再取込可能な UTF-8（BOM なし・LF）CSV バイト列で返す。"""
    cols = list(MASTER_FIELD_ORDER)
    if master_df.empty:
        export_df = pd.DataFrame(columns=cols)
    else:
        export_df = master_df[cols].sort_values(
            by=["course_id", "recruitment_start", "term_id"],
            ascending=[True, True, True],
        )
    buf = io.StringIO()
    export_df.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue().encode("utf-8")


def detect_master_csv_overwrite_diffs(
    raw_csv_df: pd.DataFrame,
    current_master_df: pd.DataFrame,
) -> list[CsvOverwriteDiff]:
    """course_master CSV を取り込む前に、DB 内の既存レコードと値が異なる募集回（上書き変更）を検知する。"""
    if raw_csv_df.empty or current_master_df.empty:
        return []
    req_cols = REQUIRED_COLUMNS[DATASET_COURSE_MASTER]
    if not set(req_cols).issubset(set(raw_csv_df.columns)):
        return []
    if _check_null_cells(raw_csv_df, req_cols):
        return []

    norm_df, errors, _ = validate_course_master_frame(raw_csv_df)
    if errors or norm_df.empty:
        return []

    current_by_tid = {
        str(r["term_id"]): r for r in current_master_df.to_dict(orient="records")
    }
    overwrite_diffs: list[CsvOverwriteDiff] = []
    for row in norm_df.to_dict(orient="records"):
        tid = str(row["term_id"])
        if tid not in current_by_tid:
            continue
        diffs = compute_record_diffs(current_by_tid[tid], row)
        if diffs:
            overwrite_diffs.append(
                CsvOverwriteDiff(
                    term_id=tid,
                    course_name=str(current_by_tid[tid]["course_name"]),
                    changed_fields=diffs,
                )
            )
    return overwrite_diffs
