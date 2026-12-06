"""講座・目標マスタ管理（R-2）の定数・データモデル・差分整形ヘルパー。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import re
from typing import Literal

from src.analytics.constants import DATASET_COURSE_MASTER
from src.ingestion.validators import REQUIRED_COLUMNS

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
