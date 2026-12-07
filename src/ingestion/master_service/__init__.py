"""講座・目標マスタ管理（R-2）ビジネスロジックパッケージ。

既存呼び出し元・テストとの後方互換のため、公開シンボルおよび共有ヘルパーを本パッケージ直下から再エクスポートする。
"""

from __future__ import annotations

from src.db.repository import insert_import_log_in_conn
from src.ingestion.master_service.models import (
    FIELD_LABELS,
    LIFECYCLE_ACTIVE,
    LIFECYCLE_COMPLETED,
    LIFECYCLE_SORT_ORDER,
    LIFECYCLE_UPCOMING,
    MASTER_FIELD_ORDER,
    RE_COURSE_ID_NUM,
    RE_LP_VALID,
    RE_TERM_SEASON,
    RE_TERM_YEAR,
    CsvOverwriteDiff,
    FieldDiff,
    MasterOperationResult,
    MasterValidationOutcome,
    NextTermSuggestion,
    TermStatusInfo,
    compute_record_diffs,
    format_field_value,
)
from src.ingestion.master_service.operations import (
    create_course_term,
    delete_course_term,
    update_course_term,
)
from src.ingestion.master_service.overview import build_master_overview
from src.ingestion.master_service.suggestions_csv import (
    _propose_next_term_id_and_name,
    detect_master_csv_overwrite_diffs,
    export_course_master_csv_bytes,
    suggest_next_course_id,
    suggest_next_term_defaults,
)
from src.ingestion.master_service.validation import (
    _find_lp_period_overlaps,
    normalize_and_validate_lp_path,
    validate_edit_term_input,
    validate_new_term_input,
)

__all__ = [
    "CsvOverwriteDiff",
    "FIELD_LABELS",
    "FieldDiff",
    "LIFECYCLE_ACTIVE",
    "LIFECYCLE_COMPLETED",
    "LIFECYCLE_SORT_ORDER",
    "LIFECYCLE_UPCOMING",
    "MASTER_FIELD_ORDER",
    "MasterOperationResult",
    "MasterValidationOutcome",
    "NextTermSuggestion",
    "RE_COURSE_ID_NUM",
    "RE_LP_VALID",
    "RE_TERM_SEASON",
    "RE_TERM_YEAR",
    "TermStatusInfo",
    "build_master_overview",
    "compute_record_diffs",
    "create_course_term",
    "delete_course_term",
    "detect_master_csv_overwrite_diffs",
    "export_course_master_csv_bytes",
    "format_field_value",
    "insert_import_log_in_conn",
    "normalize_and_validate_lp_path",
    "suggest_next_course_id",
    "suggest_next_term_defaults",
    "update_course_term",
    "validate_edit_term_input",
    "validate_new_term_input",
]
