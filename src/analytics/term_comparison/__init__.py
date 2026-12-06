"""前回の募集回との比較（R-3）集計・経過揃え・変化点・他講座参考カーブパッケージ。

既存呼び出し元との後方互換のため、公開シンボルおよび共有ヘルパーを本パッケージ直下から再エクスポートする。
"""

from __future__ import annotations

from src.analytics.term_comparison.alignment import (
    _build_aligned_by_day,
    _build_aligned_by_ratio,
    _dedup_sorted_ratios,
    _interp_metric_on_ratios,
    find_largest_diff_drop_window,
)
from src.analytics.term_comparison.comparison import build_term_comparison
from src.analytics.term_comparison.conclusion import _evaluate_previous_term_conclusion
from src.analytics.term_comparison.cross_course import build_cross_course_reference
from src.analytics.term_comparison.elapsed_series import build_term_elapsed_series
from src.analytics.term_comparison.models import (
    ComparisonSnapshotPair,
    CrossCourseReferenceResult,
    LargestSwingFact,
    PointSnapshot,
    TermComparisonResult,
    TermElapsedSeries,
    _to_date,
    list_previous_terms,
    pick_default_comparison_term_id,
)
from src.analytics.term_comparison.snapshots import (
    _compute_point_snapshot,
    _pair_snapshots,
)

__all__ = [
    "ComparisonSnapshotPair",
    "CrossCourseReferenceResult",
    "LargestSwingFact",
    "PointSnapshot",
    "TermComparisonResult",
    "TermElapsedSeries",
    "build_cross_course_reference",
    "build_term_comparison",
    "build_term_elapsed_series",
    "find_largest_diff_drop_window",
    "list_previous_terms",
    "pick_default_comparison_term_id",
]
