"""画面 4：前回の募集回との比較（R-3）パッケージ。

既存呼び出し元との後方互換のため、公開関数およびセクション描画・フォーマット関数を本パッケージ直下から再エクスポートする。
"""

from __future__ import annotations

from src.ui.page_comparison.cross_course_view import _render_cross_course_reference_view
from src.ui.page_comparison.helpers import (
    _build_factor_comparison_table,
    _fmt_missing_suffix,
    _fmt_signed_jpy,
    _fmt_signed_pct,
)
from src.ui.page_comparison.page import PAGE_ID_COMPARISON, render_page_comparison
from src.ui.page_comparison.section1_scorecard import _render_section1_scorecard
from src.ui.page_comparison.section2_trajectory import _render_section2_trajectory_fragment
from src.ui.page_comparison.section3_factors import _render_section3_factor_breakdown

__all__ = [
    "PAGE_ID_COMPARISON",
    "render_page_comparison",
]
