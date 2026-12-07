"""画面 2：流入チャネル別時系列ダッシュボード（M-2）パッケージ。

既存呼び出し元・テストとの後方互換のため、公開関数および共有ヘルパーを本パッケージ直下から再エクスポートする。
"""

from __future__ import annotations

from src.ui.components import (
    compute_safe_out_of_period_bounds as _compute_safe_out_of_period_bounds,
    granularity_suffix as _granularity_suffix,
    has_isolated_valid_point as _has_isolated_valid_point,
    parse_date_range_selection as _parse_date_range_selection,
    str_to_date as _str_to_date,
)
from src.ui.page_dashboard.helpers import (
    PAGE_ID_DASHBOARD,
    _add_missing_date_markers,
    _format_cpa_cell,
    _split_contiguous_valid_segments,
)
from src.ui.page_dashboard.highlights import _render_change_highlights
from src.ui.page_dashboard.page import render_page_dashboard
from src.ui.page_dashboard.section_a import _render_weekly_measurement_expander
from src.ui.page_dashboard.section_b import (
    _render_channel_daily_expander_fragment,
    _render_section_b,
)
from src.ui.page_dashboard.section_b_charts import (
    _render_section_b_cvr_fragment,
    _render_section_b_sessions_fragment,
)
from src.ui.page_dashboard.section_c import _render_section_c_fragment

__all__ = [
    "PAGE_ID_DASHBOARD",
    "render_page_dashboard",
]
