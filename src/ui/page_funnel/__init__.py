"""画面 3：キーイベント別ファネル分析（R-1）パッケージ。

既存呼び出し元との後方互換のため、公開関数およびレイヤー描画関数を本パッケージ直下から再エクスポートする。
"""

from __future__ import annotations

from src.ui.page_funnel.layer1 import _render_layer1_overall_funnel
from src.ui.page_funnel.layer2 import (
    _format_bench_diff_cell,
    _render_layer2_channel_structure_fragment,
)
from src.ui.page_funnel.layer3 import _render_layer3_dual_timeseries_fragment
from src.ui.page_funnel.page import PAGE_ID_FUNNEL, render_page_funnel

__all__ = [
    "PAGE_ID_FUNNEL",
    "render_page_funnel",
]
