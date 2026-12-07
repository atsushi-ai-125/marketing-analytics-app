"""キーイベント別ファネル分析（R-1）集計・ベンチマーク・量の視点パッケージ。

既存呼び出し元との後方互換のため、公開シンボルおよび共有ヘルパーを本パッケージ直下から再エクスポートする。
"""

from __future__ import annotations

from src.analytics.funnel.benchmark import build_funnel_benchmark
from src.analytics.funnel.channel_table import (
    _classify_benchmark_diff,
    build_channel_funnel_table,
)
from src.analytics.funnel.models import (
    FunnelBenchmarkResult,
    FunnelTimeseriesBundle,
    FunnelVolumeContext,
    WorstRollingWindowFact,
    find_completed_terms,
    find_previous_term,
)
from src.analytics.funnel.timeseries import (
    _compute_rolling_7d_sum,
    build_funnel_timeseries_bundle,
)
from src.analytics.funnel.volume import compute_funnel_volume_context
from src.analytics.funnel.worst_window import find_lowest_completion_7d_window

__all__ = [
    "FunnelBenchmarkResult",
    "FunnelTimeseriesBundle",
    "FunnelVolumeContext",
    "WorstRollingWindowFact",
    "build_channel_funnel_table",
    "build_funnel_benchmark",
    "build_funnel_timeseries_bundle",
    "compute_funnel_volume_context",
    "find_completed_terms",
    "find_lowest_completion_7d_window",
    "find_previous_term",
]
