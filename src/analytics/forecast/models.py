"""O-3（着地予測・フォーキャスト）のデータモデル・定数定義。"""

from __future__ import annotations

from dataclasses import dataclass

# モデル識別子
MODEL_M0A = "M0a"
MODEL_M0B = "M0b"
MODEL_M1 = "M1"
MODEL_M2 = "M2"
MODEL_M3 = "M3"
MODEL_M0A_FALLBACK = "M0a_fallback"

BACKTEST_MODELS: tuple[str, ...] = (
    MODEL_M0A,
    MODEL_M0B,
    MODEL_M1,
    MODEL_M2,
    MODEL_M3,
)
CURVE_MODELS: tuple[str, ...] = (MODEL_M1, MODEL_M2, MODEL_M3)

# 募集状態・申込取得状態
TERM_STATE_BEFORE = "募集前"
TERM_STATE_ACTIVE = "募集中"
TERM_STATE_ENDED = "終了"

APPS_STATE_COMPLETE = "complete"
APPS_STATE_MISSING = "missing_data"
APPS_STATE_NO_DATA = "no_data"
APPS_STATE_NOT_APPLICABLE = "not_applicable"

# 予測ステータス（ガード順）
FORECAST_STATUS_OK = "ok"
FORECAST_STATUS_NOT_STARTED = "not_started"
FORECAST_STATUS_COMPLETED = "completed"
FORECAST_STATUS_NO_DATA = "no_data"
FORECAST_STATUS_MISSING_DATA = "missing_data"
FORECAST_STATUS_INSUFFICIENT_HISTORY = "insufficient_history"
FORECAST_STATUS_ZERO_ACTUAL = "zero_actual"
FORECAST_STATUS_INSUFFICIENT_CURVE_SHARE = "insufficient_curve_share"

# O-3 到達見込みステータス（M-3 の「順調」「要注意」とは名称・定義を分離）
OUTLOOK_ON_TARGET = "目標達成見込み"
OUTLOOK_IN_RANGE = "ボーダー（幅次第）"
OUTLOOK_BELOW_TARGET = "目標未達見込み"
OUTLOOK_UNAVAILABLE = "算出不可 / 対象外"

OUTLOOK_PRIORITY: dict[str, int] = {
    OUTLOOK_BELOW_TARGET: 0,
    OUTLOOK_IN_RANGE: 1,
    OUTLOOK_UNAVAILABLE: 2,
    OUTLOOK_ON_TARGET: 3,
}

# バックテスト評価軸・名目時点
EVAL_AXIS_EXPANDING = "expanding"
EVAL_AXIS_LOO = "loo"
EVAL_AXIS_LOCO = "loco"
EVAL_AXES: tuple[str, ...] = (
    EVAL_AXIS_EXPANDING,
    EVAL_AXIS_LOO,
    EVAL_AXIS_LOCO,
)
NOMINAL_EVAL_RATIOS: tuple[float, ...] = (0.30, 0.50, 0.70)


@dataclass(frozen=True)
class ForecastConfig:
    """O-3 事前固定パラメータ（過学習防止のため不変）。"""

    default_model: str = MODEL_M1
    recent_window_days: int = 7
    hybrid_recent_weight: float = 0.30
    min_elapsed_days: int = 7
    min_elapsed_ratio: float = 0.10
    min_curve_share: float = 0.02
    min_delta_share: float = 0.02
    min_range_samples: int = 2


@dataclass(frozen=True)
class DailyForecastPoint:
    """日次の実績・着地予測軌道・R-A シナリオ幅の 1 日分ポイント。"""

    date: str
    elapsed_day: int
    elapsed_ratio: float
    is_actual: bool
    actual_daily: int | None
    actual_cumulative: int | None
    forecast_cumulative: float | None
    forecast_daily_rounded: int | None
    range_low: float | None
    range_high: float | None


@dataclass(frozen=True)
class TermForecastResult:
    """1 募集回の着地予測結果（状態・ガード理由・モデル・レンジ・日次軌道）。"""

    term_id: str
    course_id: str
    course_name: str
    term_name: str
    recruitment_start: str
    recruitment_end: str
    reference_date: str
    term_state: str
    apps_data_state: str
    missing_days: int
    total_days: int
    elapsed_days: int
    remaining_days: int
    elapsed_ratio: float
    target_applications: int
    actual_applications: int | None
    recorded_applications: int | None
    status: str
    status_reason: str
    requested_model: str
    applied_model: str | None
    fallback_reason: str | None
    uses_linear_fallback: bool
    reference_term_ids: tuple[str, ...]
    excluded_reference_terms: tuple[tuple[str, str], ...]
    curve_share_at_ref: float | None
    point_forecast: float | None
    range_available: bool
    range_low: float | None
    range_high: float | None
    valid_range_term_ids: tuple[str, ...]
    excluded_range_terms: tuple[tuple[str, str], ...]
    forecast_minus_target: float | None
    forecast_achievement_rate: float | None
    outlook_status: str
    outlook_level: str
    daily_trajectory: tuple[DailyForecastPoint, ...]


@dataclass(frozen=True)
class ForecastAnalysisResult:
    """全募集回の着地予測スナップショット。"""

    reference_date: str
    config: ForecastConfig
    term_results: tuple[TermForecastResult, ...]
    reference_term_ids: tuple[str, ...]
    excluded_reference_terms: tuple[tuple[str, str], ...]

    @property
    def active_results(self) -> tuple[TermForecastResult, ...]:
        return tuple(r for r in self.term_results if r.term_state == TERM_STATE_ACTIVE)

    @property
    def completed_results(self) -> tuple[TermForecastResult, ...]:
        return tuple(r for r in self.term_results if r.term_state == TERM_STATE_ENDED)

    @property
    def by_term_id(self) -> dict[str, TermForecastResult]:
        return {r.term_id: r for r in self.term_results}


@dataclass(frozen=True)
class BacktestPointResult:
    """バックテスト 1 評価ケース（評価軸 × 募集回 × 評価時点 × モデル）。"""

    eval_axis: str
    term_id: str
    course_id: str
    course_name: str
    model_name: str
    applied_model: str | None
    status: str
    uses_linear_fallback: bool
    fallback_reason: str | None
    nominal_ratio: float
    cut_day: int
    total_days: int
    cut_date: str
    actual_ratio: float
    actual_at_cut: int | None
    final_actual: int
    target_applications: int
    point_forecast: float | None
    range_available: bool
    range_low: float | None
    range_high: float | None
    reference_count: int
    valid_range_count: int
    excluded_range_count: int
    abs_error: float | None
    ape: float | None
    signed_pe: float | None
    in_range: bool | None
    relative_range_width: float | None
    target_match: bool | None


@dataclass(frozen=True)
class BacktestMetricSummary:
    """評価軸 × 評価時点（または総合）× モデル別の 7 指標集計。"""

    eval_axis: str
    nominal_ratio: float | None  # None は全時点総合（重複 cut_date 排除後）
    model_name: str
    total_cases: int
    calculable_cases: int
    common_cases: int
    zero_actual_excluded_cases: int
    linear_fallback_cases: int
    m1_fallback_cases: int
    mape: float | None
    mae: float | None
    max_ape: float | None
    max_ape_term_id: str | None
    mpe: float | None
    skill_score_vs_m0a: float | None
    range_calculable_cases: int
    range_hit_cases: int
    range_coverage: float | None
    range_avg_rel_width: float | None
    target_eval_cases: int
    target_match_cases: int
    target_match_rate: float | None


@dataclass(frozen=True)
class BacktestReport:
    """O-3 バックテスト全結果レポート。"""

    reference_date: str
    config: ForecastConfig
    evaluated_term_ids: tuple[str, ...]
    excluded_terms: tuple[tuple[str, str], ...]
    point_results: tuple[BacktestPointResult, ...]
    summaries: tuple[BacktestMetricSummary, ...]
