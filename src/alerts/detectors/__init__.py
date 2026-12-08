"""O-1 異常検知ルールパッケージ（CVR / 目標ペース / CPA）。"""

from __future__ import annotations

import pandas as pd

from src.alerts.detectors.cpa import detect_cpa_alerts, detect_cpa_alerts_with_coverage
from src.alerts.detectors.cvr import detect_cvr_alerts, detect_cvr_alerts_with_coverage
from src.alerts.detectors.pace import detect_pace_alerts, detect_pace_alerts_with_coverage
from src.alerts.models import AlertEvent, AlertRulesConfig, RuleEvaluationCoverage
from src.analytics.channel_metrics.models import DashboardAnalysisResult
from src.analytics.progress import ReferenceCurveModel


def detect_term_alerts_with_coverage(
    res: DashboardAnalysisResult,
    progress_row: pd.Series,
    curve_model: ReferenceCurveModel,
    *,
    reference_date: str,
    config: AlertRulesConfig,
) -> tuple[list[AlertEvent], RuleEvaluationCoverage]:
    """1 募集回に対する全 3 ルールを実行し、(検知イベント, 判定カバレッジ) を返す。"""
    rec_start = str(progress_row["recruitment_start"])
    events: list[AlertEvent] = []
    judged = 0
    skipped: list[str] = []

    cvr_ev, cvr_j, cvr_s = detect_cvr_alerts_with_coverage(
        res, rec_start=rec_start, reference_date=reference_date, cvr_cfg=config.cvr
    )
    pace_ev, pace_j, pace_s = detect_pace_alerts_with_coverage(
        progress_row, curve_model, reference_date=reference_date, pace_cfg=config.pace
    )
    cpa_ev, cpa_j, cpa_s = detect_cpa_alerts_with_coverage(
        res, progress_row, rec_start=rec_start, reference_date=reference_date, cpa_cfg=config.cpa
    )

    events.extend(cvr_ev)
    events.extend(pace_ev)
    events.extend(cpa_ev)
    judged = cvr_j + pace_j + cpa_j
    skipped.extend(cvr_s)
    skipped.extend(pace_s)
    skipped.extend(cpa_s)

    return events, RuleEvaluationCoverage(
        judged_checks=judged,
        skipped_checks=len(skipped),
        skipped_reasons=tuple(skipped),
    )


def detect_term_alerts(
    res: DashboardAnalysisResult,
    progress_row: pd.Series,
    curve_model: ReferenceCurveModel,
    *,
    reference_date: str,
    config: AlertRulesConfig,
) -> list[AlertEvent]:
    """1 募集回に対する全 3 ルール（CVR / 目標ペース / CPA）を実行して検知イベントを返す。"""
    events, _ = detect_term_alerts_with_coverage(
        res, progress_row, curve_model, reference_date=reference_date, config=config
    )
    return events


__all__ = [
    "detect_cpa_alerts",
    "detect_cpa_alerts_with_coverage",
    "detect_cvr_alerts",
    "detect_cvr_alerts_with_coverage",
    "detect_pace_alerts",
    "detect_pace_alerts_with_coverage",
    "detect_term_alerts",
    "detect_term_alerts_with_coverage",
]
