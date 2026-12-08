"""O-1 アラート・通知のデータモデル・定数定義（UI 非依存・純粋 Python）。"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any

# 重要度定義
SEVERITY_CRITICAL = "critical"
SEVERITY_WARNING = "warning"
SEVERITY_RANK: dict[str, int] = {
    SEVERITY_CRITICAL: 2,
    SEVERITY_WARNING: 1,
}
SEVERITY_LABELS: dict[str, str] = {
    SEVERITY_CRITICAL: "🔴 Critical（即時対応）",
    SEVERITY_WARNING: "🟡 Warning（注意・週次）",
}

# 検知ルール種別
RULE_CVR_DROP = "cvr_drop"
RULE_PACE_DEVIATION = "pace_deviation"
RULE_CPA_SPIKE = "cpa_spike"

RULE_LABELS: dict[str, str] = {
    RULE_CVR_DROP: "CVR の悪化",
    RULE_PACE_DEVIATION: "目標ペース乖離",
    RULE_CPA_SPIKE: "CPA 高騰・予算超過",
}

# 通知モード
MODE_DAILY = "daily"    # Critical のみ即時通知（Warning は履歴記録のみ）
MODE_WEEKLY = "weekly"  # Critical + Warning を週次ダイジェストとして通知
MODE_ALL = "all"        # Critical + Warning をすべて即時通知（手動確認向け）

VALID_MODES: tuple[str, ...] = (MODE_DAILY, MODE_WEEKLY, MODE_ALL)

# 配信チャネル／ステータス
DELIVERY_MODE_SLACK = "slack"
DELIVERY_MODE_DRY_RUN = "dry_run"
DELIVERY_MODE_PULL_ONLY = "pull_only"
DELIVERY_MODE_SUPPRESSED = "suppressed_cooldown"

DELIVERY_STATUS_SENDING = "sending"
DELIVERY_STATUS_SENT = "sent"
DELIVERY_STATUS_PREVIEWED = "previewed"
DELIVERY_STATUS_RECORDED = "recorded"
DELIVERY_STATUS_SKIPPED = "skipped"
DELIVERY_STATUS_FAILED = "failed"

# Pull UI の深掘り遷移先識別子（Streamlit ページ名と疎結合にする）
TARGET_PAGE_PROGRESS = "progress"
TARGET_PAGE_DASHBOARD = "dashboard"
TARGET_PAGE_FUNNEL = "funnel"
TARGET_PAGE_COMPARISON = "comparison"


@dataclass(frozen=True)
class GeneralAlertConfig:
    active_terms_only: bool = True
    cooldown_days_critical: int = 3
    cooldown_days_warning: int = 7
    pace_near_deadline_cooldown_days: int = 3
    cooldown_days_critical_by_rule: dict[str, int] = field(
        default_factory=lambda: {
            RULE_CVR_DROP: 2,
            RULE_CPA_SPIKE: 5,
            RULE_PACE_DEVIATION: 7,
        }
    )

    def resolve_critical_cooldown_days(
        self,
        rule_id: str,
        *,
        is_near_deadline: bool = False,
    ) -> int:
        """ルール種別・締切近接状態に応じた Critical クールダウン日数を返す。"""
        if rule_id == RULE_PACE_DEVIATION and is_near_deadline:
            return int(self.pace_near_deadline_cooldown_days)
        if rule_id in self.cooldown_days_critical_by_rule:
            return int(self.cooldown_days_critical_by_rule[rule_id])
        return int(self.cooldown_days_critical)


@dataclass(frozen=True)
class CvrMetricRuleConfig:
    critical_window_days: int
    critical_min_active_days: int
    critical_min_denominator: int
    critical_relative_drop: float
    critical_absolute_drop_pt: float
    warning_window_days: int
    warning_min_active_days: int
    warning_min_denominator: int
    warning_relative_drop: float
    warning_absolute_drop_pt: float
    sustained_warning_relative_drop: float
    sustained_warning_absolute_drop_pt: float


@dataclass(frozen=True)
class CvrChannelRuleConfig:
    enabled: bool = True
    window_days: int = 3
    min_active_days: int = 2
    min_denominator: int = 30
    baseline_min_denominator: int = 50
    relative_drop: float = 0.35
    absolute_drop_pt: float = 0.05


@dataclass(frozen=True)
class CvrAlertConfig:
    exclude_unassigned: bool = True
    baseline_days: int = 14
    baseline_min_active_days: int = 7
    sustained_min_elapsed_days: int = 14
    completion_rate: CvrMetricRuleConfig = field(
        default_factory=lambda: CvrMetricRuleConfig(
            critical_window_days=3,
            critical_min_active_days=3,
            critical_min_denominator=30,
            critical_relative_drop=0.30,
            critical_absolute_drop_pt=0.05,
            warning_window_days=7,
            warning_min_active_days=5,
            warning_min_denominator=50,
            warning_relative_drop=0.15,
            warning_absolute_drop_pt=0.03,
            sustained_warning_relative_drop=0.15,
            sustained_warning_absolute_drop_pt=0.03,
        )
    )
    form_start_rate: CvrMetricRuleConfig = field(
        default_factory=lambda: CvrMetricRuleConfig(
            critical_window_days=3,
            critical_min_active_days=3,
            critical_min_denominator=200,
            critical_relative_drop=0.35,
            critical_absolute_drop_pt=0.03,
            warning_window_days=7,
            warning_min_active_days=5,
            warning_min_denominator=300,
            warning_relative_drop=0.20,
            warning_absolute_drop_pt=0.02,
            sustained_warning_relative_drop=0.20,
            sustained_warning_absolute_drop_pt=0.02,
        )
    )
    channel_completion_rate: CvrChannelRuleConfig = field(
        default_factory=lambda: CvrChannelRuleConfig(
            enabled=True,
            window_days=3,
            min_active_days=2,
            min_denominator=30,
            baseline_min_denominator=50,
            relative_drop=0.35,
            absolute_drop_pt=0.05,
        )
    )
    channel_form_start_rate: CvrChannelRuleConfig = field(
        default_factory=lambda: CvrChannelRuleConfig(
            enabled=True,
            window_days=3,
            min_active_days=2,
            min_denominator=150,
            baseline_min_denominator=200,
            relative_drop=0.45,
            absolute_drop_pt=0.03,
        )
    )


@dataclass(frozen=True)
class PaceAlertConfig:
    min_elapsed_days: int = 7
    min_elapsed_ratio: float = 0.15
    critical_pace_index: float = 0.80
    critical_near_deadline_days: int = 14
    critical_near_deadline_pace_index: float = 0.90
    warning_pace_index: float = 0.95


@dataclass(frozen=True)
class CpaAlertConfig:
    window_days: int = 7
    min_active_days: int = 5
    baseline_days: int = 14
    baseline_min_active_days: int = 7
    spike_exclude_initial_days: int = 7
    sustained_min_elapsed_days: int = 14
    critical_relative_increase: float = 0.60
    critical_min_cost_jpy: int = 50000
    critical_min_submits: int = 5
    critical_baseline_min_submits: int = 30
    zero_cv_critical_min_cost_jpy: int = 30000
    max_cpa_min_cost_jpy: int = 30000
    budget_overrun_critical_ratio: float = 1.00
    warning_relative_increase: float = 0.20
    warning_min_cost_jpy: int = 15000
    warning_min_submits: int = 5
    warning_baseline_min_submits: int = 15
    sustained_warning_relative_increase: float = 0.25
    budget_ahead_warning_gap_pt: float = 0.20
    budget_ahead_min_elapsed_days: int = 7
    max_cpa_jpy_default: int = 0
    max_cpa_jpy_by_term: dict[str, int] = field(default_factory=dict)

    def resolve_max_cpa_jpy(self, term_id: str) -> int | None:
        """講座別設定を優先し、有効（>0）な上限 CPA（円）を返す。"""
        term_val = self.max_cpa_jpy_by_term.get(str(term_id))
        if term_val is not None and term_val > 0:
            return int(term_val)
        if self.max_cpa_jpy_default > 0:
            return int(self.max_cpa_jpy_default)
        return None


@dataclass(frozen=True)
class AlertRulesConfig:
    general: GeneralAlertConfig = field(default_factory=GeneralAlertConfig)
    cvr: CvrAlertConfig = field(default_factory=CvrAlertConfig)
    pace: PaceAlertConfig = field(default_factory=PaceAlertConfig)
    cpa: CpaAlertConfig = field(default_factory=CpaAlertConfig)
    source_path: str = "defaults"


@dataclass(frozen=True)
class AlertEvent:
    """異常検知エンジンが生成する 1 件のアラートイベント。"""

    reference_date: str
    rule_id: str
    severity: str
    term_id: str
    course_name: str
    scope_key: str
    scope_label: str
    metric_name: str
    metric_badge: str
    current_value: float | None
    baseline_value: float | None
    summary_text: str
    detail: dict[str, Any] = field(default_factory=dict)
    recommended_page: str = TARGET_PAGE_DASHBOARD
    recommended_action: str = ""

    @property
    def fingerprint(self) -> str:
        """重複抑制・クールダウン判定用の決定的一意キー。"""
        return f"{self.rule_id}:{self.term_id}:{self.scope_key}"

    @property
    def severity_rank(self) -> int:
        return SEVERITY_RANK.get(self.severity, 0)

    def to_history_record(
        self,
        *,
        delivery_mode: str,
        delivery_status: str,
        delivery_error: str | None = None,
        detected_at: str | None = None,
    ) -> dict[str, object]:
        detail_payload = dict(self.detail)
        detail_payload.setdefault("recommended_page", self.recommended_page)
        detail_payload.setdefault("recommended_action", self.recommended_action)
        detail_payload.setdefault("scope_key", self.scope_key)
        return {
            "detected_at": detected_at,
            "reference_date": self.reference_date,
            "fingerprint": self.fingerprint,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "term_id": self.term_id,
            "course_name": self.course_name,
            "scope_label": self.scope_label,
            "metric_name": self.metric_name,
            "metric_badge": self.metric_badge,
            "current_value": self.current_value,
            "baseline_value": self.baseline_value,
            "summary_text": self.summary_text,
            "detail_json": json.dumps(detail_payload, ensure_ascii=False),
            "delivery_mode": delivery_mode,
            "delivery_status": delivery_status,
            "delivery_error": delivery_error,
            "acknowledged": False,
        }


@dataclass(frozen=True)
class SuppressedAlert:
    """クールダウンや配信モードにより送信対象から除外されたイベントと理由。"""

    event: AlertEvent
    reason: str
    last_reference_date: str | None = None
    last_severity: str | None = None


@dataclass(frozen=True)
class RuleEvaluationCoverage:
    """判定カバレッジ（評価済み項目数・母数/欠損等による未判定項目数と理由）。"""

    judged_checks: int = 0
    skipped_checks: int = 0
    skipped_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class DeliveryResult:
    """通知インターフェースの送信（またはドライラン）結果。"""

    delivery_mode: str
    delivery_status: str
    sent_count: int
    payload: dict[str, Any] = field(default_factory=dict)
    preview_text: str = ""
    error_message: str | None = None
    delivered_fingerprints: tuple[str, ...] = ()


@dataclass(frozen=True)
class AlertEvaluationResult:
    """1 回の評価・通知実行の全体結果サマリー。"""

    reference_date: str
    mode: str
    evaluated_terms: tuple[str, ...]
    all_events: tuple[AlertEvent, ...]
    notifiable_events: tuple[AlertEvent, ...]
    suppressed_events: tuple[SuppressedAlert, ...]
    recorded_only_events: tuple[AlertEvent, ...]
    escalated_fingerprints: tuple[str, ...] = ()
    delivery: DeliveryResult | None = None
    config_source: str = "defaults"
    coverage: RuleEvaluationCoverage = field(default_factory=RuleEvaluationCoverage)

    @property
    def critical_count(self) -> int:
        return sum(1 for e in self.all_events if e.severity == SEVERITY_CRITICAL)

    @property
    def warning_count(self) -> int:
        return sum(1 for e in self.all_events if e.severity == SEVERITY_WARNING)
