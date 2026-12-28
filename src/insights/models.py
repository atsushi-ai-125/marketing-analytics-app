"""O-2（LLM インサイト自動要約）のデータモデル・バージョン定数（UI・AWS 非依存）。"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from typing import Any

# スコープ・バージョン定数
SCOPE_OVERALL = "overall"
SCOPE_TERM = "term"
OVERALL_SCOPE_KEY = "__overall__"

CURRENT_CONFIG_VERSION = "o2-cfg-v1"
CURRENT_PROMPT_VERSION = "o2-v2.0"

# Bedrock 既定設定（PR 3 で利用）
DEFAULT_BEDROCK_REGION = "us-east-1"
DEFAULT_BEDROCK_MODEL_ID = "us.amazon.nova-lite-v1:0"
NOVA_MICRO_MODEL_ID = "us.amazon.nova-micro-v1:0"
DETERMINISTIC_MODEL_ID = "deterministic_template"

GENERATION_MODE_BEDROCK = "bedrock"
GENERATION_MODE_DETERMINISTIC = "deterministic"
GENERATION_MODE_TEMPLATE = "template_fallback"

ENGINE_DETERMINISTIC = "deterministic"
ENGINE_BEDROCK = "bedrock"
VALID_ENGINES: tuple[str, ...] = (ENGINE_DETERMINISTIC, ENGINE_BEDROCK)
DEFAULT_INSIGHT_ENGINE = ENGINE_DETERMINISTIC

# 重要度レベル
SEVERITY_DANGER = "danger"
SEVERITY_WARNING = "warning"
SEVERITY_OK = "ok"
SEVERITY_INFO = "info"
VALID_SEVERITIES: tuple[str, ...] = (
    SEVERITY_DANGER,
    SEVERITY_WARNING,
    SEVERITY_OK,
    SEVERITY_INFO,
)
SEVERITY_RANK: dict[str, int] = {
    SEVERITY_DANGER: 3,
    SEVERITY_WARNING: 2,
    SEVERITY_OK: 1,
    SEVERITY_INFO: 0,
}

# FactItem カテゴリ・種別・数値区分バッジ
CATEGORY_PROGRESS = "progress"
CATEGORY_FORECAST = "forecast"
CATEGORY_ALERT = "alert"
CATEGORY_FUNNEL = "funnel"
CATEGORY_CHANNEL_WOW = "channel_wow"
CATEGORY_AD_CPA = "ad_cpa"
CATEGORY_COMPARISON = "comparison"
CATEGORY_DATA_QUALITY = "data_quality"

KIND_FACT = "fact"
KIND_DIAGNOSIS = "diagnosis"
KIND_HYPOTHESIS_HINT = "hypothesis_hint"

BADGE_SHORT_ACTUAL = "実測"
BADGE_SHORT_GA4 = "GA4計測"
BADGE_SHORT_PLATFORM = "媒体計測"
BADGE_SHORT_REFERENCE = "参考基準"
BADGE_SHORT_ESTIMATE = "推定"
BADGE_SHORT_ACTUAL_X_GA4 = "実測×GA4"

# 比較モード
COMPARISON_REFERENCE_CURVE = "reference_curve"
COMPARISON_WOW_7D = "wow_7d"
COMPARISON_WORST_7D_VS_AVG = "worst_7d_vs_avg"
COMPARISON_PREVIOUS_TERM = "previous_term"
COMPARISON_ALERT_RULE = "alert_rule"
COMPARISON_POINT_SNAPSHOT = "point_snapshot"

# Fact ステータス
FACT_STATUS_OK = "ok"
FACT_STATUS_SUSPENDED = "suspended"

# LLM 出力クレーム種別（Tool Use スキーマ）
CLAIM_KIND_FACT = "fact"
CLAIM_KIND_DIAGNOSIS = "diagnosis"
CLAIM_KIND_HYPOTHESIS = "hypothesis"
VALID_CLAIM_KINDS: tuple[str, ...] = (
    CLAIM_KIND_FACT,
    CLAIM_KIND_DIAGNOSIS,
    CLAIM_KIND_HYPOTHESIS,
)

# 遷移先ページ識別子
PAGE_KEY_DASHBOARD = "dashboard"
PAGE_KEY_FUNNEL = "funnel"
PAGE_KEY_COMPARISON = "comparison"
PAGE_KEY_FORECAST = "forecast"
PAGE_KEY_ALERTS = "alerts"
PAGE_KEY_IMPORT = "import"

# Fact Pack 最大件数
MAX_FACTS_PER_PACK = 30

# O-2 データソース名（日本語表示用）
SOURCE_LABELS: dict[str, str] = {
    "applications": "申込実績",
    "ga4": "GA4 流入・キーイベント",
    "ads": "広告実績",
}


@dataclass(frozen=True)
class InsightConfig:
    """O-2 インサイト要約の不変設定（環境変数オーバーライド対応）。"""

    region_name: str = DEFAULT_BEDROCK_REGION
    profile_name: str | None = None
    model_id: str = DEFAULT_BEDROCK_MODEL_ID
    engine: str = DEFAULT_INSIGHT_ENGINE
    temperature: float = 0.0
    max_tokens: int = 1200
    connect_timeout_sec: int = 10
    read_timeout_sec: int = 30
    prompt_version: str = CURRENT_PROMPT_VERSION
    config_version: str = CURRENT_CONFIG_VERSION
    max_validation_retries: int = 1
    max_transient_retries: int = 1

    @classmethod
    def from_env(cls) -> InsightConfig:
        """環境変数から設定を読み込む（未設定時は既定値を使用、既定エンジンは deterministic）。"""
        region = (
            os.environ.get("AWS_REGION")
            or os.environ.get("AWS_DEFAULT_REGION")
            or DEFAULT_BEDROCK_REGION
        )
        profile = os.environ.get("AWS_PROFILE") or None
        model_id = os.environ.get("BEDROCK_INSIGHT_MODEL_ID") or DEFAULT_BEDROCK_MODEL_ID
        raw_engine = (os.environ.get("INSIGHT_DEFAULT_ENGINE") or DEFAULT_INSIGHT_ENGINE).strip().lower()
        if raw_engine not in VALID_ENGINES:
            raise ValueError(
                f"INSIGHT_DEFAULT_ENGINE は {VALID_ENGINES} のいずれかを指定してください（指定値: {raw_engine!r}）。"
            )
        return cls(
            region_name=region,
            profile_name=profile,
            model_id=model_id,
            engine=raw_engine,
        )


@dataclass(frozen=True)
class FactItem:
    """Fact Pack を構成する 1 件の検証済みファクト。"""

    fact_id: str
    category: str
    kind: str
    term_id: str | None
    course_name: str | None
    scope_label: str
    metric_name: str
    metric_badge: str
    period_start: str | None
    period_end: str | None
    baseline_start: str | None
    baseline_end: str | None
    comparison_mode: str
    days_available: int | None
    numeric_value: float | None
    unit: str | None
    direction: str | None
    is_estimate: bool
    non_ad_channel: bool
    priority: int
    must_mention: bool
    rendered_text: str
    status: str = FACT_STATUS_OK
    suspended_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON シリアライズ可能な辞書形式へ変換する。"""
        return {
            "fact_id": self.fact_id,
            "category": self.category,
            "kind": self.kind,
            "term_id": self.term_id,
            "course_name": self.course_name,
            "scope_label": self.scope_label,
            "metric_name": self.metric_name,
            "metric_badge": self.metric_badge,
            "period_start": self.period_start,
            "period_end": self.period_end,
            "baseline_start": self.baseline_start,
            "baseline_end": self.baseline_end,
            "comparison_mode": self.comparison_mode,
            "days_available": self.days_available,
            "numeric_value": self.numeric_value,
            "unit": self.unit,
            "direction": self.direction,
            "is_estimate": self.is_estimate,
            "non_ad_channel": self.non_ad_channel,
            "priority": self.priority,
            "must_mention": self.must_mention,
            "rendered_text": self.rendered_text,
            "status": self.status,
            "suspended_reason": self.suspended_reason,
        }


@dataclass(frozen=True)
class AllowedTransition:
    """Python が成立条件を検証済みの深掘り遷移候補。"""

    transition_id: str
    page_key: str
    label: str
    term_id: str | None
    start_date: str | None
    end_date: str | None
    channels: tuple[str, ...]
    reason_hint: str

    def to_dict(self) -> dict[str, Any]:
        """JSON シリアライズ可能な辞書形式へ変換する。"""
        return {
            "transition_id": self.transition_id,
            "page_key": self.page_key,
            "label": self.label,
            "term_id": self.term_id,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "channels": list(self.channels),
            "reason_hint": self.reason_hint,
        }


def compute_fact_pack_hash(payload: dict[str, Any]) -> str:
    """Fact Pack の正規化 JSON から決定的な SHA-256 先頭 16 桁ハッシュを算出する。"""
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class FactPack:
    """全体または講座別の構造化ファクト一式（LLM 入力・検証・監査の単一ソース）。"""

    scope_type: str
    scope_key: str
    scope_title: str
    reference_date: str
    source_max_dates: dict[str, str | None]
    stale_sources: tuple[str, ...]
    recommended_severity: str
    facts: tuple[FactItem, ...]
    allowed_transitions: tuple[AllowedTransition, ...]
    metadata: dict[str, Any] = field(default_factory=dict)
    fact_pack_hash: str = ""

    @property
    def fact_map(self) -> dict[str, FactItem]:
        return {f.fact_id: f for f in self.facts}

    @property
    def transition_map(self) -> dict[str, AllowedTransition]:
        return {t.transition_id: t for t in self.allowed_transitions}

    def to_prompt_dict(self) -> dict[str, Any]:
        """LLM 入力およびハッシュ計算用の正規化辞書を返す。"""
        return {
            "scope_type": self.scope_type,
            "scope_key": self.scope_key,
            "scope_title": self.scope_title,
            "reference_date": self.reference_date,
            "source_max_dates": dict(self.source_max_dates),
            "stale_sources": list(self.stale_sources),
            "recommended_severity": self.recommended_severity,
            "facts": [f.to_dict() for f in self.facts],
            "allowed_transitions": [t.to_dict() for t in self.allowed_transitions],
            "metadata": dict(self.metadata),
        }

    def to_json(self) -> str:
        """プロンプト埋め込みおよび永続化用の JSON 文字列を返す。"""
        return json.dumps(self.to_prompt_dict(), ensure_ascii=False, indent=2)


@dataclass(frozen=True)
class VerificationIssue:
    """出力検証チェッカーが検知した 1 件のエラーまたは警告。"""

    code: str
    field_path: str
    message: str
    severity: str = "error"  # "error" | "warning"

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "field_path": self.field_path,
            "message": self.message,
            "severity": self.severity,
        }


@dataclass(frozen=True)
class RenderedClaim:
    """構造分離レンダリング済みの 1 主張（結論・要因候補・注力チャネル）。"""

    claim_id: str
    kind: str | None
    template_text: str
    rendered_text: str
    fact_ids: tuple[str, ...]
    evidence_texts: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "kind": self.kind,
            "template_text": self.template_text,
            "rendered_text": self.rendered_text,
            "fact_ids": list(self.fact_ids),
            "evidence_texts": list(self.evidence_texts),
        }


@dataclass(frozen=True)
class RenderedAction:
    """許可遷移リストと突合・レンダリング済みの推奨アクション。"""

    transition_id: str
    page_key: str
    label: str
    term_id: str | None
    start_date: str | None
    end_date: str | None
    channels: tuple[str, ...]
    reason_template: str
    reason_text: str
    fact_ids: tuple[str, ...]
    evidence_texts: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "transition_id": self.transition_id,
            "page_key": self.page_key,
            "label": self.label,
            "term_id": self.term_id,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "channels": list(self.channels),
            "reason_template": self.reason_template,
            "reason_text": self.reason_text,
            "fact_ids": list(self.fact_ids),
            "evidence_texts": list(self.evidence_texts),
        }


@dataclass(frozen=True)
class RenderedInsight:
    """Python 展開済みの表示用インサイト要約構造（定型 4 構造）。"""

    severity: str
    headline: RenderedClaim
    factor_candidates: tuple[RenderedClaim, ...]
    channel_highlights: tuple[RenderedClaim, ...]
    recommended_actions: tuple[RenderedAction, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "headline": self.headline.to_dict(),
            "factor_candidates": [c.to_dict() for c in self.factor_candidates],
            "channel_highlights": [c.to_dict() for c in self.channel_highlights],
            "recommended_actions": [a.to_dict() for a in self.recommended_actions],
        }


@dataclass(frozen=True)
class VerificationResult:
    """Fact ID 検証チェッカーの実行結果。"""

    passed: bool
    errors: tuple[VerificationIssue, ...]
    warnings: tuple[VerificationIssue, ...]
    checked_fact_count: int
    referenced_fact_ids: tuple[str, ...]
    must_mention_coverage: float
    must_mention_total: int = 0
    must_mention_hit: int = 0
    priority1_must_total: int = 0
    priority1_must_hit: int = 0
    rendered: RenderedInsight | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "errors": [e.to_dict() for e in self.errors],
            "warnings": [w.to_dict() for w in self.warnings],
            "checked_fact_count": self.checked_fact_count,
            "referenced_fact_ids": list(self.referenced_fact_ids),
            "must_mention_coverage": self.must_mention_coverage,
            "must_mention_total": self.must_mention_total,
            "must_mention_hit": self.must_mention_hit,
            "priority1_must_total": self.priority1_must_total,
            "priority1_must_hit": self.priority1_must_hit,
        }

    def to_retry_feedback(self) -> str:
        """検証失敗時に LLM へ 1 回修正要求を送るための違反一覧テキストを返す。"""
        if not self.errors:
            return ""
        lines = [f"- [{e.code}] ({e.field_path}) {e.message}" for e in self.errors]
        return "以下の検証エラーをすべて修正し、emit_marketing_insight ツールを再出力してください:\n" + "\n".join(lines)


@dataclass(frozen=True)
class InsightGenerationResult:
    """1 回のインサイト要約生成結果（Bedrock 生成または決定論テンプレートフォールバック）。"""

    fact_pack: FactPack
    summary_payload: dict[str, Any]
    verification: VerificationResult
    generation_mode: str
    model_id: str
    requested_model_id: str
    prompt_version: str
    config_version: str
    latency_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    first_attempt_latency_ms: int = 0
    first_attempt_input_tokens: int = 0
    first_attempt_output_tokens: int = 0
    retry_count: int = 0
    transient_retry_count: int = 0
    first_pass_succeeded: bool = False
    fallback_reason: str | None = None
    first_attempt_payload: dict[str, Any] | None = None
    first_attempt_verification: VerificationResult | None = None
    llm_payload: dict[str, Any] | None = None
    llm_verification: VerificationResult | None = None

    @property
    def llm_passed(self) -> bool:
        """テンプレート移行を除き、LLM 出力として Verifier を通過したかを返す。"""
        return self.generation_mode == GENERATION_MODE_BEDROCK and self.verification.passed
