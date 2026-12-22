"""O-2（LLM インサイト自動要約）パッケージ公開インターフェース。"""

from __future__ import annotations

from src.insights.fact_pack import (
    build_fact_pack,
    build_overall_fact_pack,
    build_term_fact_pack,
)
from src.insights.models import (
    AllowedTransition,
    CURRENT_CONFIG_VERSION,
    CURRENT_PROMPT_VERSION,
    DEFAULT_BEDROCK_MODEL_ID,
    DEFAULT_BEDROCK_REGION,
    DETERMINISTIC_MODEL_ID,
    FACT_STATUS_OK,
    FACT_STATUS_SUSPENDED,
    FactItem,
    FactPack,
    GENERATION_MODE_BEDROCK,
    GENERATION_MODE_TEMPLATE,
    InsightConfig,
    NOVA_MICRO_MODEL_ID,
    OVERALL_SCOPE_KEY,
    SCOPE_OVERALL,
    SCOPE_TERM,
    SEVERITY_DANGER,
    SEVERITY_INFO,
    SEVERITY_OK,
    SEVERITY_WARNING,
)

__all__ = [
    "AllowedTransition",
    "CURRENT_CONFIG_VERSION",
    "CURRENT_PROMPT_VERSION",
    "DEFAULT_BEDROCK_MODEL_ID",
    "DEFAULT_BEDROCK_REGION",
    "DETERMINISTIC_MODEL_ID",
    "FACT_STATUS_OK",
    "FACT_STATUS_SUSPENDED",
    "FactItem",
    "FactPack",
    "GENERATION_MODE_BEDROCK",
    "GENERATION_MODE_TEMPLATE",
    "InsightConfig",
    "NOVA_MICRO_MODEL_ID",
    "OVERALL_SCOPE_KEY",
    "SCOPE_OVERALL",
    "SCOPE_TERM",
    "SEVERITY_DANGER",
    "SEVERITY_INFO",
    "SEVERITY_OK",
    "SEVERITY_WARNING",
    "build_fact_pack",
    "build_overall_fact_pack",
    "build_term_fact_pack",
]
