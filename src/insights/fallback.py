"""O-2 決定論テンプレート要約（フォールバック兼ベースライン比較用）。

FactPack から emit_marketing_insight と完全同一スキーマの構造化出力を決定論的に組み立て、
必ず同一の verify_insight_payload() を通過させたうえで返す。
"""

from __future__ import annotations

from typing import Any

from src.insights.models import (
    AllowedTransition,
    CATEGORY_AD_CPA,
    CATEGORY_ALERT,
    CATEGORY_CHANNEL_WOW,
    CATEGORY_COMPARISON,
    CATEGORY_DATA_QUALITY,
    CATEGORY_FORECAST,
    CATEGORY_FUNNEL,
    CATEGORY_PROGRESS,
    CLAIM_KIND_DIAGNOSIS,
    CLAIM_KIND_FACT,
    CLAIM_KIND_HYPOTHESIS,
    FactItem,
    FactPack,
    KIND_DIAGNOSIS,
    KIND_HYPOTHESIS_HINT,
    PAGE_KEY_ALERTS,
    PAGE_KEY_COMPARISON,
    PAGE_KEY_DASHBOARD,
    PAGE_KEY_FORECAST,
    PAGE_KEY_FUNNEL,
    PAGE_KEY_IMPORT,
    SEVERITY_DANGER,
    SEVERITY_WARNING,
    VerificationResult,
)
from src.insights.verifier import verify_insight_payload

_FACTOR_CATEGORIES = (
    CATEGORY_ALERT,
    CATEGORY_DATA_QUALITY,
    CATEGORY_PROGRESS,
    CATEGORY_FORECAST,
    CATEGORY_FUNNEL,
    CATEGORY_COMPARISON,
)
_CHANNEL_CATEGORIES = (
    CATEGORY_CHANNEL_WOW,
    CATEGORY_AD_CPA,
    CATEGORY_FUNNEL,
    CATEGORY_COMPARISON,
)
_PAGE_TO_CATEGORIES: dict[str, tuple[str, ...]] = {
    PAGE_KEY_DASHBOARD: (CATEGORY_AD_CPA, CATEGORY_CHANNEL_WOW, CATEGORY_PROGRESS),
    PAGE_KEY_FUNNEL: (CATEGORY_FUNNEL, CATEGORY_CHANNEL_WOW, CATEGORY_PROGRESS),
    PAGE_KEY_FORECAST: (CATEGORY_FORECAST, CATEGORY_PROGRESS),
    PAGE_KEY_COMPARISON: (CATEGORY_COMPARISON, CATEGORY_PROGRESS),
    PAGE_KEY_ALERTS: (CATEGORY_ALERT, CATEGORY_PROGRESS),
    PAGE_KEY_IMPORT: (CATEGORY_DATA_QUALITY, CATEGORY_PROGRESS),
}


def _pick_headline_fact(facts: tuple[FactItem, ...]) -> FactItem:
    for f in facts:
        if f.priority == 1 and f.must_mention:
            return f
    for f in facts:
        if f.must_mention:
            return f
    return facts[0]


def _headline_text(severity: str, fact: FactItem) -> str:
    fact_id = fact.fact_id
    if severity == SEVERITY_DANGER:
        return f"{{{{{fact_id}}}}}となっており、優先的な対応確認が必要です。"
    if severity == SEVERITY_WARNING or fact.must_mention:
        return f"{{{{{fact_id}}}}}となっており、状況の確認を推奨します。"
    return f"{{{{{fact_id}}}}}となっています。"


def _build_factor_claim(idx: int, fact: FactItem) -> dict[str, Any]:
    fid = fact.fact_id
    if fact.kind == KIND_DIAGNOSIS:
        return {
            "claim_id": f"fc_{idx}",
            "kind": CLAIM_KIND_DIAGNOSIS,
            "text": f"{{{{{fid}}}}}と診断されています。",
            "fact_ids": [fid],
        }
    if fact.kind == KIND_HYPOTHESIS_HINT:
        return {
            "claim_id": f"fc_{idx}",
            "kind": CLAIM_KIND_HYPOTHESIS,
            "text": f"{{{{{fid}}}}}の可能性があるため、詳細を確認してください。",
            "fact_ids": [fid],
        }
    return {
        "claim_id": f"fc_{idx}",
        "kind": CLAIM_KIND_FACT,
        "text": f"{{{{{fid}}}}}という状況です。",
        "fact_ids": [fid],
    }


def _pick_factor_facts(facts: tuple[FactItem, ...], headline_id: str) -> list[FactItem]:
    """要因候補用に Priority 1 重要事象を最優先しつつ最大 3 件を選定する。"""
    selected: list[FactItem] = []
    seen: set[str] = set()

    def _add(item: FactItem) -> None:
        if len(selected) < 3 and item.fact_id not in seen:
            selected.append(item)
            seen.add(item.fact_id)

    # 1. Priority 1 の未参照 must_mention を優先確保
    for f in facts:
        if f.priority == 1 and f.must_mention and f.fact_id != headline_id:
            _add(f)
    # 2. その他 must_mention（要因カテゴリ優先）
    for f in facts:
        if f.must_mention and f.category in _FACTOR_CATEGORIES and f.fact_id != headline_id:
            _add(f)
    # 3. 要因カテゴリの残り上位
    for f in facts:
        if f.category in _FACTOR_CATEGORIES and f.fact_id != headline_id:
            _add(f)
    # 4. 0 件のときのみ headline Fact をフォールバック採用
    if not selected:
        _add(facts[0])
    return selected


def _pick_channel_facts(facts: tuple[FactItem, ...], exclude_ids: set[str]) -> list[FactItem]:
    """注力チャネル・変化用に最大 3 件を選定する。"""
    selected: list[FactItem] = []
    seen: set[str] = set()

    def _add(item: FactItem) -> None:
        if len(selected) < 3 and item.fact_id not in seen:
            selected.append(item)
            seen.add(item.fact_id)

    for f in facts:
        if f.category in (CATEGORY_CHANNEL_WOW, CATEGORY_AD_CPA) and f.fact_id not in exclude_ids:
            _add(f)
    for f in facts:
        if f.category in _CHANNEL_CATEGORIES and f.fact_id not in exclude_ids:
            _add(f)
    for f in facts:
        if f.category in _CHANNEL_CATEGORIES:
            _add(f)
    if not selected:
        _add(facts[0])
    return selected


def _pick_fact_for_transition(tr: AllowedTransition, facts: tuple[FactItem, ...]) -> FactItem:
    """遷移候補に最も関連性の高い FactItem を決定論的に選定する。"""
    preferred_cats = _PAGE_TO_CATEGORIES.get(tr.page_key, ())
    if tr.term_id is not None:
        for f in facts:
            if f.term_id == tr.term_id and f.category in preferred_cats:
                return f
        for f in facts:
            if f.term_id == tr.term_id:
                return f
    for f in facts:
        if f.category in preferred_cats:
            return f
    return facts[0]


def build_deterministic_payload(fact_pack: FactPack) -> dict[str, Any]:
    """FactPack から emit_marketing_insight 準拠の決定論ペイロードを構築する。"""
    if not fact_pack.facts:
        raise ValueError("FactPack にファクトが 1 件も含まれていません。")

    facts = fact_pack.facts
    hl_fact = _pick_headline_fact(facts)
    factor_facts = _pick_factor_facts(facts, hl_fact.fact_id)
    used_ids = {hl_fact.fact_id, *(f.fact_id for f in factor_facts)}
    channel_facts = _pick_channel_facts(facts, used_ids)

    actions: list[dict[str, Any]] = []
    for tr in fact_pack.allowed_transitions[:2]:
        rel_fact = _pick_fact_for_transition(tr, facts)
        actions.append(
            {
                "transition_id": tr.transition_id,
                "reason_text": f"{{{{{rel_fact.fact_id}}}}}を踏まえ、対象画面で詳細を確認してください。",
                "fact_ids": [rel_fact.fact_id],
            }
        )

    return {
        "severity": fact_pack.recommended_severity,
        "headline": {
            "text": _headline_text(fact_pack.recommended_severity, hl_fact),
            "fact_ids": [hl_fact.fact_id],
        },
        "factor_candidates": [_build_factor_claim(idx, f) for idx, f in enumerate(factor_facts, start=1)],
        "channel_highlights": [
            {
                "claim_id": f"ch_{idx}",
                "text": f"{{{{{f.fact_id}}}}}となっています。",
                "fact_ids": [f.fact_id],
            }
            for idx, f in enumerate(channel_facts, start=1)
        ],
        "recommended_actions": actions,
    }


def generate_deterministic_insight(fact_pack: FactPack) -> tuple[dict[str, Any], VerificationResult]:
    """決定論テンプレート要約を生成し、同一 Verifier を通過させた結果とあわせて返す。"""
    payload = build_deterministic_payload(fact_pack)
    verification = verify_insight_payload(fact_pack, payload)
    if not verification.passed:
        raise RuntimeError(
            "決定論テンプレート要約が Verifier 検証に失敗しました: "
            + verification.to_retry_feedback()
        )
    return payload, verification
