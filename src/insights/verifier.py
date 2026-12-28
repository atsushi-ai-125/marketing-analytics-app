"""O-2 出力検証チェッカー（Deterministic Verifier）および構造分離レンダリング。

完全決定論・外部 API 非依存で、LLM（または決定論テンプレート）の Tool Use 出力に対し
全 8 項目の構造的整合性・遷移整合性を厳格検証し、Python 側で根拠ファクトを安全に結合する。
"""

from __future__ import annotations

from typing import Any

from src.insights.models import (
    AllowedTransition,
    FactItem,
    FactPack,
    RenderedAction,
    RenderedClaim,
    RenderedInsight,
    SEVERITY_RANK,
    VALID_CLAIM_KINDS,
    VALID_SEVERITIES,
    VerificationIssue,
    VerificationResult,
)
from src.insights.verifier_rules import (
    MAX_NON_ACTION_FACT_SLOTS,
    PAGE_ALLOWED_CATEGORIES,
    check_text_and_facts,
    compose_rendered_text,
)

__all__ = [
    "PAGE_ALLOWED_CATEGORIES",
    "compose_rendered_text",
    "verify_insight_payload",
]


def _validate_claim_list(
    *,
    items: Any,
    section_name: str,
    id_prefix: str,
    require_kind: bool,
    min_items: int,
    max_items: int,
    fact_map: dict[str, FactItem],
    errors: list[VerificationIssue],
    warnings: list[VerificationIssue],
) -> tuple[list[RenderedClaim], list[str]]:
    """factor_candidates / channel_highlights 配列を検証・レンダリングする（claim_id は Python 確定）。"""
    if not isinstance(items, list) or not (min_items <= len(items) <= max_items):
        errors.append(
            VerificationIssue(
                "INVALID_LIST_LENGTH",
                section_name,
                f"{section_name} は {min_items}〜{max_items} 件の配列である必要があります。",
            )
        )
        return [], []

    rendered_claims: list[RenderedClaim] = []
    ref_ids: list[str] = []
    for idx, item in enumerate(items):
        path = f"{section_name}[{idx}]"
        if not isinstance(item, dict):
            errors.append(VerificationIssue("INVALID_ITEM_TYPE", path, "オブジェクト形式である必要があります。"))
            continue

        kind: str | None = None
        if require_kind:
            raw_kind = item.get("kind")
            if raw_kind not in VALID_CLAIM_KINDS:
                errors.append(
                    VerificationIssue(
                        "INVALID_CLAIM_KIND",
                        f"{path}.kind",
                        f"kind は {VALID_CLAIM_KINDS} のいずれかである必要があります（指定値: {raw_kind!r}）。",
                    )
                )
            else:
                kind = str(raw_kind)

        rendered_text, valid_ids, evidence_texts = check_text_and_facts(
            field_path=f"{path}.text",
            text=item.get("text"),
            raw_fact_ids=item.get("fact_ids"),
            claim_kind=kind,
            fact_map=fact_map,
            errors=errors,
            warnings=warnings,
        )
        ref_ids.extend(valid_ids)
        rendered_claims.append(
            RenderedClaim(
                claim_id=f"{id_prefix}_{idx + 1}",
                kind=kind,
                template_text=str(item.get("text") or "").strip(),
                rendered_text=rendered_text,
                fact_ids=valid_ids,
                evidence_texts=evidence_texts,
            )
        )
    return rendered_claims, ref_ids


def _check_transition_alignment(
    *,
    path: str,
    tr: AllowedTransition,
    valid_facts: list[FactItem],
    fact_pack: FactPack,
    errors: list[VerificationIssue],
) -> None:
    """遷移先（講座・ページ用途）を同一 Fact で同時充足しているか検証する。"""
    if not valid_facts:
        return

    def _matches_term(f: FactItem) -> bool:
        return tr.term_id is None or f.term_id is None or f.term_id == tr.term_id

    if tr.term_id is not None:
        term_scoped = [f for f in valid_facts if f.term_id is not None]
        if term_scoped and not any(f.term_id == tr.term_id for f in term_scoped):
            errors.append(
                VerificationIssue(
                    "TRANSITION_TERM_MISMATCH",
                    f"{path}.fact_ids",
                    f"遷移先 {tr.transition_id}（対象講座: {tr.term_id}）と参照ファクトの講座が一致しません。",
                )
            )
    allowed_cats = PAGE_ALLOWED_CATEGORIES.get(tr.page_key)
    if allowed_cats:
        eligible_in_pack = [
            f for f in fact_pack.facts if f.category in allowed_cats and _matches_term(f)
        ]
        if eligible_in_pack and not any(
            f.category in allowed_cats and _matches_term(f) for f in valid_facts
        ):
            errors.append(
                VerificationIssue(
                    "TRANSITION_CATEGORY_MISMATCH",
                    f"{path}.fact_ids",
                    f"遷移先 {tr.transition_id}（画面: {tr.page_key} / 対象講座: {tr.term_id or '全体'}）の講座と用途を同時に満たす根拠ファクトを少なくとも 1 件指定してください。",
                )
            )


def _validate_actions(
    *,
    actions: Any,
    fact_pack: FactPack,
    fact_map: dict[str, FactItem],
    errors: list[VerificationIssue],
    warnings: list[VerificationIssue],
) -> tuple[list[RenderedAction], list[str]]:
    """recommended_actions を検証・許可遷移突合・レンダリングする（Check 7）。"""
    trans_map = fact_pack.transition_map
    min_actions = 1 if trans_map else 0
    max_actions = 2 if trans_map else 0
    if not isinstance(actions, list) or not (min_actions <= len(actions) <= max_actions):
        errors.append(
            VerificationIssue(
                "INVALID_ACTIONS_LENGTH",
                "recommended_actions",
                f"recommended_actions は {min_actions}〜{max_actions} 件である必要があります。",
            )
        )
        return [], []

    rendered_actions: list[RenderedAction] = []
    ref_ids: list[str] = []
    seen_tids: set[str] = set()
    for idx, act in enumerate(actions):
        path = f"recommended_actions[{idx}]"
        if not isinstance(act, dict):
            errors.append(VerificationIssue("INVALID_ACTION_TYPE", path, "オブジェクト形式である必要があります。"))
            continue
        tid = act.get("transition_id")
        valid_tid = True
        if not isinstance(tid, str) or tid not in trans_map:
            errors.append(
                VerificationIssue(
                    "INVALID_TRANSITION_ID",
                    f"{path}.transition_id",
                    f"許可遷移リストに存在しない transition_id です: {tid!r}",
                )
            )
            valid_tid = False
        elif tid in seen_tids:
            errors.append(
                VerificationIssue(
                    "DUPLICATE_TRANSITION_ID",
                    f"{path}.transition_id",
                    f"transition_id が重複しています: {tid}",
                )
            )
            valid_tid = False
        else:
            seen_tids.add(tid)

        reason_rendered, valid_ids, evidence_texts = check_text_and_facts(
            field_path=f"{path}.reason_text",
            text=act.get("reason_text"),
            raw_fact_ids=act.get("fact_ids"),
            claim_kind=None,
            fact_map=fact_map,
            errors=errors,
            warnings=warnings,
        )
        ref_ids.extend(valid_ids)
        if not valid_tid:
            continue
        tr = trans_map[tid]
        _check_transition_alignment(
            path=path,
            tr=tr,
            valid_facts=[fact_map[fid] for fid in valid_ids],
            fact_pack=fact_pack,
            errors=errors,
        )
        rendered_actions.append(
            RenderedAction(
                transition_id=tr.transition_id,
                page_key=tr.page_key,
                label=tr.label,
                term_id=tr.term_id,
                start_date=tr.start_date,
                end_date=tr.end_date,
                channels=tr.channels,
                reason_template=str(act.get("reason_text") or "").strip(),
                reason_text=reason_rendered,
                fact_ids=valid_ids,
                evidence_texts=evidence_texts,
            )
        )
    return rendered_actions, ref_ids


def verify_insight_payload(
    fact_pack: FactPack,
    raw_payload: Any,
) -> VerificationResult:
    """LLM またはテンプレートの構造化出力（emit_marketing_insight）を全 8 項目で検証する。"""
    errors: list[VerificationIssue] = []
    warnings: list[VerificationIssue] = []
    fact_map = fact_pack.fact_map

    if not fact_map:
        errors.append(VerificationIssue("EMPTY_FACT_PACK", "fact_pack", "Fact Pack に検証対象ファクトがありません。"))
        return VerificationResult(False, tuple(errors), (), 0, (), 0.0, 0, 0, 0, 0, None)

    if not isinstance(raw_payload, dict):
        errors.append(VerificationIssue("INVALID_PAYLOAD", "$", "出力ペイロードが JSON オブジェクトではありません。"))
        return VerificationResult(False, tuple(errors), (), 0, (), 0.0, 0, 0, 0, 0, None)

    # Check 1: severity は常に FactPack.recommended_severity で Python 確定（不一致の上書き指定は拒否）
    resolved_sev = fact_pack.recommended_severity
    if "severity" in raw_payload and raw_payload["severity"] is not None:
        severity = raw_payload["severity"]
        if severity not in VALID_SEVERITIES:
            errors.append(
                VerificationIssue(
                    "INVALID_SEVERITY",
                    "severity",
                    f"severity は {VALID_SEVERITIES} のいずれかである必要があります（指定値: {severity!r}）。",
                )
            )
        elif SEVERITY_RANK[str(severity)] < SEVERITY_RANK.get(fact_pack.recommended_severity, 0):
            errors.append(
                VerificationIssue(
                    "SEVERITY_DOWNGRADE",
                    "severity",
                    f"Fact Pack の推奨重要度（{fact_pack.recommended_severity}）より安全側（{severity}）へ引き下げることはできません。",
                )
            )
        elif str(severity) != fact_pack.recommended_severity:
            errors.append(
                VerificationIssue(
                    "SEVERITY_MISMATCH",
                    "severity",
                    f"severity は Python 側で確定（{fact_pack.recommended_severity}）するため、異なる値（{severity}）での上書きはできません。",
                )
            )

    all_ref_ids: list[str] = []
    raw_hl = raw_payload.get("headline")
    hl_claim: RenderedClaim | None = None
    if not isinstance(raw_hl, dict):
        errors.append(VerificationIssue("INVALID_HEADLINE", "headline", "headline はオブジェクトである必要があります。"))
    else:
        hl_rendered, hl_fids, hl_evidence = check_text_and_facts(
            field_path="headline.text",
            text=raw_hl.get("text"),
            raw_fact_ids=raw_hl.get("fact_ids"),
            claim_kind=None,
            fact_map=fact_map,
            errors=errors,
            warnings=warnings,
        )
        all_ref_ids.extend(hl_fids)
        hl_claim = RenderedClaim(
            claim_id="headline",
            kind=None,
            template_text=str(raw_hl.get("text") or "").strip(),
            rendered_text=hl_rendered,
            fact_ids=hl_fids,
            evidence_texts=hl_evidence,
        )

    factors, f_refs = _validate_claim_list(
        items=raw_payload.get("factor_candidates"),
        section_name="factor_candidates",
        id_prefix="fc",
        require_kind=True,
        min_items=1,
        max_items=3,
        fact_map=fact_map,
        errors=errors,
        warnings=warnings,
    )
    all_ref_ids.extend(f_refs)

    highlights, h_refs = _validate_claim_list(
        items=raw_payload.get("channel_highlights"),
        section_name="channel_highlights",
        id_prefix="ch",
        require_kind=False,
        min_items=1,
        max_items=3,
        fact_map=fact_map,
        errors=errors,
        warnings=warnings,
    )
    all_ref_ids.extend(h_refs)

    actions, a_refs = _validate_actions(
        actions=raw_payload.get("recommended_actions"),
        fact_pack=fact_pack,
        fact_map=fact_map,
        errors=errors,
        warnings=warnings,
    )
    all_ref_ids.extend(a_refs)

    valid_refs = tuple(dict.fromkeys(fid for fid in all_ref_ids if fid in fact_map))
    if not valid_refs:
        errors.append(VerificationIssue("NO_VALID_FACTS_REFERENCED", "$", "有効な Fact ID が 1 件も参照されていません。"))

    # Check 8: Priority 1 重要事象の 100% 網羅検証 ＆ must_mention カバレッジ集計
    must_ids = [f.fact_id for f in fact_pack.facts if f.must_mention]
    p1_must_ids = [f.fact_id for f in fact_pack.facts if f.priority == 1 and f.must_mention]
    ref_set = set(valid_refs)
    must_total = len(must_ids)
    must_hit = len(set(must_ids) & ref_set)
    p1_total = len(p1_must_ids)
    p1_hit = len(set(p1_must_ids) & ref_set)
    coverage = (must_hit / must_total) if must_total > 0 else 1.0

    required_p1_ids = p1_must_ids[:MAX_NON_ACTION_FACT_SLOTS]
    overflow_p1_ids = p1_must_ids[MAX_NON_ACTION_FACT_SLOTS:]
    missed_p1 = [fid for fid in required_p1_ids if fid not in ref_set]
    if missed_p1:
        errors.append(
            VerificationIssue(
                "MISSING_PRIORITY1_MUST_MENTION",
                "$",
                f"最優先の重要事象（Priority 1）が未参照です: {missed_p1}。いずれかの項目の fact_ids にすべて含めてください。",
            )
        )
    elif overflow_p1_ids and any(fid not in ref_set for fid in overflow_p1_ids):
        missed_overflow = [fid for fid in overflow_p1_ids if fid not in ref_set]
        warnings.append(
            VerificationIssue(
                "PARTIAL_PRIORITY1_OVERFLOW",
                "$",
                f"Priority 1 重要事象が枠上限（{MAX_NON_ACTION_FACT_SLOTS}件）を超過したため一部未参照です: {missed_overflow}",
                severity="warning",
            )
        )
    elif must_total > 0 and must_hit < must_total:
        missed = [fid for fid in must_ids if fid not in ref_set]
        warnings.append(
            VerificationIssue(
                "PARTIAL_MUST_MENTION",
                "$",
                f"一部の重要事象（must_mention）が未参照です: {missed}",
                severity="warning",
            )
        )

    passed = len(errors) == 0 and hl_claim is not None
    rendered_insight = (
        RenderedInsight(
            severity=resolved_sev,
            headline=hl_claim,
            factor_candidates=tuple(factors),
            channel_highlights=tuple(highlights),
            recommended_actions=tuple(actions),
        )
        if passed and hl_claim is not None
        else None
    )
    return VerificationResult(
        passed=passed,
        errors=tuple(errors),
        warnings=tuple(warnings),
        checked_fact_count=len(valid_refs),
        referenced_fact_ids=valid_refs,
        must_mention_coverage=coverage,
        must_mention_total=must_total,
        must_mention_hit=must_hit,
        priority1_must_total=p1_total,
        priority1_must_hit=p1_hit,
        rendered=rendered_insight,
    )
