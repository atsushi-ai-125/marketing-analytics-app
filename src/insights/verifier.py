"""O-2 出力検証チェッカー（Deterministic Verifier）およびプレースホルダー展開。

完全決定論・外部 API 非依存で、LLM（または決定論テンプレート）の Tool Use 出力に対し
全 8 項目の構造的整合性を検証し、{{Fxx}} プレースホルダーを Python 側で安全に展開する。
"""

from __future__ import annotations

import re
from typing import Any
import unicodedata

from src.analytics.constants import ALL_KNOWN_CHANNELS, NON_PAID_CHANNELS
from src.insights.models import (
    CLAIM_KIND_DIAGNOSIS,
    CLAIM_KIND_FACT,
    CLAIM_KIND_HYPOTHESIS,
    FactItem,
    FactPack,
    KIND_DIAGNOSIS,
    KIND_HYPOTHESIS_HINT,
    RenderedAction,
    RenderedClaim,
    RenderedInsight,
    SEVERITY_RANK,
    VALID_CLAIM_KINDS,
    VALID_SEVERITIES,
    VerificationIssue,
    VerificationResult,
)

# プレースホルダー正規表現（有効 ID / 不正構文・余分な波括弧検知）
PLACEHOLDER_RE = re.compile(r"\{\{(F\d{2,3})\}\}")
ANY_BRACE_TOKEN_RE = re.compile(r"\{\{[^}]*\}\}|\{|\}")

# 自由記述への数値混入検知（NFKC 正規化後に適用：数字、漢数字・ゼロ数量、割合・単位・通貨記号）
_NUMERIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("digits", re.compile(r"[0-9]")),
    (
        "kanji_quantity",
        re.compile(
            r"(?:第?(?:[一二三四五六七八九十百千万億〇]+|ゼロ|零)(?:件|人|円|日|週|倍|割|回|社|講座|%|ポイント|位|ヶ月|カ月|か月|年)"
            r"|約[一二三四五六七八九十百千万億〇])"
        ),
    ),
    ("unit_or_currency", re.compile(r"%|(?<![A-Za-z])pt(?![A-Za-z])|ポイント|万円|千円|¥", re.IGNORECASE)),
)

# 強い因果断定の禁止パターン
_CAUSAL_ASSERTION_RE = re.compile(
    r"(?:が原因で確定|が原因と断定|原因と断定|原因で確定|原因は[^。]{0,20}で確定"
    r"|障害が発生した(?!可能性|疑い)|障害が原因(?!の可能性|候補)"
    r"|間違いなく[^。]{0,20}原因|確実に[^。]{0,20}原因|断定でき)"
)
_SENTENCE_SPLIT_RE = re.compile(r"[。！？\n]+")
_EXPLICIT_CAUSE_ASSERTION_RE = re.compile(r"原因は[^。！？\n]{1,40}(?:です|だ|である|でした)$")

# kind == "hypothesis" に要求する控えめ・確認表現
_HYPOTHESIS_HEDGE_RE = re.compile(r"(?:可能性|要因候補|確認|考えられ|示唆|見込み|疑い|切り分け|検証|推測)")

_CPA_RE = re.compile(r"cpa", re.IGNORECASE)
_ALLOWED_NON_AD_CPA_RE = re.compile(r"cpa\s*(?:は|が|の)?\s*対象外", re.IGNORECASE)
_NON_AD_NAMES_RE = re.compile("|".join(re.escape(ch) for ch in NON_PAID_CHANNELS), re.IGNORECASE)

HEADLINE_WARN_LEN = 160
ITEM_WARN_LEN = 220
RESIDUAL_MAX_LEN = 200


def expand_placeholders(text: str, fact_map: dict[str, FactItem]) -> str:
    """本文中の {{Fxx}} を FactItem.rendered_text へ一括展開する。"""
    return PLACEHOLDER_RE.sub(lambda m: fact_map[m.group(1)].rendered_text, text)


def _check_text_and_facts(
    *,
    field_path: str,
    text: Any,
    raw_fact_ids: Any,
    claim_kind: str | None,
    fact_map: dict[str, FactItem],
    errors: list[VerificationIssue],
    warnings: list[VerificationIssue],
    warn_len: int,
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """1 項目の text / fact_ids に対し Check 2〜6 を実行し、(展開文, 宣言ID, 本文引用ID) を返す。"""
    if not isinstance(text, str) or not text.strip():
        errors.append(VerificationIssue("EMPTY_TEXT", field_path, "本文が空または文字列ではありません。"))
        return "", (), ()

    if not isinstance(raw_fact_ids, list) or len(raw_fact_ids) == 0:
        errors.append(VerificationIssue("EMPTY_FACT_IDS", f"{field_path}.fact_ids", "fact_ids は 1 件以上の配列が必要です。"))
        return "", (), ()

    fact_ids: list[str] = []
    seen_ids: set[str] = set()
    for fid in raw_fact_ids:
        if not isinstance(fid, str) or not fid.strip():
            errors.append(VerificationIssue("INVALID_FACT_ID", f"{field_path}.fact_ids", "fact_ids に文字列以外の要素があります。"))
            continue
        if fid in seen_ids:
            errors.append(VerificationIssue("DUPLICATE_FACT_ID", f"{field_path}.fact_ids", f"fact_ids に重複があります: {fid}"))
            continue
        seen_ids.add(fid)
        fact_ids.append(fid)

    # Check 2: プレースホルダー構文・ID 集合一致・未知 ID 禁止
    found_placeholders = PLACEHOLDER_RE.findall(text)
    residual = PLACEHOLDER_RE.sub("", text)
    if ANY_BRACE_TOKEN_RE.search(residual):
        errors.append(
            VerificationIssue(
                "MALFORMED_PLACEHOLDER",
                field_path,
                "不正なプレースホルダー構文が含まれています（{{F01}} 形式のみ許可）。",
            )
        )

    placeholder_set = set(found_placeholders)
    declared_set = set(fact_ids)
    if placeholder_set != declared_set:
        errors.append(
            VerificationIssue(
                "FACT_ID_MISMATCH",
                field_path,
                f"本文のプレースホルダー {sorted(placeholder_set)} と fact_ids {sorted(declared_set)} が一致しません。",
            )
        )

    unknown_ids = sorted((placeholder_set | declared_set) - set(fact_map.keys()))
    if unknown_ids:
        errors.append(
            VerificationIssue(
                "UNKNOWN_FACT_ID",
                field_path,
                f"Fact Pack に存在しない Fact ID が指定されています: {unknown_ids}",
            )
        )

    # Check 3: 自由記述への数値混入禁止（NFKC 正規化で全角英数・記号も統一検査）
    norm_residual = unicodedata.normalize("NFKC", residual)
    for label, pattern in _NUMERIC_PATTERNS:
        match = pattern.search(norm_residual)
        if match:
            errors.append(
                VerificationIssue(
                    "FREE_TEXT_NUMERIC",
                    field_path,
                    f"自由記述部に数値・単位表現（{label}: '{match.group(0)}'）が混入しています。数値は {{{{Fxx}}}} 経由で記載してください。",
                )
            )
            break

    # Check 4: 因果断定の禁止（文単位の明示的原因断定を含む）・kind 整合
    causal_match = _CAUSAL_ASSERTION_RE.search(norm_residual)
    if causal_match:
        errors.append(
            VerificationIssue(
                "CAUSAL_ASSERTION",
                field_path,
                f"因果を断定する表現（'{causal_match.group(0)}'）は禁止されています。",
            )
        )
    else:
        for sent in _SENTENCE_SPLIT_RE.split(norm_residual):
            s = sent.strip()
            if s and _EXPLICIT_CAUSE_ASSERTION_RE.search(s) and not _HYPOTHESIS_HEDGE_RE.search(s):
                errors.append(
                    VerificationIssue(
                        "CAUSAL_ASSERTION",
                        field_path,
                        f"原因を断定する文（'{s}'）は禁止されています。可能性・確認表現にしてください。",
                    )
                )
                break

    valid_facts = [fact_map[fid] for fid in fact_ids if fid in fact_map]
    body_valid_ids = tuple(dict.fromkeys(fid for fid in found_placeholders if fid in fact_map))
    if claim_kind == CLAIM_KIND_HYPOTHESIS and not _HYPOTHESIS_HEDGE_RE.search(norm_residual):
        errors.append(
            VerificationIssue(
                "HYPOTHESIS_MISSING_HEDGE",
                field_path,
                "kind='hypothesis' の項目には「可能性」「要因候補」「確認」などの控えめな仮説・確認表現を含めてください。",
            )
        )
    if claim_kind == CLAIM_KIND_DIAGNOSIS and valid_facts:
        if not any(f.kind == KIND_DIAGNOSIS for f in valid_facts):
            errors.append(
                VerificationIssue(
                    "DIAGNOSIS_KIND_MISMATCH",
                    field_path,
                    "kind='diagnosis' は Python 診断ファクト（kind='diagnosis'）を少なくとも 1 件参照する必要があります。",
                )
            )
    if claim_kind == CLAIM_KIND_FACT and valid_facts:
        if all(f.kind == KIND_HYPOTHESIS_HINT for f in valid_facts):
            errors.append(
                VerificationIssue(
                    "FACT_KIND_MISMATCH",
                    field_path,
                    "確認ポイント（hypothesis_hint）のみを参照して kind='fact' と断定することはできません。",
                )
            )

    # チャネル入れ替え検知: NFKC + casefold 正規化で大小文字差を含め別チャネル名混入をブロック
    if valid_facts:
        residual_cf = norm_residual.casefold()
        fact_texts_cf = [
            (
                unicodedata.normalize("NFKC", f.scope_label).casefold(),
                unicodedata.normalize("NFKC", f.rendered_text).casefold(),
            )
            for f in valid_facts
        ]
        for ch_name in ALL_KNOWN_CHANNELS:
            ch_cf = ch_name.casefold()
            if ch_cf in residual_cf and not any((ch_cf in sc) or (ch_cf in rt) for sc, rt in fact_texts_cf):
                errors.append(
                    VerificationIssue(
                        "CHANNEL_SWAP",
                        field_path,
                        f"参照 Fact に含まれないチャネル名（'{ch_name}'）が自由記述に混入しています。",
                    )
                )
                break

    # Check 5: 非広告チャネル CPA 禁止（許可表現「CPA対象外」のみ除去し、残余の CPA 言及を検出）
    mentions_non_ad = any(f.non_ad_channel for f in valid_facts) or bool(_NON_AD_NAMES_RE.search(norm_residual))
    if mentions_non_ad:
        residual_without_allowed = _ALLOWED_NON_AD_CPA_RE.sub("", norm_residual)
        if _CPA_RE.search(residual_without_allowed):
            errors.append(
                VerificationIssue(
                    "NON_AD_CHANNEL_CPA",
                    field_path,
                    "非広告チャネルに対して「CPA対象外」以外の CPA 言及は禁止されています。",
                )
            )

    # 未知 ID がある場合は展開不可
    if unknown_ids or placeholder_set != declared_set:
        return "", tuple(fact_ids), body_valid_ids

    rendered = expand_placeholders(text, fact_map)

    # Check 6: 推定値ラベル保持（is_estimate=True の各 Fact 自体に【推定】/【推定値】があるか厳密確認）
    for f in valid_facts:
        if f.is_estimate and not ("【推定】" in f.rendered_text or "【推定値】" in f.rendered_text):
            errors.append(
                VerificationIssue(
                    "MISSING_ESTIMATE_LABEL",
                    field_path,
                    f"推定値ファクト {f.fact_id} の展開テキストに「【推定】」または「【推定値】」ラベルがありません。",
                )
            )

    # 文字数チェック（自由記述部の過剰長文はエラー、展開後全体の目安超過は警告）
    if len(residual.strip()) > RESIDUAL_MAX_LEN:
        errors.append(
            VerificationIssue(
                "RESIDUAL_TOO_LONG",
                field_path,
                f"自由記述部が上限（{RESIDUAL_MAX_LEN}文字）を超過しています（{len(residual.strip())}文字）。",
            )
        )
    if len(rendered) > warn_len:
        warnings.append(
            VerificationIssue(
                "TEXT_LEN_WARNING",
                field_path,
                f"展開後テキストが推奨文字数目安（{warn_len}文字）を超えています（{len(rendered)}文字）。",
                severity="warning",
            )
        )

    return rendered, tuple(fact_ids), body_valid_ids


def _validate_claim_list(
    *,
    items: Any,
    section_name: str,
    require_kind: bool,
    min_items: int,
    max_items: int,
    fact_map: dict[str, FactItem],
    errors: list[VerificationIssue],
    warnings: list[VerificationIssue],
) -> tuple[list[RenderedClaim], list[str]]:
    """factor_candidates / channel_highlights 配列を検証・展開する。"""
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
    seen_claim_ids: set[str] = set()
    for idx, item in enumerate(items):
        path = f"{section_name}[{idx}]"
        if not isinstance(item, dict):
            errors.append(VerificationIssue("INVALID_ITEM_TYPE", path, "オブジェクト形式である必要があります。"))
            continue
        cid = item.get("claim_id")
        if not isinstance(cid, str) or not cid.strip():
            errors.append(VerificationIssue("MISSING_CLAIM_ID", f"{path}.claim_id", "claim_id は非空文字列が必要です。"))
            cid = f"{section_name}_{idx}"
        elif cid in seen_claim_ids:
            errors.append(VerificationIssue("DUPLICATE_CLAIM_ID", f"{path}.claim_id", f"claim_id が重複しています: {cid}"))
        else:
            seen_claim_ids.add(cid)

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

        rendered_text, fids, body_fids = _check_text_and_facts(
            field_path=f"{path}.text",
            text=item.get("text"),
            raw_fact_ids=item.get("fact_ids"),
            claim_kind=kind,
            fact_map=fact_map,
            errors=errors,
            warnings=warnings,
            warn_len=ITEM_WARN_LEN,
        )
        ref_ids.extend(body_fids)
        rendered_claims.append(
            RenderedClaim(
                claim_id=str(cid),
                kind=kind,
                template_text=str(item.get("text") or ""),
                rendered_text=rendered_text,
                fact_ids=fids,
            )
        )
    return rendered_claims, ref_ids


def _validate_actions(
    *,
    actions: Any,
    fact_pack: FactPack,
    fact_map: dict[str, FactItem],
    errors: list[VerificationIssue],
    warnings: list[VerificationIssue],
) -> tuple[list[RenderedAction], list[str]]:
    """recommended_actions を検証・許可遷移突合・展開する（Check 7）。"""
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

        reason_rendered, fids, body_fids = _check_text_and_facts(
            field_path=f"{path}.reason_text",
            text=act.get("reason_text"),
            raw_fact_ids=act.get("fact_ids"),
            claim_kind=None,
            fact_map=fact_map,
            errors=errors,
            warnings=warnings,
            warn_len=ITEM_WARN_LEN,
        )
        ref_ids.extend(body_fids)
        if not valid_tid:
            continue
        tr = trans_map[tid]
        rendered_actions.append(
            RenderedAction(
                transition_id=tr.transition_id,
                page_key=tr.page_key,
                label=tr.label,
                term_id=tr.term_id,
                start_date=tr.start_date,
                end_date=tr.end_date,
                channels=tr.channels,
                reason_template=str(act.get("reason_text") or ""),
                reason_text=reason_rendered,
                fact_ids=fids,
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
        return VerificationResult(False, tuple(errors), (), 0, (), 0.0, 0, 0, None)

    if not isinstance(raw_payload, dict):
        errors.append(VerificationIssue("INVALID_PAYLOAD", "$", "出力ペイロードが JSON オブジェクトではありません。"))
        return VerificationResult(False, tuple(errors), (), 0, (), 0.0, 0, 0, None)

    # Check 1: severity と重要度引き下げチェック
    severity = raw_payload.get("severity")
    if severity not in VALID_SEVERITIES:
        errors.append(
            VerificationIssue(
                "INVALID_SEVERITY",
                "severity",
                f"severity は {VALID_SEVERITIES} のいずれかである必要があります（指定値: {severity!r}）。",
            )
        )
        resolved_sev = fact_pack.recommended_severity
    else:
        resolved_sev = str(severity)
        if SEVERITY_RANK[resolved_sev] < SEVERITY_RANK.get(fact_pack.recommended_severity, 0):
            errors.append(
                VerificationIssue(
                    "SEVERITY_DOWNGRADE",
                    "severity",
                    f"Fact Pack の推奨重要度（{fact_pack.recommended_severity}）より安全側（{resolved_sev}）へ引き下げることはできません。",
                )
            )

    # Check 1-6: headline
    all_ref_ids: list[str] = []
    raw_hl = raw_payload.get("headline")
    hl_claim: RenderedClaim | None = None
    if not isinstance(raw_hl, dict):
        errors.append(VerificationIssue("INVALID_HEADLINE", "headline", "headline はオブジェクトである必要があります。"))
    else:
        hl_rendered, hl_fids, hl_body_fids = _check_text_and_facts(
            field_path="headline.text",
            text=raw_hl.get("text"),
            raw_fact_ids=raw_hl.get("fact_ids"),
            claim_kind=None,
            fact_map=fact_map,
            errors=errors,
            warnings=warnings,
            warn_len=HEADLINE_WARN_LEN,
        )
        all_ref_ids.extend(hl_body_fids)
        hl_claim = RenderedClaim(
            claim_id="headline",
            kind=None,
            template_text=str(raw_hl.get("text") or ""),
            rendered_text=hl_rendered,
            fact_ids=hl_fids,
        )

    factors, f_refs = _validate_claim_list(
        items=raw_payload.get("factor_candidates"),
        section_name="factor_candidates",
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

    # 全体参照 ID（有効 ID の重複排除・出現順保持）
    valid_refs = tuple(dict.fromkeys(fid for fid in all_ref_ids if fid in fact_map))
    if not valid_refs:
        errors.append(VerificationIssue("NO_VALID_FACTS_REFERENCED", "$", "有効な Fact ID が 1 件も参照されていません。"))

    # Check 8: must_mention カバレッジ＆Priority 1 重要事象省略検知
    must_ids = [f.fact_id for f in fact_pack.facts if f.must_mention]
    p1_must_ids = [f.fact_id for f in fact_pack.facts if f.priority == 1 and f.must_mention]
    ref_set = set(valid_refs)
    must_total = len(must_ids)
    must_hit = len(set(must_ids) & ref_set)
    coverage = (must_hit / must_total) if must_total > 0 else 1.0

    if p1_must_ids and not (set(p1_must_ids) & ref_set):
        errors.append(
            VerificationIssue(
                "MISSING_PRIORITY1_MUST_MENTION",
                "$",
                f"最優先の重要事象（Priority 1: {p1_must_ids}）が 1 件も参照されていません。",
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
        rendered=rendered_insight,
    )
