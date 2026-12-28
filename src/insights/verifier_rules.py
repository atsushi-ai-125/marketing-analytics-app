"""O-2 出力検証チェッカーの項目単位ルール（Check 2〜6）および構造分離結合ユーティリティ。"""

from __future__ import annotations

import re
from typing import Any
import unicodedata

from src.analytics.constants import ALL_KNOWN_CHANNELS, NON_PAID_CHANNELS
from src.insights.models import (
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
    KIND_DIAGNOSIS,
    KIND_HYPOTHESIS_HINT,
    PAGE_KEY_ALERTS,
    PAGE_KEY_COMPARISON,
    PAGE_KEY_DASHBOARD,
    PAGE_KEY_FORECAST,
    PAGE_KEY_FUNNEL,
    PAGE_KEY_IMPORT,
    VerificationIssue,
)

# 構造分離方式では本文への波括弧・プレースホルダー混入を禁止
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

# 日本語チャネル別名マッピング（1-shot 例を含む日本語表現での入れ替え・非広告 CPA 違反を検知）
CHANNEL_JP_ALIASES: dict[str, tuple[str, ...]] = {
    "Organic Search": ("自然検索", "オーガニック検索", "オーガニック"),
    "Paid Search": ("有料検索", "検索広告", "リスティング広告"),
    "Paid Social": ("有料SNS", "SNS広告", "有料ソーシャル"),
    "Direct": ("直接流入", "ダイレクト"),
    "Referral": ("参照流入", "リファラル"),
    "Email": ("メール流入", "メルマガ"),
}

_CPA_RE = re.compile(r"(?:cpa|顧客獲得単価|獲得単価)", re.IGNORECASE)
_ALLOWED_NON_AD_CPA_RE = re.compile(r"(?:cpa|顧客獲得単価|獲得単価)\s*(?:は|が|の)?\s*対象外", re.IGNORECASE)

_NON_AD_TOKENS: list[str] = list(NON_PAID_CHANNELS)
for _non_ad_ch in NON_PAID_CHANNELS:
    _NON_AD_TOKENS.extend(CHANNEL_JP_ALIASES.get(_non_ad_ch, ()))
_NON_AD_NAMES_RE = re.compile("|".join(re.escape(tok) for tok in _NON_AD_TOKENS), re.IGNORECASE)

# 遷移先ページと根拠ファクトカテゴリの整合ルール
PAGE_ALLOWED_CATEGORIES: dict[str, frozenset[str]] = {
    PAGE_KEY_DASHBOARD: frozenset({CATEGORY_AD_CPA, CATEGORY_CHANNEL_WOW, CATEGORY_PROGRESS, CATEGORY_ALERT, CATEGORY_DATA_QUALITY}),
    PAGE_KEY_FUNNEL: frozenset({CATEGORY_FUNNEL, CATEGORY_CHANNEL_WOW, CATEGORY_PROGRESS, CATEGORY_ALERT}),
    PAGE_KEY_FORECAST: frozenset({CATEGORY_FORECAST, CATEGORY_PROGRESS, CATEGORY_ALERT}),
    PAGE_KEY_COMPARISON: frozenset({CATEGORY_COMPARISON, CATEGORY_PROGRESS, CATEGORY_FUNNEL, CATEGORY_CHANNEL_WOW}),
    PAGE_KEY_ALERTS: frozenset({CATEGORY_ALERT, CATEGORY_PROGRESS, CATEGORY_FORECAST, CATEGORY_FUNNEL, CATEGORY_AD_CPA, CATEGORY_DATA_QUALITY}),
    PAGE_KEY_IMPORT: frozenset({CATEGORY_DATA_QUALITY}),
}

SUMMARY_WARN_LEN = 110
SUMMARY_MAX_LEN = 180
MAX_FACTS_PER_ITEM = 3
# 非アクション3セクション（headline 1 + factor 3 + channel 3）の理論最大収容枠
MAX_NON_ACTION_FACT_SLOTS = MAX_FACTS_PER_ITEM * (1 + 3 + 3)


def compose_rendered_text(summary_text: str, evidence_texts: tuple[str, ...]) -> str:
    """要約コメントと根拠ファクト群を句点・区切り記号つきで安全に結合する。"""
    lead = summary_text.strip()
    if lead and lead[-1] not in ("。", "！", "？"):
        lead = f"{lead}。"
    if not evidence_texts:
        return lead
    joined_evidence = " ／ ".join(evidence_texts)
    return f"{lead}［根拠］{joined_evidence}"


def _extract_valid_fact_ids(
    *,
    field_path: str,
    raw_fact_ids: Any,
    fact_map: dict[str, FactItem],
    errors: list[VerificationIssue],
) -> tuple[list[str], list[str]]:
    """fact_ids 配列を検証し、(重複除去済み宣言ID, 未知ID) を返す。"""
    if not isinstance(raw_fact_ids, list) or len(raw_fact_ids) == 0:
        errors.append(VerificationIssue("EMPTY_FACT_IDS", f"{field_path}.fact_ids", "fact_ids は 1 件以上の配列が必要です。"))
        return [], []

    if len(raw_fact_ids) > MAX_FACTS_PER_ITEM:
        errors.append(
            VerificationIssue(
                "TOO_MANY_FACT_IDS",
                f"{field_path}.fact_ids",
                f"1 項目あたりの fact_ids は最大 {MAX_FACTS_PER_ITEM} 件までです（指定: {len(raw_fact_ids)} 件）。",
            )
        )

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

    unknown_ids = sorted(set(fact_ids) - set(fact_map.keys()))
    if unknown_ids:
        errors.append(
            VerificationIssue(
                "UNKNOWN_FACT_ID",
                f"{field_path}.fact_ids",
                f"Fact Pack に存在しない Fact ID が指定されています: {unknown_ids}",
            )
        )
    return fact_ids, unknown_ids


def _check_channel_swap(
    *,
    field_path: str,
    text_cf: str,
    valid_facts: list[FactItem],
    errors: list[VerificationIssue],
) -> None:
    """英語正規チャネル名および日本語別名の両方で、参照外チャネル混入を検知する。"""
    fact_texts_cf = [
        (
            unicodedata.normalize("NFKC", f.scope_label).casefold(),
            unicodedata.normalize("NFKC", f.rendered_text).casefold(),
        )
        for f in valid_facts
    ]
    for ch_name in ALL_KNOWN_CHANNELS:
        aliases_cf = [ch_name.casefold(), *(a.casefold() for a in CHANNEL_JP_ALIASES.get(ch_name, ()))]
        matched_alias = next((tok for tok in aliases_cf if tok in text_cf), None)
        if matched_alias is None:
            continue
        in_facts = any(
            any((tok in sc) or (tok in rt) for tok in aliases_cf)
            for sc, rt in fact_texts_cf
        )
        if not in_facts:
            errors.append(
                VerificationIssue(
                    "CHANNEL_SWAP",
                    field_path,
                    f"参照 Fact に含まれないチャネル名（'{matched_alias}' / {ch_name}）が本文に混入しています。",
                )
            )
            return


def check_text_and_facts(
    *,
    field_path: str,
    text: Any,
    raw_fact_ids: Any,
    claim_kind: str | None,
    fact_map: dict[str, FactItem],
    errors: list[VerificationIssue],
    warnings: list[VerificationIssue],
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """1 項目の text / fact_ids を独立に全検査し、(結合テキスト, 有効宣言ID, 根拠テキスト群) を返す。"""
    fact_ids, unknown_ids = _extract_valid_fact_ids(
        field_path=field_path,
        raw_fact_ids=raw_fact_ids,
        fact_map=fact_map,
        errors=errors,
    )
    valid_facts = [fact_map[fid] for fid in fact_ids if fid in fact_map]
    valid_ids = tuple(f.fact_id for f in valid_facts)

    if not isinstance(text, str) or not text.strip():
        errors.append(VerificationIssue("EMPTY_TEXT", field_path, "本文が空または文字列ではありません。"))
        return "", valid_ids, ()

    # Check 2: 本文への波括弧・プレースホルダー混入禁止（fact_ids が空でも独立検査）
    if ANY_BRACE_TOKEN_RE.search(text):
        errors.append(
            VerificationIssue(
                "MALFORMED_PLACEHOLDER",
                field_path,
                "本文に {{F01}} のようなプレースホルダーや波括弧を書かず、ID は fact_ids 配列のみに指定してください。",
            )
        )

    # Check 3: 自由記述への数値混入禁止（NFKC 正規化で全角英数・丸数字・記号も統一検査）
    norm_text = unicodedata.normalize("NFKC", text)
    for label, pattern in _NUMERIC_PATTERNS:
        match = pattern.search(norm_text)
        if match:
            errors.append(
                VerificationIssue(
                    "FREE_TEXT_NUMERIC",
                    field_path,
                    f"本文に数値・期間・ID・単位表現（{label}: '{match.group(0)}'）が混入しています。数値や期間・講座IDは本文に書かず fact_ids のみで根拠を指定してください。",
                )
            )
            break

    # Check 4: 因果断定の禁止（文単位の明示的原因断定を含む）・kind 整合
    causal_match = _CAUSAL_ASSERTION_RE.search(norm_text)
    if causal_match:
        errors.append(
            VerificationIssue(
                "CAUSAL_ASSERTION",
                field_path,
                f"因果を断定する表現（'{causal_match.group(0)}'）は禁止されています。",
            )
        )
    else:
        for sent in _SENTENCE_SPLIT_RE.split(norm_text):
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

    if claim_kind == CLAIM_KIND_HYPOTHESIS and not _HYPOTHESIS_HEDGE_RE.search(norm_text):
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

    if valid_facts:
        _check_channel_swap(
            field_path=field_path,
            text_cf=norm_text.casefold(),
            valid_facts=valid_facts,
            errors=errors,
        )

    # Check 5: 非広告チャネル CPA / 獲得単価禁止（日本語別名・獲得単価も含め検査）
    mentions_non_ad = any(f.non_ad_channel for f in valid_facts) or bool(_NON_AD_NAMES_RE.search(norm_text))
    if mentions_non_ad:
        without_allowed = _ALLOWED_NON_AD_CPA_RE.sub("", norm_text)
        if _CPA_RE.search(without_allowed):
            errors.append(
                VerificationIssue(
                    "NON_AD_CHANNEL_CPA",
                    field_path,
                    "非広告チャネルに対して「CPA対象外」「獲得単価対象外」以外の CPA・獲得単価言及は禁止されています。",
                )
            )

    # Check 6: 推定値ラベル保持
    for f in valid_facts:
        if f.is_estimate and not ("【推定】" in f.rendered_text or "【推定値】" in f.rendered_text):
            errors.append(
                VerificationIssue(
                    "MISSING_ESTIMATE_LABEL",
                    field_path,
                    f"推定値ファクト {f.fact_id} の根拠テキストに「【推定】」または「【推定値】」ラベルがありません。",
                )
            )

    # 文字数チェック
    stripped_len = len(text.strip())
    if stripped_len > SUMMARY_MAX_LEN:
        errors.append(
            VerificationIssue(
                "RESIDUAL_TOO_LONG",
                field_path,
                f"要約コメントが上限（{SUMMARY_MAX_LEN}文字）を超過しています（{stripped_len}文字）。",
            )
        )
    elif stripped_len > SUMMARY_WARN_LEN:
        warnings.append(
            VerificationIssue(
                "TEXT_LEN_WARNING",
                field_path,
                f"要約コメントが推奨目安（{SUMMARY_WARN_LEN}文字）を超えています（{stripped_len}文字）。",
                severity="warning",
            )
        )

    if unknown_ids or not valid_facts:
        return "", valid_ids, ()

    evidence_texts = tuple(f.rendered_text for f in valid_facts)
    rendered = compose_rendered_text(text, evidence_texts)
    return rendered, valid_ids, evidence_texts
