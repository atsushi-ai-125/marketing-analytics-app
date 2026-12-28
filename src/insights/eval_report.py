"""O-2 オフライン評価レポート集計・Markdown / JSON 整形モジュール。

cli.py から集計・出力責務を分離し、初回/最終試行別の遅延・トークン・重大違反、
Priority 1 再現率、棄却 LLM 出力のローカル記録を正確に集計・整形する。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from src.insights.models import (
    DEFAULT_BEDROCK_MODEL_ID,
    DETERMINISTIC_MODEL_ID,
    FactPack,
    GENERATION_MODE_TEMPLATE,
    InsightGenerationResult,
    NOVA_MICRO_MODEL_ID,
)

# Amazon Bedrock オンデマンド参考単価（USD / 1,000 トークン、us-east-1 公開目安）
_MODEL_PRICING_PER_1K_USD: dict[str, tuple[float, float]] = {
    DEFAULT_BEDROCK_MODEL_ID: (0.00006, 0.00024),  # Nova Lite: $0.06/1M in, $0.24/1M out
    NOVA_MICRO_MODEL_ID: (0.000035, 0.00014),      # Nova Micro: $0.035/1M in, $0.14/1M out
    DETERMINISTIC_MODEL_ID: (0.0, 0.0),
}

_SEVERE_ERROR_CODES = frozenset(
    {
        "FREE_TEXT_NUMERIC",
        "UNKNOWN_FACT_ID",
        "CHANNEL_SWAP",
        "CAUSAL_ASSERTION",
        "NON_AD_CHANNEL_CPA",
    }
)
_NUMERIC_ERROR_CODES = frozenset(
    {
        "FREE_TEXT_NUMERIC",
        "UNKNOWN_FACT_ID",
        "MALFORMED_PLACEHOLDER",
        "CHANNEL_SWAP",
        "EMPTY_TEXT",
        "EMPTY_FACT_IDS",
        "INVALID_FACT_ID",
        "INVALID_ITEM_TYPE",
        "INVALID_ACTION_TYPE",
    }
)
_STRUCTURE_ERROR_CODES = frozenset(
    {
        "INVALID_PAYLOAD",
        "INVALID_SEVERITY",
        "SEVERITY_DOWNGRADE",
        "SEVERITY_MISMATCH",
        "INVALID_HEADLINE",
        "INVALID_LIST_LENGTH",
        "INVALID_ACTIONS_LENGTH",
        "INVALID_ITEM_TYPE",
        "INVALID_CLAIM_KIND",
        "INVALID_ACTION_TYPE",
        "EMPTY_TEXT",
        "EMPTY_FACT_IDS",
        "TOO_MANY_FACT_IDS",
        "INVALID_FACT_ID",
        "DUPLICATE_FACT_ID",
    }
)
_TRANSITION_ERROR_CODES = frozenset(
    {
        "INVALID_TRANSITION_ID",
        "DUPLICATE_TRANSITION_ID",
        "TRANSITION_TERM_MISMATCH",
        "TRANSITION_CATEGORY_MISMATCH",
        "INVALID_ACTION_TYPE",
        "EMPTY_TEXT",
        "EMPTY_FACT_IDS",
    }
)


@dataclass(frozen=True)
class ModelEvalSummary:
    """1 方式（テンプレートまたは Bedrock モデル）の評価サマリー。"""

    method_name: str
    is_llm: bool
    total_runs: int
    evaluated_runs: int
    unverified_runs: int
    numeric_consistency_rate: float | None
    estimate_label_rate: float | None
    first_attempt_severe_error_count: int
    severe_error_count: int
    priority1_recall: float | None
    must_mention_recall: float | None
    required_structure_rate: float
    transition_validity_rate: float | None
    first_pass_rate: float
    final_pass_rate: float
    fallback_rate: float
    first_attempt_avg_latency_ms: float
    avg_latency_ms: float
    max_latency_ms: int
    first_attempt_avg_input_tokens: float
    first_attempt_avg_output_tokens: float
    avg_input_tokens: float
    avg_output_tokens: float
    est_cost_per_call_usd: float | None
    est_monthly_cost_usd: float | None


def estimate_cost_usd(model_id: str, input_tokens: float, output_tokens: float) -> float | None:
    """単価登録済みモデルの USD 試算コストを返す（未登録モデルは None）。"""
    pricing = _MODEL_PRICING_PER_1K_USD.get(model_id)
    if pricing is None:
        return None
    in_price, out_price = pricing
    return (input_tokens / 1000.0) * in_price + (output_tokens / 1000.0) * out_price


def _extract_claim_entries(
    payload: dict[str, Any],
    fact_pack: FactPack,
) -> tuple[list[tuple[str, bool]], int]:
    """ペイロードから (主張 field_path, 推定 Fact 参照有無) 一覧と推奨アクション件数を抽出する。"""
    fact_map = fact_pack.fact_map
    entries: list[tuple[str, bool]] = []

    def _has_est(fids_val: Any) -> bool:
        if not isinstance(fids_val, list):
            return False
        return any(fact_map[fid].is_estimate for fid in fids_val if isinstance(fid, str) and fid in fact_map)

    hl = payload.get("headline")
    if isinstance(hl, dict):
        entries.append(("headline.text", _has_est(hl.get("fact_ids"))))
    else:
        entries.append(("headline", False))

    for sec in ("factor_candidates", "channel_highlights"):
        items = payload.get(sec)
        if isinstance(items, list):
            for idx, it in enumerate(items):
                if isinstance(it, dict):
                    entries.append((f"{sec}[{idx}].text", _has_est(it.get("fact_ids"))))
                else:
                    entries.append((f"{sec}[{idx}]", False))

    actions = payload.get("recommended_actions")
    act_count = 0
    if isinstance(actions, list):
        act_count = len(actions)
        for idx, act in enumerate(actions):
            if isinstance(act, dict):
                entries.append((f"recommended_actions[{idx}].reason_text", _has_est(act.get("fact_ids"))))
            else:
                entries.append((f"recommended_actions[{idx}]", False))
    return entries, act_count


def summarize_method_runs(
    method_name: str,
    is_llm: bool,
    results: list[InsightGenerationResult],
    scope_count: int,
) -> ModelEvalSummary:
    """1 方式の全実行結果から定量指標を集計する。"""
    n = len(results)
    if n == 0:
        return ModelEvalSummary(
            method_name, is_llm, 0, 0, 0, None, None, 0, 0, None, None, 0.0, None,
            0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, None, None,
        )

    native_ok_cnt = sum(1 for r in results if (r.llm_passed if is_llm else r.verification.passed))
    first_pass_cnt = sum(1 for r in results if (r.first_pass_succeeded if is_llm else r.verification.passed))
    fallback_cnt = sum(1 for r in results if is_llm and r.generation_mode == GENERATION_MODE_TEMPLATE)

    eval_runs = unverified_runs = struct_ok_runs = 0
    claims_total = claims_num_ok = 0
    est_total = est_ok = 0
    p1_total_sum = p1_hit_sum = 0
    must_total_sum = must_hit_sum = 0
    trans_total = trans_ok = 0
    first_severe_cnt = 0
    final_severe_cnt = 0

    for r in results:
        first_ver = r.first_attempt_verification if is_llm else r.verification
        if first_ver is not None:
            first_severe_cnt += sum(1 for e in first_ver.errors if e.code in _SEVERE_ERROR_CODES)

        eval_payload = r.llm_payload if is_llm else r.summary_payload
        eval_ver = r.llm_verification if is_llm else r.verification
        if eval_ver is None or not isinstance(eval_payload, dict):
            unverified_runs += 1
            continue
        eval_runs += 1

        errs = eval_ver.errors
        err_codes = {e.code for e in errs}
        final_severe_cnt += sum(1 for e in errs if e.code in _SEVERE_ERROR_CODES)
        if not (err_codes & _STRUCTURE_ERROR_CODES):
            struct_ok_runs += 1

        p1_total_sum += eval_ver.priority1_must_total
        p1_hit_sum += eval_ver.priority1_must_hit
        must_total_sum += eval_ver.must_mention_total
        must_hit_sum += eval_ver.must_mention_hit

        entries, act_count = _extract_claim_entries(eval_payload, r.fact_pack)
        for path, is_est in entries:
            claims_total += 1
            path_codes = {
                e.code for e in errs if e.field_path == path or e.field_path == f"{path}.fact_ids"
            }
            if not (path_codes & _NUMERIC_ERROR_CODES):
                claims_num_ok += 1
            if is_est:
                est_total += 1
                if "MISSING_ESTIMATE_LABEL" not in path_codes:
                    est_ok += 1

        has_allowed = len(r.fact_pack.allowed_transitions) > 0
        if act_count == 0 and has_allowed:
            trans_total += 1
        elif act_count > 0:
            for idx in range(act_count):
                trans_total += 1
                t_paths = {
                    f"recommended_actions[{idx}]",
                    f"recommended_actions[{idx}].transition_id",
                    f"recommended_actions[{idx}].fact_ids",
                    f"recommended_actions[{idx}].reason_text",
                    f"recommended_actions[{idx}].reason_text.fact_ids",
                }
                t_bad = any(e.field_path in t_paths and e.code in _TRANSITION_ERROR_CODES for e in errs)
                if not t_bad:
                    trans_ok += 1

    first_avg_lat = sum(r.first_attempt_latency_ms for r in results) / n
    avg_lat = sum(r.latency_ms for r in results) / n
    max_lat = max(r.latency_ms for r in results)
    first_avg_in = sum(r.first_attempt_input_tokens for r in results) / n
    first_avg_out = sum(r.first_attempt_output_tokens for r in results) / n
    avg_in = sum(r.input_tokens for r in results) / n
    avg_out = sum(r.output_tokens for r in results) / n
    cost_call = estimate_cost_usd(method_name, avg_in, avg_out)
    est_monthly = (cost_call * max(scope_count, 1) * 30.0) if cost_call is not None else None

    return ModelEvalSummary(
        method_name=method_name,
        is_llm=is_llm,
        total_runs=n,
        evaluated_runs=eval_runs,
        unverified_runs=unverified_runs,
        numeric_consistency_rate=(claims_num_ok / claims_total) if claims_total > 0 else None,
        estimate_label_rate=(est_ok / est_total) if est_total > 0 else None,
        first_attempt_severe_error_count=first_severe_cnt,
        severe_error_count=final_severe_cnt,
        priority1_recall=(p1_hit_sum / p1_total_sum) if p1_total_sum > 0 else None,
        must_mention_recall=(must_hit_sum / must_total_sum) if must_total_sum > 0 else None,
        required_structure_rate=struct_ok_runs / n,
        transition_validity_rate=(trans_ok / trans_total) if trans_total > 0 else None,
        first_pass_rate=first_pass_cnt / n,
        final_pass_rate=native_ok_cnt / n,
        fallback_rate=fallback_cnt / n,
        first_attempt_avg_latency_ms=first_avg_lat,
        avg_latency_ms=avg_lat,
        max_latency_ms=max_lat,
        first_attempt_avg_input_tokens=first_avg_in,
        first_attempt_avg_output_tokens=first_avg_out,
        avg_input_tokens=avg_in,
        avg_output_tokens=avg_out,
        est_cost_per_call_usd=cost_call,
        est_monthly_cost_usd=est_monthly,
    )


def _fmt_rate(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "—"


def _fmt_cost(val: float | None) -> str:
    return f"${val:.4f}" if val is not None else "—（単価未登録）"


def format_evaluation_markdown(
    fact_packs: Sequence[FactPack],
    summaries: Sequence[ModelEvalSummary],
    results_by_method: dict[str, list[InsightGenerationResult]],
) -> str:
    """方式比較評価レポート（定量比較表＋構造分離サンプル並置）を Markdown 整形する。"""
    ref_date = fact_packs[0].reference_date if fact_packs else "—"
    lines = [
        "# O-2 インサイト要約 3 方式比較評価レポート",
        "",
        f"- 基準日: `{ref_date}`",
        f"- 対象 Fact Pack 数: {len(fact_packs)} 件（{', '.join(p.scope_key for p in fact_packs)}）",
        "",
        "## 1. 方式別 定量比較",
        "",
        "> ※ Bedrock モデルの初回/最終合格率からはテンプレート移行件数を除外し、数値整合・推定ラベル・P1/重要事象再現率・遷移妥当性は最終 LLM 試行の各要素から集計しています（対象 0 件・単価未登録は `—`）。重大違反(初回/最終)は、初回試行および最終試行（棄却されテンプレート移行した最終出力を含む）で Verifier が検知した件数を分離表示しています。",
        "",
        "| 方式 / モデル | 試行(済/未) | 数値整合 | 推定ラベル | 重大違反(初回/最終) | P1再現率 | 重要再現率 | 構造充足 | 遷移妥当 | 初回合格 | 最終合格 | 移行率 | 遅延ms(初回/総/最大) | トークン(初回in/総in/総out) | 月額試算 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| `{s.method_name}` | {s.total_runs} ({s.evaluated_runs}/{s.unverified_runs}) "
            f"| {_fmt_rate(s.numeric_consistency_rate)} | {_fmt_rate(s.estimate_label_rate)} "
            f"| {s.first_attempt_severe_error_count} / {s.severe_error_count} "
            f"| {_fmt_rate(s.priority1_recall)} | {_fmt_rate(s.must_mention_recall)} "
            f"| {_fmt_rate(s.required_structure_rate)} | {_fmt_rate(s.transition_validity_rate)} "
            f"| {_fmt_rate(s.first_pass_rate)} | {_fmt_rate(s.final_pass_rate)} "
            f"| {_fmt_rate(s.fallback_rate)} "
            f"| {s.first_attempt_avg_latency_ms:.0f} / {s.avg_latency_ms:.0f} / {s.max_latency_ms} "
            f"| {s.first_attempt_avg_input_tokens:.0f} / {s.avg_input_tokens:.0f} / {s.avg_output_tokens:.0f} "
            f"| {_fmt_cost(s.est_monthly_cost_usd)} |"
        )

    lines.extend(["", "## 2. 同一 Fact Pack に対する出力サンプル比較（初回実行分）", ""])
    for idx, pack in enumerate(fact_packs):
        lines.append(f"### {pack.scope_title}（`{pack.scope_key}` / hash `{pack.fact_pack_hash}`）")
        lines.append("")
        for method_name, rlist in results_by_method.items():
            if idx >= len(rlist):
                continue
            r = rlist[idx]
            mode_tag = f"{r.generation_mode}" + (f" / reason={r.fallback_reason}" if r.fallback_reason else "")
            lines.append(
                f"- **`{method_name}`** (`{mode_tag}`, {r.latency_ms}ms [1st {r.first_attempt_latency_ms}ms], retry={r.retry_count})"
            )
            if r.verification.rendered is not None:
                rd = r.verification.rendered
                lines.append(f"  - **結論**: {rd.headline.template_text}")
                for ev in rd.headline.evidence_texts:
                    lines.append(f"    - 根拠: {ev}")
                for fc in rd.factor_candidates:
                    lines.append(f"  - **要因[{fc.kind}]**: {fc.template_text}")
                    for ev in fc.evidence_texts:
                        lines.append(f"    - 根拠: {ev}")
                for ch in rd.channel_highlights:
                    lines.append(f"  - **チャネル**: {ch.template_text}")
                    for ev in ch.evidence_texts:
                        lines.append(f"    - 根拠: {ev}")
                for act in rd.recommended_actions:
                    lines.append(f"  - **推奨遷移**: {act.label} — {act.reason_template}")
                    for ev in act.evidence_texts:
                        lines.append(f"    - 根拠: {ev}")
        lines.append("")
    return "\n".join(lines)


def build_json_report(
    summaries: Sequence[ModelEvalSummary],
    results_by_method: dict[str, list[InsightGenerationResult]],
) -> dict[str, Any]:
    """診断用の初回・最終 LLM 出力（棄却含む）と検証結果をローカル JSON 形式へまとめる。"""
    return {
        "summaries": [s.__dict__ for s in summaries],
        "runs": {
            method: [
                {
                    "scope_type": r.fact_pack.scope_type,
                    "scope_key": r.fact_pack.scope_key,
                    "fact_pack_hash": r.fact_pack.fact_pack_hash,
                    "prompt_version": r.prompt_version,
                    "generation_mode": r.generation_mode,
                    "model_id": r.model_id,
                    "llm_passed": r.llm_passed,
                    "first_pass_succeeded": r.first_pass_succeeded,
                    "first_attempt_latency_ms": r.first_attempt_latency_ms,
                    "latency_ms": r.latency_ms,
                    "first_attempt_input_tokens": r.first_attempt_input_tokens,
                    "first_attempt_output_tokens": r.first_attempt_output_tokens,
                    "input_tokens": r.input_tokens,
                    "output_tokens": r.output_tokens,
                    "retry_count": r.retry_count,
                    "transient_retry_count": r.transient_retry_count,
                    "fallback_reason": r.fallback_reason,
                    "verification": r.verification.to_dict(),
                    "first_attempt_payload": r.first_attempt_payload,
                    "first_attempt_verification": (
                        r.first_attempt_verification.to_dict() if r.first_attempt_verification else None
                    ),
                    "llm_payload": r.llm_payload,
                    "llm_verification": r.llm_verification.to_dict() if r.llm_verification else None,
                    "rendered": r.verification.rendered.to_dict() if r.verification.rendered else None,
                }
                for r in rlist
            ]
            for method, rlist in results_by_method.items()
        },
    }
