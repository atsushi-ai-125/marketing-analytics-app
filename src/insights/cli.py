"""O-2 インサイト要約 オフライン評価 CLI（3 方式比較：決定論テンプレート・Nova Micro・Nova Lite）。

実行例:
  python -m src.insights.cli evaluate --models us.amazon.nova-lite-v1:0 us.amazon.nova-micro-v1:0 --runs 2 --output private/o2_eval_report.md
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Sequence

from src.db.repository import get_reference_date, load_course_master
from src.db.schema import DEFAULT_DB_PATH
from src.insights.bedrock_client import generate_insight_with_bedrock
from src.insights.fact_pack import build_overall_fact_pack, build_term_fact_pack
from src.insights.fallback import generate_deterministic_insight
from src.insights.models import (
    DEFAULT_BEDROCK_MODEL_ID,
    DETERMINISTIC_MODEL_ID,
    FactPack,
    GENERATION_MODE_TEMPLATE,
    InsightConfig,
    InsightGenerationResult,
    NOVA_MICRO_MODEL_ID,
)
from src.insights.verifier import PLACEHOLDER_RE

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
    {"FREE_TEXT_NUMERIC", "FACT_ID_MISMATCH", "UNKNOWN_FACT_ID", "MALFORMED_PLACEHOLDER", "CHANNEL_SWAP"}
)
_STRUCTURE_ERROR_CODES = frozenset(
    {
        "INVALID_PAYLOAD",
        "INVALID_SEVERITY",
        "SEVERITY_DOWNGRADE",
        "INVALID_HEADLINE",
        "INVALID_LIST_LENGTH",
        "INVALID_ACTIONS_LENGTH",
    }
)
_TRANSITION_ERROR_CODES = frozenset({"INVALID_TRANSITION_ID", "DUPLICATE_TRANSITION_ID"})


@dataclass(frozen=True)
class ModelEvalSummary:
    """1 方式（テンプレートまたは Bedrock モデル）の評価サマリー（必須 5 ＋ 推奨 5 指標）。"""

    method_name: str
    is_llm: bool
    total_runs: int
    evaluated_runs: int
    unverified_runs: int
    numeric_consistency_rate: float | None
    estimate_label_rate: float | None
    severe_error_count: int
    must_mention_recall: float | None
    required_structure_rate: float
    transition_validity_rate: float | None
    first_pass_rate: float
    final_pass_rate: float
    fallback_rate: float
    avg_latency_ms: float
    max_latency_ms: int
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


def resolve_eval_scope(scope: str | None, term_ids: Sequence[str] | None) -> str:
    """--scope と --term-id の組み合わせを検証し有効スコープを返す。"""
    has_terms = bool(term_ids)
    if scope == "overall" and has_terms:
        raise ValueError("--scope overall と --term-id は併用できません。")
    if scope is None:
        return "terms" if has_terms else "all"
    if scope not in ("all", "overall", "terms"):
        raise ValueError(f"不正な scope です: {scope}")
    return scope


def validate_output_paths(output_path: str | Path, db_path: str | Path) -> tuple[Path, Path]:
    """評価開始前に Markdown / JSON 出力先を確定し、拡張子・相互衝突・DB 上書きを拒否する。"""
    out_md = Path(output_path)
    if out_md.suffix.lower() not in (".md", ".markdown"):
        raise ValueError(
            f"--output には Markdown 拡張子（.md / .markdown）を指定してください: {out_md}"
        )
    out_json = out_md.with_suffix(".json")
    md_res = out_md.resolve()
    json_res = out_json.resolve()
    db_res = Path(db_path).resolve()
    if md_res == json_res:
        raise ValueError(f"Markdown と JSON の出力先が同一パスになります: {out_md}")
    if md_res == db_res or json_res == db_res:
        raise ValueError(f"出力先が入力 DB と同一パスです（上書き防止のため拒否）: {db_path}")
    return out_md, out_json


def collect_target_fact_packs(
    db_path: Path | str,
    *,
    reference_date: str | None = None,
    scope: str | None = None,
    term_ids: Sequence[str] | None = None,
) -> list[FactPack]:
    """評価対象となる同一 Fact Pack 群を構築する。"""
    resolved_scope = resolve_eval_scope(scope, term_ids)
    ref_date = str(reference_date) if reference_date else get_reference_date(db_path)
    if not ref_date:
        raise ValueError("評価対象の基準日（取り込み済み実績データ）が存在しません。")

    packs: list[FactPack] = []
    if resolved_scope in ("all", "overall"):
        packs.append(build_overall_fact_pack(db_path, reference_date=ref_date))
    if resolved_scope in ("all", "terms"):
        master_df = load_course_master(db_path)
        target_tids = (
            list(term_ids)
            if term_ids
            else [str(t) for t in master_df["term_id"].tolist()]
        )
        for tid in target_tids:
            packs.append(build_term_fact_pack(db_path, term_id=tid, reference_date=ref_date))
    return packs


def _extract_claim_entries(
    payload: dict[str, Any],
    fact_pack: FactPack,
) -> tuple[list[tuple[str, bool]], int]:
    """ペイロードから (主張 field_path, 推定 Fact 参照有無) 一覧と推奨アクション件数を抽出する。"""
    fact_map = fact_pack.fact_map
    entries: list[tuple[str, bool]] = []

    def _has_est(text_val: Any, fids_val: Any) -> bool:
        ids: set[str] = set()
        if isinstance(text_val, str):
            ids.update(PLACEHOLDER_RE.findall(text_val))
        if isinstance(fids_val, list):
            ids.update(x for x in fids_val if isinstance(x, str))
        return any(fact_map[fid].is_estimate for fid in ids if fid in fact_map)

    hl = payload.get("headline")
    if isinstance(hl, dict):
        entries.append(("headline.text", _has_est(hl.get("text"), hl.get("fact_ids"))))
    for sec in ("factor_candidates", "channel_highlights"):
        items = payload.get(sec)
        if isinstance(items, list):
            for idx, it in enumerate(items):
                if isinstance(it, dict):
                    entries.append((f"{sec}[{idx}].text", _has_est(it.get("text"), it.get("fact_ids"))))
    actions = payload.get("recommended_actions")
    act_count = 0
    if isinstance(actions, list):
        act_count = len(actions)
        for idx, act in enumerate(actions):
            if isinstance(act, dict):
                entries.append(
                    (f"recommended_actions[{idx}].reason_text", _has_est(act.get("reason_text"), act.get("fact_ids")))
                )
    return entries, act_count


def _summarize_method_runs(
    method_name: str,
    is_llm: bool,
    results: list[InsightGenerationResult],
    scope_count: int,
) -> ModelEvalSummary:
    n = len(results)
    if n == 0:
        return ModelEvalSummary(
            method_name, is_llm, 0, 0, 0, None, None, 0, None, 0.0, None, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, None, None
        )

    native_ok_cnt = sum(1 for r in results if (r.llm_passed if is_llm else r.verification.passed))
    first_pass_cnt = sum(1 for r in results if (r.first_pass_succeeded if is_llm else r.verification.passed))
    fallback_cnt = sum(1 for r in results if is_llm and r.generation_mode == GENERATION_MODE_TEMPLATE)

    eval_runs = unverified_runs = struct_ok_runs = 0
    claims_total = claims_num_ok = 0
    est_total = est_ok = 0
    must_total_sum = must_hit_sum = 0
    trans_total = trans_ok = 0
    severe_cnt = 0

    for r in results:
        eval_payload = r.llm_payload if is_llm else r.summary_payload
        eval_ver = r.llm_verification if is_llm else r.verification
        if eval_ver is None or not isinstance(eval_payload, dict):
            unverified_runs += 1
            continue
        eval_runs += 1

        errs = eval_ver.errors
        err_codes = {e.code for e in errs}
        severe_cnt += sum(1 for e in errs if e.code in _SEVERE_ERROR_CODES)
        if not (err_codes & _STRUCTURE_ERROR_CODES):
            struct_ok_runs += 1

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

        # 遷移妥当性（アクション単位）
        has_allowed = len(r.fact_pack.allowed_transitions) > 0
        if act_count == 0 and has_allowed:
            trans_total += 1
        elif act_count > 0:
            for idx in range(act_count):
                trans_total += 1
                t_path = f"recommended_actions[{idx}].transition_id"
                t_bad = any(e.field_path == t_path and e.code in _TRANSITION_ERROR_CODES for e in errs)
                if not t_bad:
                    trans_ok += 1

    avg_lat = sum(r.latency_ms for r in results) / n
    max_lat = max(r.latency_ms for r in results)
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
        severe_error_count=severe_cnt,
        must_mention_recall=(must_hit_sum / must_total_sum) if must_total_sum > 0 else None,
        required_structure_rate=struct_ok_runs / n,
        transition_validity_rate=(trans_ok / trans_total) if trans_total > 0 else None,
        first_pass_rate=first_pass_cnt / n,
        final_pass_rate=native_ok_cnt / n,
        fallback_rate=fallback_cnt / n,
        avg_latency_ms=avg_lat,
        max_latency_ms=max_lat,
        avg_input_tokens=avg_in,
        avg_output_tokens=avg_out,
        est_cost_per_call_usd=cost_call,
        est_monthly_cost_usd=est_monthly,
    )


def run_evaluation(
    fact_packs: Sequence[FactPack],
    *,
    models: Sequence[str] = (DEFAULT_BEDROCK_MODEL_ID, NOVA_MICRO_MODEL_ID),
    runs: int = 1,
    include_template: bool = True,
    base_config: InsightConfig | None = None,
    generator_fn: Callable[[FactPack, InsightConfig], InsightGenerationResult] | None = None,
) -> tuple[list[ModelEvalSummary], dict[str, list[InsightGenerationResult]]]:
    """同一 Fact Pack 群に対し、決定論テンプレートと指定 Bedrock モデル群を比較評価する。"""
    if runs < 1:
        raise ValueError(f"runs は 1 以上の整数を指定してください（指定値: {runs}）。")

    cfg_base = base_config if base_config is not None else InsightConfig.from_env()
    gen_fn = generator_fn if generator_fn is not None else generate_insight_with_bedrock
    results_by_method: dict[str, list[InsightGenerationResult]] = {}
    summaries: list[ModelEvalSummary] = []

    if include_template:
        tpl_results: list[InsightGenerationResult] = []
        for pack in fact_packs:
            payload, ver = generate_deterministic_insight(pack)
            tpl_results.append(
                InsightGenerationResult(
                    fact_pack=pack,
                    summary_payload=payload,
                    verification=ver,
                    generation_mode=GENERATION_MODE_TEMPLATE,
                    model_id=DETERMINISTIC_MODEL_ID,
                    requested_model_id=DETERMINISTIC_MODEL_ID,
                    prompt_version=cfg_base.prompt_version,
                    config_version=cfg_base.config_version,
                    first_pass_succeeded=ver.passed,
                )
            )
        results_by_method[DETERMINISTIC_MODEL_ID] = tpl_results
        summaries.append(_summarize_method_runs(DETERMINISTIC_MODEL_ID, False, tpl_results, len(fact_packs)))

    for model_id in models:
        m_cfg = InsightConfig(
            region_name=cfg_base.region_name,
            profile_name=cfg_base.profile_name,
            model_id=model_id,
            temperature=cfg_base.temperature,
            max_tokens=cfg_base.max_tokens,
            connect_timeout_sec=cfg_base.connect_timeout_sec,
            read_timeout_sec=cfg_base.read_timeout_sec,
            prompt_version=cfg_base.prompt_version,
            config_version=cfg_base.config_version,
            max_validation_retries=cfg_base.max_validation_retries,
            max_transient_retries=cfg_base.max_transient_retries,
        )
        m_results: list[InsightGenerationResult] = []
        for _ in range(runs):
            for pack in fact_packs:
                m_results.append(gen_fn(pack, m_cfg))
        results_by_method[model_id] = m_results
        summaries.append(_summarize_method_runs(model_id, True, m_results, len(fact_packs)))

    return summaries, results_by_method


def _fmt_rate(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "—"


def _fmt_cost(val: float | None) -> str:
    return f"${val:.4f}" if val is not None else "—（単価未登録）"


def format_evaluation_markdown(
    fact_packs: Sequence[FactPack],
    summaries: Sequence[ModelEvalSummary],
    results_by_method: dict[str, list[InsightGenerationResult]],
) -> str:
    """3 方式比較レポート（定量比較表＋同一 Fact Pack 出力サンプル並置）を Markdown 整形する。"""
    ref_date = fact_packs[0].reference_date if fact_packs else "—"
    lines = [
        "# O-2 インサイト要約 3 方式比較評価レポート",
        "",
        f"- 基準日: `{ref_date}`",
        f"- 対象 Fact Pack 数: {len(fact_packs)} 件（{', '.join(p.scope_key for p in fact_packs)}）",
        "",
        "## 1. 方式別 定量比較（必須 5 指標 ＋ 推奨 5 指標）",
        "",
        "> ※ Bedrock モデルの初回/最終合格率からはテンプレート移行件数を除外し、数値整合・推定ラベル・再現率・遷移妥当性は各要素の分子/分母から集計しています（対象 0 件・単価未登録は `—`）。",
        "",
        "| 方式 / モデル | 試行(検証済/未検証) | 数値整合率 | 推定ラベル率 | 重大誤指摘 | 重要事象再現率 | 構造充足率 | 遷移妥当性 | 初回合格率 | 最終合格率 | テンプレート移行率 | 平均遅延(ms) | 平均トークン(in/out) | 月額試算(USD) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| `{s.method_name}` | {s.total_runs} ({s.evaluated_runs}/{s.unverified_runs}) "
            f"| {_fmt_rate(s.numeric_consistency_rate)} | {_fmt_rate(s.estimate_label_rate)} "
            f"| {s.severe_error_count} | {_fmt_rate(s.must_mention_recall)} "
            f"| {_fmt_rate(s.required_structure_rate)} | {_fmt_rate(s.transition_validity_rate)} "
            f"| {_fmt_rate(s.first_pass_rate)} | {_fmt_rate(s.final_pass_rate)} "
            f"| {_fmt_rate(s.fallback_rate)} | {s.avg_latency_ms:.0f} (max {s.max_latency_ms}) "
            f"| {s.avg_input_tokens:.0f} / {s.avg_output_tokens:.0f} | {_fmt_cost(s.est_monthly_cost_usd)} |"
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
            lines.append(f"- **`{method_name}`** (`{mode_tag}`, {r.latency_ms}ms, retry={r.retry_count})")
            if r.verification.rendered is not None:
                rd = r.verification.rendered
                lines.append(f"  - 結論: {rd.headline.rendered_text}")
                for fc in rd.factor_candidates:
                    lines.append(f"  - 要因[{fc.kind}]: {fc.rendered_text}")
                for ch in rd.channel_highlights:
                    lines.append(f"  - チャネル: {ch.rendered_text}")
                for act in rd.recommended_actions:
                    lines.append(f"  - 推奨遷移: {act.label}（{act.reason_text}）")
        lines.append("")
    return "\n".join(lines)


def _build_json_report(
    summaries: Sequence[ModelEvalSummary],
    results_by_method: dict[str, list[InsightGenerationResult]],
) -> dict[str, Any]:
    return {
        "summaries": [s.__dict__ for s in summaries],
        "runs": {
            method: [
                {
                    "scope_type": r.fact_pack.scope_type,
                    "scope_key": r.fact_pack.scope_key,
                    "fact_pack_hash": r.fact_pack.fact_pack_hash,
                    "generation_mode": r.generation_mode,
                    "model_id": r.model_id,
                    "llm_passed": r.llm_passed,
                    "first_pass_succeeded": r.first_pass_succeeded,
                    "latency_ms": r.latency_ms,
                    "input_tokens": r.input_tokens,
                    "output_tokens": r.output_tokens,
                    "retry_count": r.retry_count,
                    "transient_retry_count": r.transient_retry_count,
                    "fallback_reason": r.fallback_reason,
                    "verification": r.verification.to_dict(),
                    "llm_verification": r.llm_verification.to_dict() if r.llm_verification else None,
                    "rendered": r.verification.rendered.to_dict() if r.verification.rendered else None,
                }
                for r in rlist
            ]
            for method, rlist in results_by_method.items()
        },
    }


def _positive_int(val: str) -> int:
    parsed = int(val)
    if parsed < 1:
        raise argparse.ArgumentTypeError("1 以上の整数を指定してください。")
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    """O-2 CLI エントリポイント（PR 3: evaluate サブコマンド）。"""
    parser = argparse.ArgumentParser(description="O-2 LLM インサイト自動要約 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    ev_p = sub.add_parser("evaluate", help="同一 Fact Pack に対する 3 方式比較評価を実行する")
    ev_p.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite DB パス")
    ev_p.add_argument("--reference-date", default=None, help="基準日 YYYY-MM-DD（省略時は DB 最新日）")
    ev_p.add_argument(
        "--scope",
        choices=("all", "overall", "terms"),
        default=None,
        help="評価対象スコープ（--term-id 指定時は既定 terms、未指定時は既定 all）",
    )
    ev_p.add_argument("--term-id", action="append", default=None, help="特定募集回のみ評価する場合に指定（複数可）")
    ev_p.add_argument(
        "--models",
        nargs="+",
        default=[DEFAULT_BEDROCK_MODEL_ID, NOVA_MICRO_MODEL_ID],
        help="評価する Bedrock モデル ID 一覧",
    )
    ev_p.add_argument("--runs", type=_positive_int, default=1, help="各モデルあたりの実行回数（1以上の整数）")
    ev_p.add_argument("--no-template", action="store_true", help="決定論テンプレート比較を省略")
    ev_p.add_argument("--output", default=None, help="Markdown レポート保存先パス（.md / .markdown 必須、同名 .json も出力）")

    args = parser.parse_args(argv)
    if args.command == "evaluate":
        try:
            resolved_scope = resolve_eval_scope(args.scope, args.term_id)
            out_paths = validate_output_paths(args.output, args.db) if args.output else None
        except ValueError as exc:
            parser.error(str(exc))

        packs = collect_target_fact_packs(
            args.db,
            reference_date=args.reference_date,
            scope=resolved_scope,
            term_ids=args.term_id,
        )
        summaries, results_by_method = run_evaluation(
            packs,
            models=args.models,
            runs=args.runs,
            include_template=not args.no_template,
        )
        md = format_evaluation_markdown(packs, summaries, results_by_method)
        if out_paths is not None:
            out_md, out_json = out_paths
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_md.write_text(md, encoding="utf-8")
            out_json.write_text(
                json.dumps(_build_json_report(summaries, results_by_method), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"評価レポートを保存しました: {out_md} / {out_json}")
        else:
            print(md)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
