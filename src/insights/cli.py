"""O-2 インサイト要約 CLI（バッチ生成 `generate` ＆ モデル比較評価 `evaluate`）。

実行例:
  # 既定（決定論インサイト生成）で全体＋全募集回を生成・SQLite 保存
  python -m src.insights.cli generate --scope all

  # 募集中のみドライラン（DB 未保存）
  python -m src.insights.cli generate --active-only --dry-run

  # Bedrock（任意オプトイン）比較評価
  python -m src.insights.cli evaluate --models us.amazon.nova-lite-v1:0 --runs 2 --output private/o2_eval_report_v2.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Sequence

from src.db.repository import get_reference_date, load_course_master
from src.db.schema import DEFAULT_DB_PATH
from src.insights.bedrock_client import generate_insight_with_bedrock
from src.insights.eval_report import (
    ModelEvalSummary,
    build_json_report,
    estimate_cost_usd,
    format_evaluation_markdown,
    summarize_method_runs,
)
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
    VALID_ENGINES,
)
from src.insights.service import (
    generate_batch_insights,
    resolve_batch_scope,
)

__all__ = [
    "ModelEvalSummary",
    "collect_target_fact_packs",
    "estimate_cost_usd",
    "format_evaluation_markdown",
    "main",
    "resolve_eval_scope",
    "run_evaluation",
    "validate_output_paths",
]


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
        summaries.append(summarize_method_runs(DETERMINISTIC_MODEL_ID, False, tpl_results, len(fact_packs)))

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
        summaries.append(summarize_method_runs(model_id, True, m_results, len(fact_packs)))

    return summaries, results_by_method


def _positive_int(val: str) -> int:
    parsed = int(val)
    if parsed < 1:
        raise argparse.ArgumentTypeError("1 以上の整数を指定してください。")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="O-2 インサイト自動要約 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    # 1) generate: バッチ生成・SQLite 保存
    gen_p = sub.add_parser("generate", help="インサイト要約を生成し SQLite へ保存する（既定: deterministic）")
    gen_p.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite DB パス")
    gen_p.add_argument("--reference-date", default=None, help="基準日 YYYY-MM-DD（省略時は DB 最新日）")
    gen_p.add_argument(
        "--scope",
        choices=("all", "overall", "terms"),
        default=None,
        help="生成対象スコープ（--term-id / --active-only 指定時は既定 terms、未指定時は既定 all）",
    )
    gen_p.add_argument("--term-id", action="append", default=None, help="特定募集回のみ生成する場合に指定（複数可）")
    gen_p.add_argument("--active-only", action="store_true", help="基準日時点で募集中の講座のみ生成する")
    gen_p.add_argument(
        "--engine",
        choices=VALID_ENGINES,
        default=None,
        help="生成エンジン（既定: deterministic。bedrock 指定時のみ AWS Bedrock を呼び出す）",
    )
    gen_p.add_argument("--model", default=None, help="Bedrock 使用時のモデル ID（省略時は環境変数または既定値）")
    gen_p.add_argument("--alert-config", default=None, help="アラート設定 TOML パス（省略時は既定ファイル）")
    gen_p.add_argument("--dry-run", action="store_true", help="DB へ保存せず生成・検証結果のみ表示する")

    # 2) evaluate: 方式比較評価
    ev_p = sub.add_parser("evaluate", help="同一 Fact Pack に対する方式比較評価を実行する")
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
        default=[DEFAULT_BEDROCK_MODEL_ID],
        help="評価する Bedrock モデル ID 一覧（既定: Nova Lite）",
    )
    ev_p.add_argument("--runs", type=_positive_int, default=1, help="各モデルあたりの実行回数（1以上の整数）")
    ev_p.add_argument("--no-template", action="store_true", help="決定論テンプレート比較を省略")
    ev_p.add_argument("--output", default=None, help="Markdown レポート保存先パス（.md / .markdown 必須、同名 .json も出力）")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """O-2 CLI エントリポイント（generate / evaluate サブコマンド）。"""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "generate":
        try:
            resolved_scope = resolve_batch_scope(args.scope, args.term_id, args.active_only)
            base_cfg = InsightConfig.from_env()
        except ValueError as exc:
            parser.error(str(exc))

        cfg = InsightConfig(
            region_name=base_cfg.region_name,
            profile_name=base_cfg.profile_name,
            model_id=args.model or base_cfg.model_id,
            engine=args.engine or base_cfg.engine,
            temperature=base_cfg.temperature,
            max_tokens=base_cfg.max_tokens,
            connect_timeout_sec=base_cfg.connect_timeout_sec,
            read_timeout_sec=base_cfg.read_timeout_sec,
            prompt_version=base_cfg.prompt_version,
            config_version=base_cfg.config_version,
            max_validation_retries=base_cfg.max_validation_retries,
            max_transient_retries=base_cfg.max_transient_retries,
        )
        try:
            run_results = generate_batch_insights(
                args.db,
                reference_date=args.reference_date,
                scope=resolved_scope,
                term_ids=args.term_id,
                active_only=args.active_only,
                engine=cfg.engine,
                config=cfg,
                alert_config_path=args.alert_config,
                dry_run=args.dry_run,
            )
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))

        for item in run_results:
            rec = item.record
            ver = item.generation_result.verification
            print(
                f"[{rec.scope_type}:{rec.scope_key}] date={rec.reference_date} "
                f"mode={rec.generation_mode} model={rec.model_id} sev={rec.severity} "
                f"facts={ver.checked_fact_count} status={item.save_reason} latency={rec.latency_ms}ms"
            )
        stale_count = sum(1 for x in run_results if x.save_reason == "stale_source_generation")
        print(
            f"合計 {len(run_results)} 件処理しました"
            f"（saved={sum(1 for x in run_results if x.saved)}, stale_skipped={stale_count}）。"
        )
        return 1 if stale_count > 0 else 0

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
                json.dumps(build_json_report(summaries, results_by_method), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"評価レポートを保存しました: {out_md} / {out_json}")
        else:
            print(md)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
