"""O-2 インサイト要約のヘッドレスサービス層（Streamlit 非依存）。

節目ゲート確定方針（選択肢 ③）に基づき、既定エンジンは改善済み決定論インサイト生成（`deterministic`）とし、
Amazon Bedrock 連携（`bedrock`）は明示オプトインで切替可能とする。
生成中は DB ロックを保持せず、保存時のみ `BEGIN IMMEDIATE` で独立世代ハッシュを再照合する。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any, Callable, Sequence

from src.db.repository import (
    JST,
    StoredInsightRecord,
    compute_source_generation,
    compute_source_generation_in_conn,
    get_reference_date,
    get_reference_date_in_conn,
    load_course_master,
    load_insight_summary_in_conn,
    save_insight_summary_if_current,
)
from src.db.repository.insights import resolve_alert_config_path
from src.db.schema import DEFAULT_DB_PATH, get_read_transaction, init_db
from src.insights.bedrock_client import generate_insight_with_bedrock
from src.insights.fact_pack import build_fact_pack
from src.insights.fallback import generate_deterministic_insight
from src.insights.models import (
    CURRENT_CONFIG_VERSION,
    CURRENT_PROMPT_VERSION,
    DETERMINISTIC_MODEL_ID,
    ENGINE_BEDROCK,
    ENGINE_DETERMINISTIC,
    FactPack,
    GENERATION_MODE_DETERMINISTIC,
    InsightConfig,
    InsightGenerationResult,
    OVERALL_SCOPE_KEY,
    SCOPE_OVERALL,
    SCOPE_TERM,
    VALID_ENGINES,
)


@dataclass(frozen=True)
class InsightView:
    """保存済みインサイト要約と現在の鮮度判定結果（初回表示用の高速読込結果）。"""

    record: StoredInsightRecord | None
    is_fresh: bool
    stale_reasons: tuple[str, ...]
    current_source_generation: str
    reference_date: str | None


@dataclass(frozen=True)
class InsightServiceRunResult:
    """1 スコープ分の生成・世代検証付き保存の実行結果。"""

    record: StoredInsightRecord
    generation_result: InsightGenerationResult
    saved: bool
    save_reason: str  # "saved" | "dry_run" | "stale_source_generation" | "newer_record_exists"
    is_fresh: bool


def resolve_insight_engine(engine: str | None, config: InsightConfig | None = None) -> str:
    """使用する要約生成エンジンを検証・確定する（既定: deterministic）。"""
    chosen = (engine if engine is not None else (config.engine if config is not None else InsightConfig.from_env().engine))
    normalized = str(chosen).strip().lower()
    if normalized not in VALID_ENGINES:
        raise ValueError(f"不正な engine です（許可値: {VALID_ENGINES} / 指定値: {engine!r}）。")
    return normalized


def evaluate_record_freshness(
    record: StoredInsightRecord | None,
    current_source_generation: str,
    *,
    prompt_version: str = CURRENT_PROMPT_VERSION,
    config_version: str = CURRENT_CONFIG_VERSION,
) -> tuple[bool, tuple[str, ...]]:
    """保存済み要約が最新の元データ・設定・プロンプト版と一致しているかを判定する。"""
    if record is None:
        return False, ("not_saved",)
    reasons: list[str] = []
    if record.source_generation != current_source_generation:
        reasons.append("source_generation_changed")
    if record.prompt_version != prompt_version:
        reasons.append("prompt_version_changed")
    if record.config_version != config_version:
        reasons.append("config_version_changed")
    return len(reasons) == 0, tuple(reasons)


def get_saved_insight(
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    scope_type: str = SCOPE_OVERALL,
    scope_key: str = OVERALL_SCOPE_KEY,
    reference_date: str | None = None,
    alert_config_path: Path | str | None = None,
    prompt_version: str = CURRENT_PROMPT_VERSION,
    config_version: str = CURRENT_CONFIG_VERSION,
) -> InsightView:
    """単一読み取りトランザクションで保存済み要約と独立鮮度判定を高速取得する（Bedrock 呼び出しなし）。"""
    init_db(db_path)
    with get_read_transaction(db_path) as conn:
        resolved_ref = str(reference_date) if reference_date is not None else get_reference_date_in_conn(conn)
        current_gen = compute_source_generation_in_conn(conn, alert_config_path=alert_config_path)
        if not resolved_ref:
            return InsightView(
                record=None,
                is_fresh=False,
                stale_reasons=("no_reference_date",),
                current_source_generation=current_gen,
                reference_date=None,
            )
        record = load_insight_summary_in_conn(
            conn,
            scope_type=scope_type,
            scope_key=scope_key,
            reference_date=resolved_ref,
        )
    is_fresh, reasons = evaluate_record_freshness(
        record,
        current_gen,
        prompt_version=prompt_version,
        config_version=config_version,
    )
    return InsightView(
        record=record,
        is_fresh=is_fresh,
        stale_reasons=reasons,
        current_source_generation=current_gen,
        reference_date=resolved_ref,
    )


def generate_insight_for_pack(
    fact_pack: FactPack,
    config: InsightConfig | None = None,
    *,
    engine: str | None = None,
    client: Any | None = None,
) -> InsightGenerationResult:
    """DB ロック非保持の状態で、指定エンジン（既定 deterministic / 任意 bedrock）により要約を生成する。"""
    cfg = config if config is not None else InsightConfig.from_env()
    resolved_engine = resolve_insight_engine(engine, cfg)

    if resolved_engine == ENGINE_BEDROCK:
        return generate_insight_with_bedrock(fact_pack, cfg, client=client)

    t0 = time.perf_counter()
    payload, ver = generate_deterministic_insight(fact_pack)
    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    return InsightGenerationResult(
        fact_pack=fact_pack,
        summary_payload=payload,
        verification=ver,
        generation_mode=GENERATION_MODE_DETERMINISTIC,
        model_id=DETERMINISTIC_MODEL_ID,
        requested_model_id=DETERMINISTIC_MODEL_ID,
        prompt_version=cfg.prompt_version,
        config_version=cfg.config_version,
        latency_ms=elapsed_ms,
        first_attempt_latency_ms=elapsed_ms,
        first_pass_succeeded=ver.passed,
        fallback_reason=None,
    )


def _to_stored_record(
    gen_result: InsightGenerationResult,
    *,
    source_generation: str,
    created_at: str,
) -> StoredInsightRecord:
    if gen_result.verification.rendered is None:
        raise RuntimeError("検証通過済みの rendered 構造が存在しないため永続化できません。")
    pack = gen_result.fact_pack
    rendered = gen_result.verification.rendered
    return StoredInsightRecord(
        scope_type=pack.scope_type,
        scope_key=pack.scope_key,
        reference_date=pack.reference_date,
        source_generation=source_generation,
        fact_pack_hash=pack.fact_pack_hash,
        config_version=gen_result.config_version,
        prompt_version=gen_result.prompt_version,
        model_id=gen_result.model_id,
        generation_mode=gen_result.generation_mode,
        severity=rendered.severity,
        summary_json=json.dumps(gen_result.summary_payload, ensure_ascii=False),
        rendered_json=json.dumps(rendered.to_dict(), ensure_ascii=False),
        verification_json=json.dumps(gen_result.verification.to_dict(), ensure_ascii=False),
        fact_pack_json=pack.to_json(),
        latency_ms=gen_result.latency_ms,
        input_tokens=gen_result.input_tokens,
        output_tokens=gen_result.output_tokens,
        retry_count=gen_result.retry_count,
        fallback_reason=gen_result.fallback_reason,
        created_at=created_at,
    )


def generate_and_save_insight(
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    scope_type: str = SCOPE_OVERALL,
    scope_key: str = OVERALL_SCOPE_KEY,
    reference_date: str | None = None,
    engine: str | None = None,
    config: InsightConfig | None = None,
    alert_config_path: Path | str | None = None,
    dry_run: bool = False,
    client: Any | None = None,
    generator_fn: Callable[[FactPack, InsightConfig], InsightGenerationResult] | None = None,
    created_at: str | None = None,
) -> InsightServiceRunResult:
    """世代スナップショット取得→ロック非保持生成→原子的世代チェック保存を実行する。"""
    if dry_run and not Path(db_path).is_file():
        raise FileNotFoundError(f"dry-run 対象の DB ファイルが存在しません: {db_path}")

    cfg = config if config is not None else InsightConfig.from_env()
    resolved_engine = resolve_insight_engine(engine, cfg)
    resolved_alert_cfg = resolve_alert_config_path(alert_config_path)

    # 1. 要求開始時刻と Fact Pack 構築前後の単調世代を照合し、新旧混在スナップショットを防ぐ（最大1回再構築）
    request_ts = created_at if created_at is not None else datetime.now(JST).isoformat(timespec="microseconds")
    start_generation = ""
    fact_pack: FactPack | None = None
    for _ in range(2):
        gen_before = compute_source_generation(db_path, alert_config_path=resolved_alert_cfg)
        candidate_pack = build_fact_pack(
            db_path,
            scope_type=scope_type,
            scope_key=scope_key,
            reference_date=reference_date,
            alert_config_path=resolved_alert_cfg,
        )
        gen_after = compute_source_generation(db_path, alert_config_path=resolved_alert_cfg)
        start_generation = gen_before
        fact_pack = candidate_pack
        if gen_before == gen_after:
            break
    assert fact_pack is not None

    # 2. DB ロック非保持の状態で要約を生成・検証する
    if generator_fn is not None:
        gen_result = generator_fn(fact_pack, cfg)
    else:
        gen_result = generate_insight_for_pack(
            fact_pack,
            cfg,
            engine=resolved_engine,
            client=client,
        )

    record = _to_stored_record(gen_result, source_generation=start_generation, created_at=request_ts)

    # 3. dry_run 時は保存せず、通常時は BEGIN IMMEDIATE で最新世代一致を確認して原子的保存
    if dry_run:
        latest_gen = compute_source_generation(db_path, alert_config_path=resolved_alert_cfg)
        return InsightServiceRunResult(
            record=record,
            generation_result=gen_result,
            saved=False,
            save_reason="dry_run",
            is_fresh=(latest_gen == start_generation),
        )

    save_res = save_insight_summary_if_current(
        record,
        db_path,
        alert_config_path=resolved_alert_cfg,
    )
    return InsightServiceRunResult(
        record=record,
        generation_result=gen_result,
        saved=save_res.saved,
        save_reason=save_res.reason,
        is_fresh=(save_res.latest_source_generation == start_generation),
    )


def resolve_batch_scope(
    scope: str | None,
    term_ids: Sequence[str] | None,
    active_only: bool,
) -> str:
    """バッチ生成時の --scope / --term-id / --active-only の整合を検証する。"""
    has_terms = bool(term_ids)
    if active_only and has_terms:
        raise ValueError("--active-only と --term-id は併用できません。")
    if scope == "overall" and (has_terms or active_only):
        raise ValueError("--scope overall と --term-id / --active-only は併用できません。")
    if scope is None:
        return "terms" if (has_terms or active_only) else "all"
    if scope not in ("all", "overall", "terms"):
        raise ValueError(f"不正な scope です: {scope}")
    return scope


def generate_batch_insights(
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    reference_date: str | None = None,
    scope: str | None = None,
    term_ids: Sequence[str] | None = None,
    active_only: bool = False,
    engine: str | None = None,
    config: InsightConfig | None = None,
    alert_config_path: Path | str | None = None,
    dry_run: bool = False,
    client: Any | None = None,
    generator_fn: Callable[[FactPack, InsightConfig], InsightGenerationResult] | None = None,
) -> list[InsightServiceRunResult]:
    """全体ブリーフィング・募集回別のインサイト要約を一括生成・保存する。"""
    resolved_scope = resolve_batch_scope(scope, term_ids, active_only)
    if dry_run and not Path(db_path).is_file():
        raise FileNotFoundError(f"dry-run 対象の DB ファイルが存在しません: {db_path}")
    init_db(db_path)
    ref_date = str(reference_date) if reference_date is not None else get_reference_date(db_path)
    if not ref_date:
        raise ValueError("生成対象の基準日（取り込み済み実績データ）が存在しません。")

    targets: list[tuple[str, str]] = []
    if resolved_scope in ("all", "overall"):
        targets.append((SCOPE_OVERALL, OVERALL_SCOPE_KEY))
    if resolved_scope in ("all", "terms"):
        master_df = load_course_master(db_path)
        if term_ids:
            target_tids = [str(t) for t in term_ids]
        elif active_only:
            # analytics/progress.py と統一: recruitment_start <= reference_date < recruitment_end を募集中とする
            active_df = master_df[
                (master_df["recruitment_start"].astype(str) <= ref_date)
                & (master_df["recruitment_end"].astype(str) > ref_date)
            ]
            target_tids = [str(t) for t in active_df["term_id"].tolist()]
        else:
            target_tids = [str(t) for t in master_df["term_id"].tolist()]
        for tid in target_tids:
            targets.append((SCOPE_TERM, tid))

    results: list[InsightServiceRunResult] = []
    for s_type, s_key in targets:
        results.append(
            generate_and_save_insight(
                db_path,
                scope_type=s_type,
                scope_key=s_key,
                reference_date=ref_date,
                engine=engine,
                config=config,
                alert_config_path=alert_config_path,
                dry_run=dry_run,
                client=client,
                generator_fn=generator_fn,
            )
        )
    return results
